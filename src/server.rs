//! OpenAI-compatible HTTP surface on top of the Phase 1 router.
//!
//! Endpoints:
//!   POST /v1/chat/completions   forwards to the selected vLLM worker
//!                                (streaming + non-streaming)
//!   GET  /v1/models              reflects pool composition
//!   GET  /health                 liveness + pool summary
//!   GET  /metrics                Prometheus text format
//!
//! Routing is done on a stable token vector derived from the concatenated
//! message content. We hash whitespace-separated tokens into u32s; the point
//! is deterministic prefix matching, not real tokenization. Any two requests
//! that share a leading string share a leading u32 prefix in the Router's
//! radix tree, which is what makes prefix-aware policy fire.

use std::sync::Arc;
use std::time::Duration;

use axum::{
    body::Body,
    extract::State,
    http::{HeaderMap, HeaderValue, StatusCode},
    response::{IntoResponse, Response},
    routing::{get, post},
    Json, Router as AxumRouter,
};
use futures_util::TryStreamExt;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use tracing::{debug, error, warn};

use crate::metrics::Metrics;
use crate::pool::Pool;
use crate::router::{Router, Strategy};

pub const ROUTE_HEADER: &str = "x-router-worker";
pub const CACHE_HIT_HEADER: &str = "x-router-prefix-cache-hit";

#[derive(Clone)]
pub struct AppState {
    pub router: Arc<Router>,
    pub pool: Arc<Pool>,
    pub metrics: Arc<Metrics>,
    pub client: reqwest::Client,
    pub strategy: Strategy,
}

impl AppState {
    pub fn new(router: Arc<Router>, pool: Arc<Pool>) -> anyhow::Result<Self> {
        Self::with_strategy(router, pool, Strategy::PrefixAware)
    }

    pub fn with_strategy(
        router: Arc<Router>,
        pool: Arc<Pool>,
        strategy: Strategy,
    ) -> anyhow::Result<Self> {
        let client = reqwest::Client::builder()
            .pool_idle_timeout(Duration::from_secs(90))
            .connect_timeout(Duration::from_secs(5))
            .timeout(Duration::from_secs(300))
            .build()?;
        Ok(Self {
            router,
            pool,
            metrics: Arc::new(Metrics::new()),
            client,
            strategy,
        })
    }
}

pub fn build_app(state: AppState) -> AxumRouter {
    AxumRouter::new()
        .route("/health", get(health))
        .route("/metrics", get(metrics_handler))
        .route("/v1/models", get(list_models))
        .route("/v1/chat/completions", post(chat_completions))
        .with_state(state)
}

#[derive(Debug, Deserialize)]
pub struct ChatMessage {
    pub role: String,
    #[serde(default)]
    pub content: String,
}

#[derive(Debug, Deserialize)]
pub struct ChatCompletionRequest {
    #[serde(default)]
    pub model: Option<String>,
    pub messages: Vec<ChatMessage>,
    #[serde(default)]
    pub stream: bool,
    #[serde(flatten)]
    pub extra: std::collections::BTreeMap<String, Value>,
}

#[derive(Debug, Serialize)]
struct ModelsResponse {
    object: &'static str,
    data: Vec<ModelEntry>,
}

#[derive(Debug, Serialize)]
struct ModelEntry {
    id: String,
    object: &'static str,
    owned_by: &'static str,
}

async fn health(State(state): State<AppState>) -> impl IntoResponse {
    let healthy = state.router.healthy_workers().len();
    let total = state.pool.len();
    let body = json!({
        "status": if healthy > 0 { "ok" } else { "degraded" },
        "workers_total": total,
        "workers_healthy": healthy,
        "policy": state.strategy.as_str(),
    });
    (StatusCode::OK, Json(body))
}

async fn metrics_handler(State(state): State<AppState>) -> impl IntoResponse {
    let body = state.metrics.render_prometheus();
    let mut headers = HeaderMap::new();
    headers.insert(
        "content-type",
        HeaderValue::from_static("text/plain; version=0.0.4"),
    );
    (StatusCode::OK, headers, body)
}

async fn list_models(State(state): State<AppState>) -> impl IntoResponse {
    let data: Vec<ModelEntry> = state
        .pool
        .models()
        .into_iter()
        .map(|m| ModelEntry {
            id: m,
            object: "model",
            owned_by: "rust-inference-router",
        })
        .collect();
    Json(ModelsResponse {
        object: "list",
        data,
    })
}

pub fn tokenize_for_routing(messages: &[ChatMessage]) -> Vec<u32> {
    let mut out = Vec::with_capacity(32);
    for m in messages {
        if m.content.is_empty() {
            continue;
        }
        for word in m.content.split_whitespace() {
            out.push(hash_word(word));
        }
    }
    out
}

fn hash_word(w: &str) -> u32 {
    use std::hash::{Hash, Hasher};
    let mut h = std::collections::hash_map::DefaultHasher::new();
    w.hash(&mut h);
    (h.finish() & 0xFFFF_FFFF) as u32
}

async fn chat_completions(
    State(state): State<AppState>,
    Json(req): Json<ChatCompletionRequest>,
) -> Response {
    if req.messages.is_empty() {
        return error_response(
            StatusCode::BAD_REQUEST,
            "messages must be a non-empty array",
        );
    }
    let tokens = tokenize_for_routing(&req.messages);
    if tokens.is_empty() {
        return error_response(
            StatusCode::BAD_REQUEST,
            "messages must contain non-empty content",
        );
    }

    let decision = match state.router.pick(state.strategy, &tokens) {
        Ok(d) => d,
        Err(e) => {
            state.metrics.record_routing_error();
            error!(error = %e, "routing failed");
            return error_response(StatusCode::SERVICE_UNAVAILABLE, "no healthy workers");
        }
    };

    state
        .metrics
        .record_request(&decision.worker_id, decision.prefix_cache_hit);

    let target_url = format!(
        "{}/v1/chat/completions",
        decision.worker_addr.trim_end_matches('/')
    );
    debug!(
        worker = %decision.worker_id,
        cache_hit = decision.prefix_cache_hit,
        target = %target_url,
        streaming = req.stream,
        "forwarding chat completion"
    );

    let outgoing = rebuild_payload(&req);
    let streaming = req.stream;
    let worker_id = decision.worker_id.clone();
    let worker_id_for_header = worker_id.clone();

    let send = state
        .client
        .post(&target_url)
        .json(&outgoing)
        .send()
        .await;

    let resp = match send {
        Ok(r) => r,
        Err(e) => {
            state.router.complete(&worker_id);
            state.router.mark_health(&worker_id, false);
            state.metrics.record_worker_error();
            warn!(worker = %worker_id, error = %e, "worker unreachable");
            return error_response(
                StatusCode::BAD_GATEWAY,
                &format!("worker {worker_id} unreachable"),
            );
        }
    };

    state.router.mark_health(&worker_id, true);
    let status = StatusCode::from_u16(resp.status().as_u16()).unwrap_or(StatusCode::BAD_GATEWAY);
    let content_type = resp
        .headers()
        .get("content-type")
        .cloned()
        .unwrap_or_else(|| HeaderValue::from_static("application/json"));

    if streaming {
        let stream = resp
            .bytes_stream()
            .map_err(std::io::Error::other)
            .inspect_err(|e| warn!(error = %e, "upstream stream error"));
        let body = Body::from_stream(stream);
        let mut headers = HeaderMap::new();
        headers.insert("content-type", content_type);
        headers.insert(
            ROUTE_HEADER,
            HeaderValue::from_str(&worker_id_for_header)
                .unwrap_or_else(|_| HeaderValue::from_static("unknown")),
        );
        headers.insert(
            CACHE_HIT_HEADER,
            HeaderValue::from_static(if decision.prefix_cache_hit {
                "true"
            } else {
                "false"
            }),
        );
        state.router.complete(&worker_id);
        (status, headers, body).into_response()
    } else {
        let body = match resp.bytes().await {
            Ok(b) => b,
            Err(e) => {
                state.router.complete(&worker_id);
                state.metrics.record_worker_error();
                warn!(error = %e, "upstream body read failed");
                return error_response(
                    StatusCode::BAD_GATEWAY,
                    &format!("worker {worker_id} body read failed"),
                );
            }
        };
        state.router.complete(&worker_id);
        let mut headers = HeaderMap::new();
        headers.insert("content-type", content_type);
        headers.insert(
            ROUTE_HEADER,
            HeaderValue::from_str(&worker_id_for_header)
                .unwrap_or_else(|_| HeaderValue::from_static("unknown")),
        );
        headers.insert(
            CACHE_HIT_HEADER,
            HeaderValue::from_static(if decision.prefix_cache_hit {
                "true"
            } else {
                "false"
            }),
        );
        (status, headers, body).into_response()
    }
}

fn rebuild_payload(req: &ChatCompletionRequest) -> Value {
    let mut obj = serde_json::Map::new();
    if let Some(model) = &req.model {
        obj.insert("model".to_string(), Value::String(model.clone()));
    }
    let msgs: Vec<Value> = req
        .messages
        .iter()
        .map(|m| json!({"role": m.role, "content": m.content}))
        .collect();
    obj.insert("messages".to_string(), Value::Array(msgs));
    if req.stream {
        obj.insert("stream".to_string(), Value::Bool(true));
    }
    for (k, v) in &req.extra {
        obj.insert(k.clone(), v.clone());
    }
    Value::Object(obj)
}

fn error_response(status: StatusCode, message: &str) -> Response {
    let body = json!({
        "error": {
            "message": message,
            "type": "router_error",
        }
    });
    (status, Json(body)).into_response()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tokenize_is_prefix_stable() {
        let a = vec![ChatMessage {
            role: "user".into(),
            content: "hello world".into(),
        }];
        let b = vec![ChatMessage {
            role: "user".into(),
            content: "hello world again".into(),
        }];
        let ta = tokenize_for_routing(&a);
        let tb = tokenize_for_routing(&b);
        assert_eq!(ta.len(), 2);
        assert_eq!(tb.len(), 3);
        assert_eq!(&tb[..2], ta.as_slice(), "shared prefix must match");
    }

    #[test]
    fn tokenize_skips_empty_content() {
        let msgs = vec![
            ChatMessage {
                role: "system".into(),
                content: "".into(),
            },
            ChatMessage {
                role: "user".into(),
                content: "hi".into(),
            },
        ];
        let t = tokenize_for_routing(&msgs);
        assert_eq!(t.len(), 1);
    }

    #[test]
    fn rebuild_payload_preserves_extra_fields() {
        let mut extra = std::collections::BTreeMap::new();
        extra.insert("temperature".to_string(), json!(0.7));
        extra.insert("max_tokens".to_string(), json!(128));
        let req = ChatCompletionRequest {
            model: Some("llama".into()),
            messages: vec![ChatMessage {
                role: "user".into(),
                content: "hi".into(),
            }],
            stream: false,
            extra,
        };
        let v = rebuild_payload(&req);
        assert_eq!(v["model"], "llama");
        assert_eq!(v["temperature"], 0.7);
        assert_eq!(v["max_tokens"], 128);
        assert!(v.get("stream").is_none(), "false stream not serialized");
    }

    #[test]
    fn rebuild_payload_marks_stream_when_true() {
        let req = ChatCompletionRequest {
            model: None,
            messages: vec![ChatMessage {
                role: "user".into(),
                content: "hi".into(),
            }],
            stream: true,
            extra: Default::default(),
        };
        let v = rebuild_payload(&req);
        assert_eq!(v["stream"], true);
    }
}
