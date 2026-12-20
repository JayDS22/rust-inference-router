//! End-to-end HTTP tests for the OpenAI-compat router.
//!
//! Spin up two mock vLLM workers (axum servers on random ports) and the
//! router in front of them. Exercise /v1/models, /health, /metrics, and
//! /v1/chat/completions (streaming + non-streaming). Verify that:
//!   - Shared-prefix requests land on the SAME worker (prefix-aware routing)
//!   - Request/response body round-trips correctly
//!   - Prometheus metrics reflect worker activity

use std::net::SocketAddr;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Duration;

use axum::{
    body::Body,
    extract::State,
    http::StatusCode,
    response::{IntoResponse, Response},
    routing::post,
    Json, Router as AxumRouter,
};
use serde_json::{json, Value};
use tokio::net::TcpListener;

use rust_inference_router::pool::{Pool, WorkerSpec};
use rust_inference_router::router::{Router, Strategy};
use rust_inference_router::server::{build_app, AppState, CACHE_HIT_HEADER, ROUTE_HEADER};

#[derive(Clone)]
struct MockState {
    id: String,
    count: Arc<AtomicU64>,
}

async fn mock_completions(
    State(state): State<MockState>,
    Json(req): Json<Value>,
) -> Response {
    state.count.fetch_add(1, Ordering::Relaxed);
    let streaming = req
        .get("stream")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    if streaming {
        let worker = state.id.clone();
        let chunks = vec![
            format!(
                "data: {{\"choices\":[{{\"delta\":{{\"content\":\"hi from {worker}\"}}}}]}}\n\n"
            ),
            "data: [DONE]\n\n".to_string(),
        ];
        let stream = futures::stream::iter(
            chunks
                .into_iter()
                .map(|s| Ok::<_, std::io::Error>(bytes::Bytes::from(s))),
        );
        let body = Body::from_stream(stream);
        Response::builder()
            .status(StatusCode::OK)
            .header("content-type", "text/event-stream")
            .body(body)
            .unwrap()
    } else {
        let body = json!({
            "id": "chatcmpl-test",
            "object": "chat.completion",
            "model": req.get("model").cloned().unwrap_or(json!("default")),
            "choices": [{
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": format!("hi from {}", state.id),
                },
                "finish_reason": "stop",
            }],
            "mock_worker_id": state.id,
        });
        (StatusCode::OK, Json(body)).into_response()
    }
}

async fn spawn_mock_worker(id: &str) -> (SocketAddr, Arc<AtomicU64>) {
    let count = Arc::new(AtomicU64::new(0));
    let state = MockState {
        id: id.to_string(),
        count: Arc::clone(&count),
    };
    let app = AxumRouter::new()
        .route("/v1/chat/completions", post(mock_completions))
        .with_state(state);
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        axum::serve(listener, app).await.ok();
    });
    (addr, count)
}

struct Harness {
    router_addr: SocketAddr,
    w0_count: Arc<AtomicU64>,
    w1_count: Arc<AtomicU64>,
}

async fn harness() -> Harness {
    harness_with(Strategy::PrefixAware).await
}

async fn harness_with(strategy: Strategy) -> Harness {
    let (w0_addr, w0_count) = spawn_mock_worker("w0").await;
    let (w1_addr, w1_count) = spawn_mock_worker("w1").await;

    let pool = Arc::new(
        Pool::from_specs(vec![
            WorkerSpec {
                id: "w0".to_string(),
                url: format!("http://{w0_addr}"),
                max_batch: 32,
                kv_cache_gb: 40,
                model: Some("mock-7b".to_string()),
            },
            WorkerSpec {
                id: "w1".to_string(),
                url: format!("http://{w1_addr}"),
                max_batch: 32,
                kv_cache_gb: 40,
                model: Some("mock-7b".to_string()),
            },
        ])
        .unwrap(),
    );
    let router = Arc::new(Router::new());
    pool.apply_to_router(&router).unwrap();
    let state = AppState::with_strategy(router, pool, strategy).unwrap();
    let app = build_app(state);

    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let router_addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        axum::serve(listener, app).await.ok();
    });
    tokio::time::sleep(Duration::from_millis(50)).await;
    Harness {
        router_addr,
        w0_count,
        w1_count,
    }
}

fn client() -> reqwest::Client {
    reqwest::Client::builder()
        .timeout(Duration::from_secs(10))
        .build()
        .unwrap()
}

#[tokio::test]
async fn health_reports_pool() {
    let h = harness().await;
    let url = format!("http://{}/health", h.router_addr);
    let resp = client().get(&url).send().await.unwrap();
    assert_eq!(resp.status(), 200);
    let body: Value = resp.json().await.unwrap();
    assert_eq!(body["workers_total"], 2);
    assert_eq!(body["workers_healthy"], 2);
}

#[tokio::test]
async fn models_lists_pool_models() {
    let h = harness().await;
    let url = format!("http://{}/v1/models", h.router_addr);
    let resp = client().get(&url).send().await.unwrap();
    let body: Value = resp.json().await.unwrap();
    assert_eq!(body["object"], "list");
    let data = body["data"].as_array().unwrap();
    assert_eq!(data.len(), 1);
    assert_eq!(data[0]["id"], "mock-7b");
}

#[tokio::test]
async fn chat_completion_nonstreaming_roundtrips() {
    let h = harness().await;
    let url = format!("http://{}/v1/chat/completions", h.router_addr);
    let body = json!({
        "model": "mock-7b",
        "messages": [{"role": "user", "content": "hello phase two"}],
    });
    let resp = client().post(&url).json(&body).send().await.unwrap();
    assert_eq!(resp.status(), 200);
    let worker_header = resp
        .headers()
        .get(ROUTE_HEADER)
        .expect("route header present")
        .to_str()
        .unwrap()
        .to_string();
    assert!(worker_header == "w0" || worker_header == "w1");
    let v: Value = resp.json().await.unwrap();
    assert_eq!(v["object"], "chat.completion");
    assert_eq!(v["mock_worker_id"], worker_header.as_str());
}

#[tokio::test]
async fn chat_completion_streaming_roundtrips() {
    let h = harness().await;
    let url = format!("http://{}/v1/chat/completions", h.router_addr);
    let body = json!({
        "model": "mock-7b",
        "messages": [{"role": "user", "content": "stream me"}],
        "stream": true,
    });
    let resp = client().post(&url).json(&body).send().await.unwrap();
    assert_eq!(resp.status(), 200);
    let worker_header = resp
        .headers()
        .get(ROUTE_HEADER)
        .expect("route header on stream")
        .to_str()
        .unwrap()
        .to_string();
    let text = resp.text().await.unwrap();
    assert!(text.contains("[DONE]"));
    assert!(text.contains(&worker_header));
}

#[tokio::test]
async fn shared_prefix_concentrates_on_one_worker() {
    let h = harness().await;
    let url = format!("http://{}/v1/chat/completions", h.router_addr);
    let shared = "you are an AI assistant answering concisely about Rust";
    let mut landed_on = None;
    for i in 0..20 {
        let body = json!({
            "messages": [{"role": "user", "content": format!("{shared} question {i}")}],
        });
        let resp = client().post(&url).json(&body).send().await.unwrap();
        let wid = resp
            .headers()
            .get(ROUTE_HEADER)
            .unwrap()
            .to_str()
            .unwrap()
            .to_string();
        match &landed_on {
            None => landed_on = Some(wid),
            Some(prev) => assert_eq!(prev, &wid, "request {i} drifted off prefix worker"),
        }
    }
    let w0 = h.w0_count.load(Ordering::Relaxed);
    let w1 = h.w1_count.load(Ordering::Relaxed);
    assert_eq!(w0 + w1, 20);
    assert!(w0 == 20 || w1 == 20, "shared prefix must land on 1 worker");
}

#[tokio::test]
async fn second_identical_request_is_cache_hit() {
    let h = harness().await;
    let url = format!("http://{}/v1/chat/completions", h.router_addr);
    let body = json!({
        "messages": [{"role": "user", "content": "deterministic prompt for cache hit"}],
    });
    let first = client().post(&url).json(&body).send().await.unwrap();
    assert_eq!(
        first
            .headers()
            .get(CACHE_HIT_HEADER)
            .unwrap()
            .to_str()
            .unwrap(),
        "false"
    );
    let second = client().post(&url).json(&body).send().await.unwrap();
    assert_eq!(
        second
            .headers()
            .get(CACHE_HIT_HEADER)
            .unwrap()
            .to_str()
            .unwrap(),
        "true"
    );
}

#[tokio::test]
async fn metrics_exposes_counters() {
    let h = harness().await;
    let url = format!("http://{}/v1/chat/completions", h.router_addr);
    for i in 0..3 {
        let body = json!({
            "messages": [{"role": "user", "content": format!("probe {i}")}],
        });
        client().post(&url).json(&body).send().await.unwrap();
    }
    let metrics_url = format!("http://{}/metrics", h.router_addr);
    let text = client()
        .get(&metrics_url)
        .send()
        .await
        .unwrap()
        .text()
        .await
        .unwrap();
    assert!(text.contains("router_requests_total 3"));
    assert!(text.contains("router_cache_hits_total"));
    assert!(text.contains("router_worker_requests_total{worker="));
}

#[tokio::test]
async fn empty_messages_returns_400() {
    let h = harness().await;
    let url = format!("http://{}/v1/chat/completions", h.router_addr);
    let body = json!({"messages": []});
    let resp = client().post(&url).json(&body).send().await.unwrap();
    assert_eq!(resp.status(), 400);
}

#[tokio::test]
async fn health_reports_active_policy() {
    let h = harness_with(Strategy::RoundRobin).await;
    let url = format!("http://{}/health", h.router_addr);
    let body: Value = client().get(&url).send().await.unwrap().json().await.unwrap();
    assert_eq!(body["policy"], "round_robin");
}

#[tokio::test]
async fn round_robin_alternates_across_workers() {
    let h = harness_with(Strategy::RoundRobin).await;
    let url = format!("http://{}/v1/chat/completions", h.router_addr);
    let shared = "shared system prompt that would otherwise concentrate";
    for i in 0..10 {
        let body = json!({
            "messages": [{"role": "user", "content": format!("{shared} q{i}")}],
        });
        client().post(&url).json(&body).send().await.unwrap();
    }
    let w0 = h.w0_count.load(Ordering::Relaxed);
    let w1 = h.w1_count.load(Ordering::Relaxed);
    assert_eq!(w0 + w1, 10);
    assert!(
        w0 > 0 && w1 > 0,
        "round-robin should hit both workers, got w0={w0} w1={w1}"
    );
}

#[tokio::test]
async fn least_loaded_splits_load_under_concurrency() {
    let h = harness_with(Strategy::LeastLoaded).await;
    let url = format!("http://{}/v1/chat/completions", h.router_addr);
    let mut handles = Vec::new();
    for i in 0..20 {
        let url = url.clone();
        handles.push(tokio::spawn(async move {
            let body = json!({
                "messages": [{"role": "user", "content": format!("query {i}")}],
            });
            client().post(&url).json(&body).send().await.unwrap();
        }));
    }
    for h in handles {
        h.await.unwrap();
    }
    let w0 = h.w0_count.load(Ordering::Relaxed);
    let w1 = h.w1_count.load(Ordering::Relaxed);
    assert_eq!(w0 + w1, 20);
    assert!(w0 > 0 && w1 > 0, "least-loaded should spread, got w0={w0} w1={w1}");
}
