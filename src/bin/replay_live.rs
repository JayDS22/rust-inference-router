//! Live ShareGPT replay against a running router (and thus real vLLM
//! workers). Companion to `sharegpt_replay`, which uses a deterministic
//! queueing simulator. This binary measures WALL-CLOCK TTFT, TPOT, and
//! end-to-end latency by sending streaming OpenAI chat completions to a
//! real HTTP endpoint and parsing the SSE response byte stream.
//!
//! Intended workflow (see comparisons/zaratan/README.md for the Zaratan
//! runbook): launch a vLLM worker pool via Slurm, start `serve --policy X`,
//! then run this binary once per policy. The headline table in
//! `results/sharegpt-replay-live.md` is the real-GPU counterpart to the
//! simulator table in `results/sharegpt-replay.md`.

use std::fs;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::{Context, Result};
use clap::Parser;
use futures_util::StreamExt;
use serde_json::{json, Value};
use tokio::sync::Mutex;

use rust_inference_router::sharegpt::{self, ReplayRequest};

#[derive(Parser, Debug)]
#[command(
    name = "replay_live",
    about = "Replay ShareGPT against a running router + real backends"
)]
struct Cli {
    /// Path to ShareGPT JSON. Use data/sharegpt_sample.json for the
    /// committed synthetic sample; tools/download_sharegpt.sh pulls the
    /// real dataset.
    #[arg(long, default_value = "data/sharegpt_sample.json")]
    input: PathBuf,

    /// Router URL, e.g. http://localhost:3000. Must speak OpenAI chat
    /// completions. The policy the router is running with is reported in
    /// its /health endpoint and is included in the results header.
    #[arg(long, default_value = "http://localhost:3000")]
    url: String,

    /// Model name sent in the chat completions request.
    #[arg(long, default_value = "default")]
    model: String,

    /// Target arrival rate in requests per second.
    #[arg(long, default_value_t = 20.0)]
    rate: f64,

    /// Max in-flight requests (back-pressure). Protects the router and
    /// workers from an unbounded fanout when the backend saturates.
    #[arg(long, default_value_t = 32)]
    concurrency: usize,

    /// Cap on number of replay turns.
    #[arg(long)]
    max_requests: Option<usize>,

    /// Max tokens the worker should generate per request. vLLM honors this.
    #[arg(long, default_value_t = 128)]
    max_tokens: usize,

    /// Where to write results.
    #[arg(long, default_value = "results")]
    out_dir: PathBuf,

    /// Suffix tag for the output file name (e.g. "prefix_aware").
    #[arg(long, default_value = "live")]
    tag: String,
}

#[derive(Debug, Clone, Copy)]
struct RequestResult {
    ttft_us: f64,
    e2e_us: f64,
    output_tokens: usize,
    status: u16,
    cache_hit: bool,
}

impl RequestResult {
    fn tpot_us(&self) -> f64 {
        if self.output_tokens <= 1 {
            return 0.0;
        }
        let decode_us = self.e2e_us - self.ttft_us;
        decode_us / (self.output_tokens.saturating_sub(1) as f64).max(1.0)
    }
}

async fn fetch_policy(client: &reqwest::Client, url: &str) -> String {
    let probe = format!("{}/health", url.trim_end_matches('/'));
    match client.get(&probe).send().await {
        Ok(r) => match r.json::<Value>().await {
            Ok(v) => v
                .get("policy")
                .and_then(Value::as_str)
                .unwrap_or("unknown")
                .to_string(),
            Err(_) => "unknown".to_string(),
        },
        Err(_) => "unreachable".to_string(),
    }
}

async fn send_one(
    client: reqwest::Client,
    url: String,
    model: String,
    prompt: String,
    max_tokens: usize,
) -> RequestResult {
    let body = json!({
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "stream": true,
        "max_tokens": max_tokens,
    });
    let target = format!("{}/v1/chat/completions", url.trim_end_matches('/'));
    let start = Instant::now();
    let resp = match client.post(&target).json(&body).send().await {
        Ok(r) => r,
        Err(_) => {
            return RequestResult {
                ttft_us: 0.0,
                e2e_us: start.elapsed().as_micros() as f64,
                output_tokens: 0,
                status: 599,
                cache_hit: false,
            };
        }
    };
    let status = resp.status().as_u16();
    let cache_hit = resp
        .headers()
        .get("x-router-prefix-cache-hit")
        .and_then(|v| v.to_str().ok())
        .map(|s| s == "true")
        .unwrap_or(false);

    let mut stream = resp.bytes_stream();
    let mut ttft: Option<Instant> = None;
    let mut output_tokens: usize = 0;
    let mut buf = Vec::new();
    while let Some(chunk) = stream.next().await {
        let bytes = match chunk {
            Ok(b) => b,
            Err(_) => break,
        };
        buf.extend_from_slice(&bytes);
        while let Some(idx) = find_sse_boundary(&buf) {
            let event = buf.drain(..idx).collect::<Vec<u8>>();
            buf.drain(..2);
            if let Some(payload) = parse_sse_data(&event) {
                if payload == "[DONE]" {
                    continue;
                }
                if let Ok(v) = serde_json::from_str::<Value>(&payload) {
                    if has_content_delta(&v) {
                        if ttft.is_none() {
                            ttft = Some(Instant::now());
                        }
                        output_tokens += 1;
                    }
                }
            }
        }
    }
    let end = Instant::now();
    let ttft_us = ttft
        .map(|t| t.saturating_duration_since(start).as_micros() as f64)
        .unwrap_or(0.0);
    let e2e_us = end.saturating_duration_since(start).as_micros() as f64;
    RequestResult {
        ttft_us,
        e2e_us,
        output_tokens,
        status,
        cache_hit,
    }
}

fn find_sse_boundary(buf: &[u8]) -> Option<usize> {
    buf.windows(2).position(|w| w == b"\n\n")
}

fn parse_sse_data(event: &[u8]) -> Option<String> {
    let text = std::str::from_utf8(event).ok()?;
    for line in text.split('\n') {
        if let Some(rest) = line.strip_prefix("data: ") {
            return Some(rest.trim().to_string());
        }
    }
    None
}

fn has_content_delta(v: &Value) -> bool {
    v.get("choices")
        .and_then(Value::as_array)
        .and_then(|a| a.first())
        .and_then(|c| c.get("delta"))
        .and_then(|d| d.get("content"))
        .is_some()
}

fn percentile(xs: &mut [f64], p: f64) -> f64 {
    if xs.is_empty() {
        return 0.0;
    }
    xs.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let idx = ((xs.len() as f64) * p / 100.0).ceil() as usize;
    let idx = idx.clamp(1, xs.len()) - 1;
    xs[idx]
}

#[tokio::main]
async fn main() -> Result<()> {
    let cli = Cli::parse();
    let mut convs = sharegpt::load(&cli.input)?;
    if let Some(cap) = cli.max_requests {
        let mut remaining = cap;
        convs.retain(|c| {
            let n = c.conversations.iter().filter(|t| t.from == "human").count();
            if n == 0 {
                return false;
            }
            if remaining == 0 {
                return false;
            }
            remaining = remaining.saturating_sub(n);
            true
        });
    }
    let mut replay: Vec<ReplayRequest> = sharegpt::flatten(&convs);
    if let Some(cap) = cli.max_requests {
        replay.truncate(cap);
    }
    anyhow::ensure!(!replay.is_empty(), "no replay requests extracted");

    let client = reqwest::Client::builder()
        .pool_idle_timeout(Duration::from_secs(90))
        .timeout(Duration::from_secs(300))
        .build()
        .context("build reqwest client")?;

    let policy = fetch_policy(&client, &cli.url).await;
    eprintln!(
        "replay against {} (policy={}, rate={:.1} req/s, concurrency={}, turns={})",
        cli.url,
        policy,
        cli.rate,
        cli.concurrency,
        replay.len()
    );

    let inter_arrival = Duration::from_secs_f64(1.0 / cli.rate.max(1e-6));
    let results: Arc<Mutex<Vec<RequestResult>>> = Arc::new(Mutex::new(Vec::new()));
    let semaphore = Arc::new(tokio::sync::Semaphore::new(cli.concurrency.max(1)));

    let wall_start = Instant::now();
    let mut handles = Vec::new();
    for r in replay.iter() {
        let permit = semaphore.clone().acquire_owned().await.unwrap();
        let client = client.clone();
        let url = cli.url.clone();
        let model = cli.model.clone();
        let prompt = r.prompt_text.clone();
        let max_tokens = cli.max_tokens;
        let results = Arc::clone(&results);
        handles.push(tokio::spawn(async move {
            let res = send_one(client, url, model, prompt, max_tokens).await;
            results.lock().await.push(res);
            drop(permit);
        }));
        tokio::time::sleep(inter_arrival).await;
    }
    for h in handles {
        let _ = h.await;
    }
    let wall_elapsed = wall_start.elapsed();

    let results = results.lock().await.clone();
    let mut e2e: Vec<f64> = results.iter().map(|r| r.e2e_us).collect();
    let mut ttft: Vec<f64> = results.iter().filter(|r| r.ttft_us > 0.0).map(|r| r.ttft_us).collect();
    let mut tpot: Vec<f64> = results
        .iter()
        .filter(|r| r.output_tokens > 1)
        .map(|r| r.tpot_us())
        .collect();
    let ok = results.iter().filter(|r| r.status >= 200 && r.status < 300).count();
    let errors = results.len() - ok;
    let cache_hits = results.iter().filter(|r| r.cache_hit).count();
    let hit_rate = if results.is_empty() {
        0.0
    } else {
        cache_hits as f64 / results.len() as f64
    };

    let us_to_ms = |x: f64| x / 1_000.0;

    let mut md = String::new();
    md.push_str(&format!(
        "# ShareGPT live replay results\n\nTarget: `{}` (policy=`{}`)  \nInput: `{}`  \nTurns: {}  \nTarget rate: {:.1} req/s  \nConcurrency cap: {}  \nmax_tokens: {}  \nSuccessful: {}  \nErrors: {}  \nWall time: {:.2}s  \nAchieved rate: {:.2} req/s\n\n",
        cli.url,
        policy,
        cli.input.display(),
        results.len(),
        cli.rate,
        cli.concurrency,
        cli.max_tokens,
        ok,
        errors,
        wall_elapsed.as_secs_f64(),
        results.len() as f64 / wall_elapsed.as_secs_f64().max(1e-6),
    ));
    md.push_str(
        "| metric      | P50 ms  | P95 ms  | P99 ms  |\n|-------------|---------|---------|---------|\n",
    );
    md.push_str(&format!(
        "| e2e         | {:>7.1} | {:>7.1} | {:>7.1} |\n",
        us_to_ms(percentile(&mut e2e, 50.0)),
        us_to_ms(percentile(&mut e2e, 95.0)),
        us_to_ms(percentile(&mut e2e, 99.0)),
    ));
    md.push_str(&format!(
        "| TTFT        | {:>7.1} | {:>7.1} | {:>7.1} |\n",
        us_to_ms(percentile(&mut ttft, 50.0)),
        us_to_ms(percentile(&mut ttft, 95.0)),
        us_to_ms(percentile(&mut ttft, 99.0)),
    ));
    md.push_str(&format!(
        "| TPOT        | {:>7.2} | {:>7.2} | {:>7.2} |\n",
        us_to_ms(percentile(&mut tpot, 50.0)),
        us_to_ms(percentile(&mut tpot, 95.0)),
        us_to_ms(percentile(&mut tpot, 99.0)),
    ));
    md.push_str(&format!(
        "\nRouter-reported prefix cache hit rate: {:.1}%\n",
        hit_rate * 100.0
    ));

    fs::create_dir_all(&cli.out_dir)
        .with_context(|| format!("create {}", cli.out_dir.display()))?;
    let md_path = cli
        .out_dir
        .join(format!("sharegpt-replay-live-{}.md", cli.tag));
    let json_path = cli
        .out_dir
        .join(format!("sharegpt-replay-live-{}.json", cli.tag));
    fs::write(&md_path, &md).context("write markdown")?;
    let mut e2e2: Vec<f64> = results.iter().map(|r| r.e2e_us).collect();
    let mut ttft2: Vec<f64> = results
        .iter()
        .filter(|r| r.ttft_us > 0.0)
        .map(|r| r.ttft_us)
        .collect();
    let j = json!({
        "url": cli.url,
        "policy": policy,
        "input": cli.input.to_string_lossy(),
        "rate": cli.rate,
        "concurrency": cli.concurrency,
        "max_tokens": cli.max_tokens,
        "turns": results.len(),
        "ok": ok,
        "errors": errors,
        "wall_elapsed_s": wall_elapsed.as_secs_f64(),
        "cache_hit_rate": hit_rate,
        "p50_e2e_ms": us_to_ms(percentile(&mut e2e2, 50.0)),
        "p95_e2e_ms": us_to_ms(percentile(&mut e2e2, 95.0)),
        "p99_e2e_ms": us_to_ms(percentile(&mut e2e2, 99.0)),
        "p50_ttft_ms": us_to_ms(percentile(&mut ttft2, 50.0)),
        "p99_ttft_ms": us_to_ms(percentile(&mut ttft2, 99.0)),
    });
    fs::write(&json_path, serde_json::to_string_pretty(&j)?).context("write json")?;

    print!("{md}");
    eprintln!("wrote {} and {}", md_path.display(), json_path.display());
    Ok(())
}
