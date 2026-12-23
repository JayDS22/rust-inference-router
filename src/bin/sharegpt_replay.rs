//! ShareGPT replay harness.
//!
//! Loads a ShareGPT v3 JSON file, flattens conversations into per-turn
//! requests (each turn carries the full chat history to that point), and
//! replays the sequence through each of the four Phase 1 routing policies
//! at 1x / 3x / 10x of a configurable baseline arrival rate. For every
//! (policy, rate) cell, emits P50 / P95 / P99 of end-to-end latency, TTFT,
//! TPOT, and the prefix cache-hit rate.
//!
//! Not a vLLM invocation: per-request latency comes from the simulator in
//! src/simulator.rs. The point is apples-to-apples comparison of routing
//! decisions under identical workload and backend model. See
//! results/sharegpt-replay.md for the headline table.

use std::fs;
use std::path::PathBuf;

use anyhow::{Context, Result};
use clap::Parser;
use serde_json::json;

use rust_inference_router::policies::{
    ConsistentHashPolicy, LeastLoadedPolicy, PrefixAwarePolicy, RoundRobinPolicy, RoutingPolicy,
};
use rust_inference_router::router::WorkerId;
use rust_inference_router::sharegpt::{self, ReplayRequest};
use rust_inference_router::simulator::{SimConfig, SimRequest, SimStats, Simulator};

#[derive(Parser, Debug)]
#[command(name = "sharegpt_replay", about = "Replay ShareGPT v3 through 4 routing policies")]
struct Cli {
    /// Path to ShareGPT JSON. Use data/sharegpt_sample.json for a committed
    /// synthetic sample; tools/download_sharegpt.sh pulls the real dataset.
    #[arg(long, default_value = "data/sharegpt_sample.json")]
    input: PathBuf,

    /// Base arrival rate in requests per second. Multiplied by each entry in --rates.
    #[arg(long, default_value_t = 50.0)]
    base_rate: f64,

    /// Comma-separated rate multipliers, e.g. "1,3,10".
    #[arg(long, default_value = "1,3,10")]
    rates: String,

    /// Worker pool size.
    #[arg(long, default_value_t = 4)]
    workers: usize,

    /// Cap on number of conversations to load (for quick runs).
    #[arg(long)]
    max_conversations: Option<usize>,

    /// Where to write results.
    #[arg(long, default_value = "results")]
    out_dir: PathBuf,

    /// Seed used to shuffle arrival pacing (deterministic given same seed).
    #[arg(long, default_value_t = 42)]
    seed: u64,

    /// Prefill microseconds per prompt token (batched 7B-model estimate).
    #[arg(long, default_value_t = 2_000.0)]
    prefill_us_per_token: f64,

    /// Decode microseconds per output token (batched 7B-model estimate).
    #[arg(long, default_value_t = 500.0)]
    decode_us_per_token: f64,

    /// Prefill speedup factor when the prefix hits the worker's KV cache.
    /// RadixAttention paper reports 2x to 20x; 10x is the midpoint.
    #[arg(long, default_value_t = 10.0)]
    cache_speedup: f64,

    /// Concurrent service lanes per worker. Models vLLM continuous batching:
    /// a vLLM worker with max_batch=32 can prefill up to ~8 requests in
    /// parallel before prefill bandwidth saturates.
    #[arg(long, default_value_t = 8)]
    worker_lanes: usize,
}

fn parse_rates(s: &str) -> Result<Vec<f64>> {
    s.split(',')
        .map(|p| p.trim().parse::<f64>().context("rate multiplier"))
        .collect()
}

fn worker_ids(n: usize) -> Vec<WorkerId> {
    (0..n).map(|i| format!("w{i}")).collect()
}

fn build_policy(name: &str, workers: Vec<WorkerId>) -> Box<dyn RoutingPolicy> {
    match name {
        "round_robin" => Box::new(RoundRobinPolicy::new(workers)),
        "least_loaded" => Box::new(LeastLoadedPolicy::new(workers)),
        "consistent_hash" => Box::new(ConsistentHashPolicy::new(workers)),
        "prefix_aware" => Box::new(PrefixAwarePolicy::new(workers)),
        other => panic!("unknown policy {other}"),
    }
}

fn build_sim_requests(
    replay: &[ReplayRequest],
    inter_arrival_us: f64,
    seed: u64,
) -> Vec<SimRequest> {
    use rand::rngs::StdRng;
    use rand::{Rng, SeedableRng};
    let mut rng = StdRng::seed_from_u64(seed);
    let mut now = 0.0f64;
    replay
        .iter()
        .map(|r| {
            let jitter: f64 = rng.gen_range(0.5..1.5);
            now += inter_arrival_us * jitter;
            SimRequest {
                prompt_tokens: r.prompt_tokens.clone(),
                output_tokens: r.output_tokens,
                arrival_us: now,
            }
        })
        .collect()
}

fn run_one(
    name: &str,
    workers: Vec<WorkerId>,
    requests: &[SimRequest],
    cfg: SimConfig,
) -> SimStats {
    let mut policy = build_policy(name, workers);
    let mut sim = Simulator::new(policy.as_mut(), cfg);
    sim.run(requests)
}

fn us_to_ms(us: f64) -> f64 {
    us / 1_000.0
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    let rates = parse_rates(&cli.rates)?;

    let mut convs = sharegpt::load(&cli.input)?;
    if let Some(cap) = cli.max_conversations {
        convs.truncate(cap);
    }
    let replay = sharegpt::flatten(&convs);
    anyhow::ensure!(!replay.is_empty(), "no replay requests extracted");
    eprintln!(
        "loaded {} conversations, {} replay turns",
        convs.len(),
        replay.len()
    );

    let workers = worker_ids(cli.workers);
    let cfg = SimConfig {
        prefill_us_per_token: cli.prefill_us_per_token,
        decode_us_per_token: cli.decode_us_per_token,
        cache_speedup: cli.cache_speedup,
        worker_lanes: cli.worker_lanes.max(1),
    };

    let policy_names = [
        "round_robin",
        "least_loaded",
        "consistent_hash",
        "prefix_aware",
    ];

    fs::create_dir_all(&cli.out_dir)
        .with_context(|| format!("create {}", cli.out_dir.display()))?;

    let mut md = String::new();
    md.push_str(
        "# ShareGPT replay results\n\n\
Replays a ShareGPT v3 conversation log through all four Phase 1 routing policies and\n\
measures P50/P95/P99 end-to-end latency, time-to-first-token (TTFT), time-per-output-token\n\
(TPOT), and prefix KV-cache hit rate. Per-request latency is produced by the deterministic\n\
queueing simulator in `src/simulator.rs` (prefill + decode, cache-hit sensitive, per-worker\n\
busy-until queue with configurable continuous-batching lanes). Running real vLLM would\n\
require GPUs; the simulator parameters below are calibrated to published 7B-model numbers.\n\n\
Repro:\n\
```bash\n\
cargo run --release --bin sharegpt_replay -- --input data/sharegpt_sample.json\n\
# full dataset (~200MB download):\n\
tools/download_sharegpt.sh && cargo run --release --bin sharegpt_replay -- --input data/sharegpt_v3.json\n\
```\n\n",
    );
    md.push_str(&format!(
        "input: `{}`  \nreplay turns: {}  \nworkers: {}  \nworker lanes (continuous batching): {}  \nbase rate: {:.1} req/s  \nprefill: {:.0} us/token  \ndecode: {:.0} us/token  \ncache speedup: {:.1}x  \nseed: {}\n\n",
        cli.input.display(),
        replay.len(),
        cli.workers,
        cfg.worker_lanes,
        cli.base_rate,
        cli.prefill_us_per_token,
        cli.decode_us_per_token,
        cli.cache_speedup,
        cli.seed,
    ));

    let mut full_json = serde_json::Map::new();
    full_json.insert("input".to_string(), json!(cli.input.to_string_lossy()));
    full_json.insert("workers".to_string(), json!(cli.workers));
    full_json.insert("replay_turns".to_string(), json!(replay.len()));
    full_json.insert(
        "base_rate".to_string(),
        json!(cli.base_rate),
    );
    full_json.insert("cells".to_string(), json!([]));
    let mut cells = Vec::new();

    for rate_mult in &rates {
        let eff_rate = cli.base_rate * rate_mult;
        let inter_arrival_us = 1_000_000.0 / eff_rate.max(1e-6);
        let requests = build_sim_requests(&replay, inter_arrival_us, cli.seed);

        md.push_str(&format!(
            "## {}x rate ({:.1} req/s target)\n\n| policy          | cache hit | P50 e2e ms | P95 e2e ms | P99 e2e ms | P50 TTFT ms | P99 TTFT ms | TPOT ms/tok |\n|-----------------|-----------|------------|------------|------------|-------------|-------------|-------------|\n",
            rate_mult, eff_rate,
        ));

        for name in &policy_names {
            let stats = run_one(name, workers.clone(), &requests, cfg);
            let p50 = us_to_ms(stats.percentile(|r| r.e2e_us, 50.0));
            let p95 = us_to_ms(stats.percentile(|r| r.e2e_us, 95.0));
            let p99 = us_to_ms(stats.percentile(|r| r.e2e_us, 99.0));
            let ttft50 = us_to_ms(stats.percentile(|r| r.ttft_us, 50.0));
            let ttft99 = us_to_ms(stats.percentile(|r| r.ttft_us, 99.0));
            let tpot = us_to_ms(stats.percentile(|r| r.tpot_us, 50.0));
            let hit = stats.cache_hit_rate() * 100.0;
            md.push_str(&format!(
                "| {:<15} | {:>7.1}%  | {:>10.1} | {:>10.1} | {:>10.1} | {:>11.1} | {:>11.1} | {:>11.2} |\n",
                name, hit, p50, p95, p99, ttft50, ttft99, tpot,
            ));
            let mut per_worker: Vec<(&String, &u64)> =
                stats.per_worker_requests.iter().collect();
            per_worker.sort_by(|a, b| a.0.cmp(b.0));
            cells.push(json!({
                "rate_multiplier": rate_mult,
                "effective_rate_rps": eff_rate,
                "policy": name,
                "cache_hit_rate": stats.cache_hit_rate(),
                "p50_e2e_ms": p50,
                "p95_e2e_ms": p95,
                "p99_e2e_ms": p99,
                "p50_ttft_ms": ttft50,
                "p99_ttft_ms": ttft99,
                "p50_tpot_ms": tpot,
                "per_worker": per_worker.iter().map(|(k, v)| (k.to_string(), **v)).collect::<std::collections::BTreeMap<_, _>>(),
            }));
        }
        md.push('\n');
    }

    full_json.insert("cells".to_string(), json!(cells));
    let md_path = cli.out_dir.join("sharegpt-replay.md");
    let json_path = cli.out_dir.join("sharegpt-replay.json");
    fs::write(&md_path, &md).with_context(|| format!("write {}", md_path.display()))?;
    fs::write(
        &json_path,
        serde_json::to_string_pretty(&serde_json::Value::Object(full_json))?,
    )
    .with_context(|| format!("write {}", json_path.display()))?;

    print!("{md}");
    eprintln!("wrote {} and {}", md_path.display(), json_path.display());
    Ok(())
}
