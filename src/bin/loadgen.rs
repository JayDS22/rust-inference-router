//! Loadgen: compare four routing policies on identical workloads.
//!
//! Runs each policy on an identical generated request stream and reports
//! cache-hit rate, miss decomposition, routing-decision latency (P50/P95/P99),
//! per-worker distribution, and RSS. CPU-only; no network, no GPU.

use std::collections::HashMap;
use std::fs;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use anyhow::{Context, Result};
use clap::Parser;
use serde_json::json;

use rust_inference_router::policies::{
    ConsistentHashPolicy, LeastLoadedPolicy, PrefixAwarePolicy, RoundRobinPolicy, RoutingPolicy,
};
use rust_inference_router::router::WorkerId;
use rust_inference_router::workload::{generate_requests, Workload};

#[derive(Parser, Debug)]
#[command(
    name = "loadgen",
    about = "Measure KV-cache-aware router against baseline policies"
)]
struct Args {
    #[arg(long, default_value_t = 10_000)]
    requests: usize,

    #[arg(long, default_value = "zipf:1.1")]
    prefix_skew: String,

    #[arg(long, default_value_t = 1_000)]
    pool: usize,

    #[arg(long, default_value_t = 8)]
    workers: usize,

    #[arg(long, default_value_t = 64)]
    prefix_len: usize,

    #[arg(long, default_value_t = 42)]
    seed: u64,

    #[arg(long, default_value_t = false)]
    json: bool,

    #[arg(long, default_value_t = 1)]
    concurrency: usize,

    #[arg(long)]
    results_dir: Option<PathBuf>,
}

#[derive(Debug, Default)]
struct PolicyStats {
    exact_hits: u64,
    exact_misses: u64,
    radix_hits: u64,
    radix_misses: u64,
    miss_first_seen: u64,
    miss_fallback: u64,
    latencies_ns: Vec<u64>,
    per_worker: HashMap<WorkerId, u64>,
}

impl PolicyStats {
    fn merge(&mut self, other: PolicyStats) {
        self.exact_hits += other.exact_hits;
        self.exact_misses += other.exact_misses;
        self.radix_hits += other.radix_hits;
        self.radix_misses += other.radix_misses;
        self.miss_first_seen += other.miss_first_seen;
        self.miss_fallback += other.miss_fallback;
        self.latencies_ns.extend(other.latencies_ns);
        for (w, n) in other.per_worker {
            *self.per_worker.entry(w).or_insert(0) += n;
        }
    }

    fn total(&self) -> u64 {
        self.exact_hits + self.exact_misses
    }

    fn exact_hit_rate(&self) -> f64 {
        let t = self.total();
        if t == 0 {
            0.0
        } else {
            self.exact_hits as f64 / t as f64
        }
    }

    fn radix_hit_rate(&self) -> f64 {
        let t = self.radix_hits + self.radix_misses;
        if t == 0 {
            0.0
        } else {
            self.radix_hits as f64 / t as f64
        }
    }

    fn percentile(&self, p: f64) -> f64 {
        if self.latencies_ns.is_empty() {
            return 0.0;
        }
        let mut sorted = self.latencies_ns.clone();
        sorted.sort_unstable();
        let idx = ((sorted.len() as f64) * p / 100.0).ceil() as usize;
        let idx = idx.min(sorted.len()) - 1;
        sorted[idx] as f64 / 1_000.0
    }
}

fn worker_pool(n: usize) -> Vec<WorkerId> {
    (0..n).map(|i| format!("w{i}")).collect()
}

fn build_policy(name: &str, workers: Vec<WorkerId>) -> Box<dyn RoutingPolicy + Send> {
    match name {
        "round_robin" => Box::new(RoundRobinPolicy::new(workers)),
        "least_loaded" => Box::new(LeastLoadedPolicy::new(workers)),
        "consistent_hash" => Box::new(ConsistentHashPolicy::new(workers)),
        "prefix_aware" => Box::new(PrefixAwarePolicy::new(workers)),
        other => panic!("unknown policy {other}"),
    }
}

fn run_policy(
    name: &str,
    workers: Vec<WorkerId>,
    requests: &[Vec<u32>],
    concurrency: usize,
) -> PolicyStats {
    let policy = Arc::new(Mutex::new(build_policy(name, workers)));
    let prev_worker: Arc<Mutex<HashMap<Vec<u32>, WorkerId>>> = Arc::new(Mutex::new(HashMap::new()));

    let chunk_size = requests.len().div_ceil(concurrency.max(1));
    let chunks: Vec<&[Vec<u32>]> = requests.chunks(chunk_size).collect();

    thread::scope(|s| {
        let handles: Vec<_> = chunks
            .into_iter()
            .map(|chunk| {
                let policy = Arc::clone(&policy);
                let prev_worker = Arc::clone(&prev_worker);
                s.spawn(move || {
                    let mut local = PolicyStats::default();
                    for req in chunk {
                        let start = Instant::now();
                        let (worker, exact_hit, radix_hit) = {
                            let mut p = policy.lock().unwrap();
                            p.route(req)
                        };
                        let elapsed = start.elapsed().as_nanos() as u64;
                        local.latencies_ns.push(elapsed);
                        *local.per_worker.entry(worker.clone()).or_insert(0) += 1;
                        if exact_hit {
                            local.exact_hits += 1;
                        } else {
                            local.exact_misses += 1;
                            let mut prev = prev_worker.lock().unwrap();
                            match prev.get(req) {
                                None => local.miss_first_seen += 1,
                                Some(prev_w) if prev_w == &worker => local.miss_first_seen += 1,
                                Some(_) => local.miss_fallback += 1,
                            }
                            prev.insert(req.clone(), worker);
                        }
                        if radix_hit {
                            local.radix_hits += 1;
                        } else {
                            local.radix_misses += 1;
                        }
                    }
                    local
                })
            })
            .collect();
        let mut agg = PolicyStats::default();
        for h in handles {
            agg.merge(h.join().expect("policy thread panicked"));
        }
        agg
    })
}

fn rss_mb() -> Option<u64> {
    #[cfg(target_os = "linux")]
    {
        let status = fs::read_to_string("/proc/self/status").ok()?;
        for line in status.lines() {
            if let Some(rest) = line.strip_prefix("VmRSS:") {
                let kb: u64 = rest.split_whitespace().next()?.parse().ok()?;
                return Some(kb / 1024);
            }
        }
        None
    }
    #[cfg(not(target_os = "linux"))]
    {
        None
    }
}

fn render_markdown(
    args: &Args,
    workload_label: &str,
    results: &[(&str, PolicyStats)],
    rss: Option<u64>,
) -> String {
    let mut s = String::new();
    s.push_str(&format!(
        "workload: requests={}, pool={}, workers={}, skew={}, prefix_len={}, concurrency={}, seed={}\n\n",
        args.requests,
        args.pool,
        args.workers,
        workload_label,
        args.prefix_len,
        args.concurrency,
        args.seed,
    ));
    s.push_str("| policy          | exact hit | radix hit | miss: first-seen | miss: fallback | P50 μs | P95 μs | P99 μs |\n");
    s.push_str("|-----------------|-----------|-----------|------------------|----------------|--------|--------|--------|\n");
    for (name, stats) in results {
        s.push_str(&format!(
            "| {:<15} | {:>8.2}% | {:>8.2}% | {:>16} | {:>14} | {:>6.1} | {:>6.1} | {:>6.1} |\n",
            name,
            stats.exact_hit_rate() * 100.0,
            stats.radix_hit_rate() * 100.0,
            stats.miss_first_seen,
            stats.miss_fallback,
            stats.percentile(50.0),
            stats.percentile(95.0),
            stats.percentile(99.0),
        ));
    }
    s.push('\n');
    if let Some((_, pa_stats)) = results.iter().find(|(n, _)| *n == "prefix_aware") {
        let mut pairs: Vec<_> = pa_stats.per_worker.iter().collect();
        pairs.sort_by(|a, b| a.0.cmp(b.0));
        let dist: Vec<String> = pairs.iter().map(|(w, n)| format!("{w}: {n}")).collect();
        s.push_str(&format!(
            "Per-worker request distribution (prefix_aware): {}\n",
            dist.join(", ")
        ));
    }
    match rss {
        Some(mb) => s.push_str(&format!("RSS high-water: {mb} MB\n")),
        None => s.push_str("RSS high-water: n/a (non-Linux)\n"),
    }
    s
}

fn render_json(
    args: &Args,
    workload_label: &str,
    results: &[(&str, PolicyStats)],
    rss: Option<u64>,
) -> String {
    let policies: Vec<_> = results
        .iter()
        .map(|(name, s)| {
            json!({
                "name": name,
                "exact_hits": s.exact_hits,
                "exact_misses": s.exact_misses,
                "radix_hits": s.radix_hits,
                "radix_misses": s.radix_misses,
                "miss_first_seen": s.miss_first_seen,
                "miss_fallback": s.miss_fallback,
                "exact_hit_rate": s.exact_hit_rate(),
                "radix_hit_rate": s.radix_hit_rate(),
                "p50_us": s.percentile(50.0),
                "p95_us": s.percentile(95.0),
                "p99_us": s.percentile(99.0),
                "per_worker": s.per_worker,
            })
        })
        .collect();
    let out = json!({
        "workload": {
            "requests": args.requests,
            "pool": args.pool,
            "workers": args.workers,
            "skew": workload_label,
            "prefix_len": args.prefix_len,
            "concurrency": args.concurrency,
            "seed": args.seed,
        },
        "policies": policies,
        "rss_mb": rss,
    });
    serde_json::to_string_pretty(&out).expect("serde_json pretty")
}

fn timestamp() -> String {
    let now = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_secs();
    format!("{now}")
}

fn main() -> Result<()> {
    let args = Args::parse();
    let workload =
        Workload::parse(&args.prefix_skew).map_err(|e| anyhow::anyhow!("--prefix-skew: {e}"))?;
    let workload_label = workload.label();

    let workers = worker_pool(args.workers);
    let requests = generate_requests(
        workload,
        args.pool,
        args.requests,
        args.prefix_len,
        args.seed,
    );

    let policy_names = [
        "round_robin",
        "least_loaded",
        "consistent_hash",
        "prefix_aware",
    ];
    let results: Vec<(&str, PolicyStats)> = policy_names
        .iter()
        .map(|name| {
            let stats = run_policy(name, workers.clone(), &requests, args.concurrency.max(1));
            (*name, stats)
        })
        .collect();

    let rss = rss_mb();
    let md = render_markdown(&args, &workload_label, &results, rss);
    let js = render_json(&args, &workload_label, &results, rss);

    if args.json {
        println!("{js}");
    } else {
        println!("{md}");
    }

    if let Some(dir) = args.results_dir.as_ref() {
        fs::create_dir_all(dir).with_context(|| format!("create {dir:?}"))?;
        let ts = timestamp();
        let safe_label = workload_label.replace(':', "-");
        let md_path = dir.join(format!("{safe_label}-{ts}.md"));
        let js_path = dir.join(format!("{safe_label}-{ts}.json"));
        fs::write(&md_path, &md).with_context(|| format!("write {md_path:?}"))?;
        fs::write(&js_path, &js).with_context(|| format!("write {js_path:?}"))?;
        eprintln!("wrote {} and {}", md_path.display(), js_path.display());
    }

    Ok(())
}
