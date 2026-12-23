//! Lightweight counters and gauges for the Prometheus text format.
//!
//! ponytail: hand-rolled, not the prometheus crate, because we need exactly
//! six series and the crate is a 10x dep cost for that. Upgrade path: swap
//! in `prometheus` if we add histograms, exemplars, or label cardinality.

use std::collections::HashMap;
use std::fmt::Write;
use std::sync::atomic::{AtomicU64, Ordering};

use parking_lot::RwLock;

#[derive(Debug, Default)]
pub struct Metrics {
    pub requests_total: AtomicU64,
    pub routing_errors_total: AtomicU64,
    pub worker_errors_total: AtomicU64,
    pub cache_hits_total: AtomicU64,
    pub cache_misses_total: AtomicU64,
    /// Per-worker request counter.
    pub per_worker_requests: RwLock<HashMap<String, u64>>,
}

impl Metrics {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn record_request(&self, worker_id: &str, cache_hit: bool) {
        self.requests_total.fetch_add(1, Ordering::Relaxed);
        if cache_hit {
            self.cache_hits_total.fetch_add(1, Ordering::Relaxed);
        } else {
            self.cache_misses_total.fetch_add(1, Ordering::Relaxed);
        }
        let mut per = self.per_worker_requests.write();
        *per.entry(worker_id.to_string()).or_insert(0) += 1;
    }

    pub fn record_routing_error(&self) {
        self.routing_errors_total.fetch_add(1, Ordering::Relaxed);
    }

    pub fn record_worker_error(&self) {
        self.worker_errors_total.fetch_add(1, Ordering::Relaxed);
    }

    pub fn render_prometheus(&self) -> String {
        let mut s = String::with_capacity(1024);
        let counters = [
            (
                "router_requests_total",
                "Total chat completion requests accepted by the router",
                self.requests_total.load(Ordering::Relaxed),
            ),
            (
                "router_routing_errors_total",
                "Requests that failed before reaching a worker (no healthy worker, etc.)",
                self.routing_errors_total.load(Ordering::Relaxed),
            ),
            (
                "router_worker_errors_total",
                "Worker-side failures on forwarded requests",
                self.worker_errors_total.load(Ordering::Relaxed),
            ),
            (
                "router_cache_hits_total",
                "Requests routed via longest-prefix match (prefix cache hit)",
                self.cache_hits_total.load(Ordering::Relaxed),
            ),
            (
                "router_cache_misses_total",
                "Requests routed via consistent-hash or least-loaded fallback",
                self.cache_misses_total.load(Ordering::Relaxed),
            ),
        ];
        for (name, help, val) in counters {
            writeln!(s, "# HELP {name} {help}").ok();
            writeln!(s, "# TYPE {name} counter").ok();
            writeln!(s, "{name} {val}").ok();
        }
        let per = self.per_worker_requests.read();
        writeln!(
            s,
            "# HELP router_worker_requests_total Requests forwarded per worker id"
        )
        .ok();
        writeln!(s, "# TYPE router_worker_requests_total counter").ok();
        let mut rows: Vec<(&String, &u64)> = per.iter().collect();
        rows.sort_by(|a, b| a.0.cmp(b.0));
        for (wid, n) in rows {
            let safe = wid.replace('"', "\\\"");
            writeln!(s, "router_worker_requests_total{{worker=\"{safe}\"}} {n}").ok();
        }
        s
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn records_and_renders() {
        let m = Metrics::new();
        m.record_request("w1", true);
        m.record_request("w2", false);
        m.record_routing_error();
        m.record_worker_error();
        let text = m.render_prometheus();
        assert!(text.contains("router_requests_total 2"));
        assert!(text.contains("router_cache_hits_total 1"));
        assert!(text.contains("router_cache_misses_total 1"));
        assert!(text.contains("router_routing_errors_total 1"));
        assert!(text.contains("router_worker_errors_total 1"));
        assert!(text.contains("router_worker_requests_total{worker=\"w1\"} 1"));
        assert!(text.contains("router_worker_requests_total{worker=\"w2\"} 1"));
    }

    #[test]
    fn escapes_quotes_in_worker_ids() {
        let m = Metrics::new();
        m.record_request("evil\"id", false);
        let text = m.render_prometheus();
        assert!(text.contains("worker=\"evil\\\"id\""));
    }
}
