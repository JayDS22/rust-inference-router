//! Deterministic queueing simulator for the ShareGPT replay harness.
//!
//! Why simulate: a full Phase 2 that spun up vLLM workers to measure real
//! latency would require GPUs we do not have. The simulator models the two
//! numbers that matter for routing comparison: per-request prefill cost
//! (cache-hit sensitive) and decode cost. Worker contention is modeled as a
//! single-lane busy-until queue per worker.
//!
//! Model (per request r, on chosen worker w):
//!   start      = max(arrival, w.busy_until)
//!   prefill_us = tokens(r) * PREFILL_US_PER_TOKEN / cache_speedup_factor
//!   decode_us  = output_tokens(r) * DECODE_US_PER_TOKEN
//!   finish     = start + prefill + decode
//!   w.busy_until = finish
//!   ttft       = (start + prefill) - arrival
//!   tpot       = decode / output_tokens
//!   e2e        = finish - arrival
//!
//! Prefix-aware cache hits get a prefill speedup (default 5x), matching
//! published RadixAttention numbers where shared prefix tokens skip prefill.
//! The queueing term is what punishes a policy that concentrates all traffic
//! on one hot worker without regard for load.

use std::collections::HashMap;

use crate::policies::RoutingPolicy;
use crate::router::WorkerId;

#[derive(Debug, Clone, Copy)]
pub struct SimConfig {
    pub prefill_us_per_token: f64,
    pub decode_us_per_token: f64,
    pub cache_speedup: f64,
    pub worker_lanes: usize,
}

impl Default for SimConfig {
    fn default() -> Self {
        Self {
            prefill_us_per_token: 500.0,
            decode_us_per_token: 20_000.0,
            cache_speedup: 5.0,
            worker_lanes: 1,
        }
    }
}

#[derive(Debug, Clone)]
pub struct SimRequest {
    pub prompt_tokens: Vec<u32>,
    pub output_tokens: usize,
    pub arrival_us: f64,
}

#[derive(Debug, Clone, Copy)]
pub struct SimResult {
    pub ttft_us: f64,
    pub tpot_us: f64,
    pub e2e_us: f64,
    pub prefill_us: f64,
    pub cache_hit: bool,
}

#[derive(Debug)]
pub struct SimStats {
    pub results: Vec<SimResult>,
    pub per_worker_requests: HashMap<WorkerId, u64>,
}

impl SimStats {
    pub fn total(&self) -> usize {
        self.results.len()
    }

    pub fn cache_hit_rate(&self) -> f64 {
        if self.results.is_empty() {
            return 0.0;
        }
        let hits = self.results.iter().filter(|r| r.cache_hit).count() as f64;
        hits / self.results.len() as f64
    }

    pub fn percentile(&self, pick: impl Fn(&SimResult) -> f64, p: f64) -> f64 {
        if self.results.is_empty() {
            return 0.0;
        }
        let mut xs: Vec<f64> = self.results.iter().map(pick).collect();
        xs.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let idx = ((xs.len() as f64) * p / 100.0).ceil() as usize;
        let idx = idx.clamp(1, xs.len()) - 1;
        xs[idx]
    }
}

pub struct Simulator<'p> {
    pub config: SimConfig,
    pub policy: &'p mut dyn RoutingPolicy,
    busy_until: HashMap<WorkerId, Vec<f64>>,
}

impl<'p> Simulator<'p> {
    pub fn new(policy: &'p mut dyn RoutingPolicy, config: SimConfig) -> Self {
        Self {
            config,
            policy,
            busy_until: HashMap::new(),
        }
    }

    pub fn run(&mut self, requests: &[SimRequest]) -> SimStats {
        let mut results = Vec::with_capacity(requests.len());
        let mut per_worker: HashMap<WorkerId, u64> = HashMap::new();
        for req in requests {
            let (worker, _exact, radix_hit) = self.policy.route(&req.prompt_tokens);
            let lanes = self
                .busy_until
                .entry(worker.clone())
                .or_insert_with(|| vec![0.0; self.config.worker_lanes.max(1)]);
            let (idx, earliest) = lanes
                .iter()
                .enumerate()
                .min_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Equal))
                .map(|(i, v)| (i, *v))
                .unwrap_or((0, 0.0));
            let start = req.arrival_us.max(earliest);
            let prefill_factor = if radix_hit {
                1.0 / self.config.cache_speedup.max(1.0)
            } else {
                1.0
            };
            let prefill_us =
                (req.prompt_tokens.len() as f64) * self.config.prefill_us_per_token * prefill_factor;
            let decode_us = (req.output_tokens as f64) * self.config.decode_us_per_token;
            let finish = start + prefill_us + decode_us;
            lanes[idx] = finish;
            let ttft = (start + prefill_us) - req.arrival_us;
            let tpot = if req.output_tokens > 0 {
                decode_us / req.output_tokens as f64
            } else {
                decode_us
            };
            let e2e = finish - req.arrival_us;
            results.push(SimResult {
                ttft_us: ttft,
                tpot_us: tpot,
                e2e_us: e2e,
                prefill_us,
                cache_hit: radix_hit,
            });
            *per_worker.entry(worker).or_insert(0) += 1;
        }
        SimStats {
            results,
            per_worker_requests: per_worker,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::policies::{PrefixAwarePolicy, RoundRobinPolicy};
    use crate::router::WorkerId;

    fn workers(n: usize) -> Vec<WorkerId> {
        (0..n).map(|i| format!("w{i}")).collect()
    }

    #[test]
    fn simulator_produces_valid_latencies() {
        let mut policy = RoundRobinPolicy::new(workers(2));
        let cfg = SimConfig::default();
        let mut sim = Simulator::new(&mut policy, cfg);
        let req = SimRequest {
            prompt_tokens: vec![1, 2, 3, 4],
            output_tokens: 10,
            arrival_us: 0.0,
        };
        let stats = sim.run(&[req]);
        assert_eq!(stats.total(), 1);
        let r = stats.results[0];
        assert!(r.ttft_us > 0.0);
        assert!(r.e2e_us >= r.ttft_us);
    }

    #[test]
    fn cache_hit_reduces_prefill() {
        let mut policy = PrefixAwarePolicy::new(workers(2));
        let cfg = SimConfig {
            cache_speedup: 10.0,
            ..SimConfig::default()
        };
        let mut sim = Simulator::new(&mut policy, cfg);
        let prompt: Vec<u32> = (0..16).collect();
        let requests = vec![
            SimRequest {
                prompt_tokens: prompt.clone(),
                output_tokens: 10,
                arrival_us: 0.0,
            },
            SimRequest {
                prompt_tokens: prompt.clone(),
                output_tokens: 10,
                arrival_us: 1_000_000.0,
            },
        ];
        let stats = sim.run(&requests);
        let r0 = stats.results[0];
        let r1 = stats.results[1];
        assert!(!r0.cache_hit);
        assert!(r1.cache_hit);
        assert!(r1.prefill_us < r0.prefill_us);
    }

    #[test]
    fn queueing_delays_second_request_to_same_worker() {
        let mut policy = PrefixAwarePolicy::new(workers(1));
        let cfg = SimConfig::default();
        let mut sim = Simulator::new(&mut policy, cfg);
        let requests = vec![
            SimRequest {
                prompt_tokens: vec![1, 2, 3],
                output_tokens: 100,
                arrival_us: 0.0,
            },
            SimRequest {
                prompt_tokens: vec![4, 5, 6],
                output_tokens: 100,
                arrival_us: 1.0,
            },
        ];
        let stats = sim.run(&requests);
        let r1 = stats.results[1];
        assert!(
            r1.ttft_us > cfg.prefill_us_per_token * 3.0,
            "second request should be queued behind first"
        );
    }

    #[test]
    fn percentile_bounds_are_sane() {
        let mut policy = RoundRobinPolicy::new(workers(4));
        let cfg = SimConfig::default();
        let mut sim = Simulator::new(&mut policy, cfg);
        let requests: Vec<SimRequest> = (0..100)
            .map(|i| SimRequest {
                prompt_tokens: vec![i as u32; 10],
                output_tokens: 20,
                arrival_us: i as f64 * 10_000.0,
            })
            .collect();
        let stats = sim.run(&requests);
        let p50 = stats.percentile(|r| r.e2e_us, 50.0);
        let p99 = stats.percentile(|r| r.e2e_us, 99.0);
        assert!(p50 > 0.0);
        assert!(p99 >= p50);
    }
}
