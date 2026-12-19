//! Routing policies used by the benchmark harness.
//!
//! Each policy owns its own per-worker cache state so comparisons against
//! `prefix_aware` (the real Router) are apples-to-apples. Two hit models
//! are tracked side by side on every call to `route`:
//!
//!   - `exact_hit`: the chosen worker has previously seen this EXACT token
//!     sequence. Strict; useful for short-prompt workloads (zipf, chat).
//!     Reports 0% on RAG by construction because each RAG request has a
//!     unique trailing query token.
//!   - `radix_hit`: the chosen worker has previously seen ANY sequence that
//!     shares at least the first token with this one (per-worker radix
//!     tree). Captures chunk-level cache reuse the exact model cannot see,
//!     and gives RAG a meaningful metric.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::hash::{Hash, Hasher};
use std::sync::Arc;

use crate::radix::RadixTree;
use crate::router::{Router, WorkerId};

const VNODES_PER_WORKER: usize = 64;

/// Per-policy radix capacity. Large enough that no eviction fires during a
/// benchmark run but still bounded so a runaway test cannot OOM.
const RADIX_CAPACITY: usize = 1_000_000;

pub trait RoutingPolicy {
    fn name(&self) -> &str;
    /// Returns `(worker, exact_hit, radix_hit)`.
    fn route(&mut self, prompt_tokens: &[u32]) -> (WorkerId, bool, bool);
}

fn hash_vnode(worker_id: &str, vnode: usize) -> u64 {
    let mut h = std::collections::hash_map::DefaultHasher::new();
    worker_id.hash(&mut h);
    vnode.hash(&mut h);
    h.finish()
}

fn hash_tokens(tokens: &[u32]) -> u64 {
    let mut h = std::collections::hash_map::DefaultHasher::new();
    for t in tokens {
        t.hash(&mut h);
    }
    h.finish()
}

fn record_exact_hit(
    cache: &mut HashMap<WorkerId, HashSet<Vec<u32>>>,
    worker: &WorkerId,
    tokens: &[u32],
) -> bool {
    let entry = cache.entry(worker.clone()).or_default();
    if entry.contains(tokens) {
        true
    } else {
        entry.insert(tokens.to_vec());
        false
    }
}

fn record_radix_hit(
    cache: &mut HashMap<WorkerId, Arc<RadixTree>>,
    worker: &WorkerId,
    tokens: &[u32],
) -> bool {
    let tree = cache
        .entry(worker.clone())
        .or_insert_with(|| Arc::new(RadixTree::new(RADIX_CAPACITY)));
    let hit = tree.longest_prefix_match(tokens).is_some();
    tree.insert(tokens, worker.clone());
    hit
}

pub struct RoundRobinPolicy {
    workers: Vec<WorkerId>,
    cursor: usize,
    exact_cache: HashMap<WorkerId, HashSet<Vec<u32>>>,
    radix_cache: HashMap<WorkerId, Arc<RadixTree>>,
}

impl RoundRobinPolicy {
    pub fn new(workers: Vec<WorkerId>) -> Self {
        assert!(!workers.is_empty(), "round-robin needs >=1 worker");
        Self {
            workers,
            cursor: 0,
            exact_cache: HashMap::new(),
            radix_cache: HashMap::new(),
        }
    }
}

impl RoutingPolicy for RoundRobinPolicy {
    fn name(&self) -> &str {
        "round_robin"
    }

    fn route(&mut self, prompt_tokens: &[u32]) -> (WorkerId, bool, bool) {
        let w = self.workers[self.cursor % self.workers.len()].clone();
        self.cursor = self.cursor.wrapping_add(1);
        let exact = record_exact_hit(&mut self.exact_cache, &w, prompt_tokens);
        let radix = record_radix_hit(&mut self.radix_cache, &w, prompt_tokens);
        (w, exact, radix)
    }
}

pub struct LeastLoadedPolicy {
    workers: Vec<WorkerId>,
    pending: HashMap<WorkerId, u64>,
    exact_cache: HashMap<WorkerId, HashSet<Vec<u32>>>,
    radix_cache: HashMap<WorkerId, Arc<RadixTree>>,
}

impl LeastLoadedPolicy {
    pub fn new(workers: Vec<WorkerId>) -> Self {
        assert!(!workers.is_empty(), "least-loaded needs >=1 worker");
        let pending = workers.iter().map(|w| (w.clone(), 0u64)).collect();
        Self {
            workers,
            pending,
            exact_cache: HashMap::new(),
            radix_cache: HashMap::new(),
        }
    }
}

impl RoutingPolicy for LeastLoadedPolicy {
    fn name(&self) -> &str {
        "least_loaded"
    }

    fn route(&mut self, prompt_tokens: &[u32]) -> (WorkerId, bool, bool) {
        let w = self
            .workers
            .iter()
            .min_by(|a, b| {
                let pa = self.pending.get(*a).copied().unwrap_or(0);
                let pb = self.pending.get(*b).copied().unwrap_or(0);
                pa.cmp(&pb).then_with(|| a.cmp(b))
            })
            .cloned()
            .expect("non-empty workers");
        *self.pending.entry(w.clone()).or_insert(0) += 1;
        let exact = record_exact_hit(&mut self.exact_cache, &w, prompt_tokens);
        let radix = record_radix_hit(&mut self.radix_cache, &w, prompt_tokens);
        (w, exact, radix)
    }
}

pub struct ConsistentHashPolicy {
    ring: BTreeMap<u64, WorkerId>,
    exact_cache: HashMap<WorkerId, HashSet<Vec<u32>>>,
    radix_cache: HashMap<WorkerId, Arc<RadixTree>>,
}

impl ConsistentHashPolicy {
    pub fn new(workers: Vec<WorkerId>) -> Self {
        assert!(!workers.is_empty(), "consistent-hash needs >=1 worker");
        let mut ring = BTreeMap::new();
        for w in &workers {
            for v in 0..VNODES_PER_WORKER {
                ring.insert(hash_vnode(w, v), w.clone());
            }
        }
        Self {
            ring,
            exact_cache: HashMap::new(),
            radix_cache: HashMap::new(),
        }
    }
}

impl RoutingPolicy for ConsistentHashPolicy {
    fn name(&self) -> &str {
        "consistent_hash"
    }

    fn route(&mut self, prompt_tokens: &[u32]) -> (WorkerId, bool, bool) {
        let h = hash_tokens(prompt_tokens);
        let w = self
            .ring
            .range(h..)
            .next()
            .or_else(|| self.ring.iter().next())
            .map(|(_, w)| w.clone())
            .expect("non-empty ring");
        let exact = record_exact_hit(&mut self.exact_cache, &w, prompt_tokens);
        let radix = record_radix_hit(&mut self.radix_cache, &w, prompt_tokens);
        (w, exact, radix)
    }
}

/// Wraps the production `Router`. The Router owns its own radix tree and
/// pending-count state; we keep separate per-worker caches so the hit/miss
/// metrics are defined the same way as for the baseline policies.
pub struct PrefixAwarePolicy {
    router: Router,
    exact_cache: HashMap<WorkerId, HashSet<Vec<u32>>>,
    radix_cache: HashMap<WorkerId, Arc<RadixTree>>,
}

impl PrefixAwarePolicy {
    pub fn new(workers: Vec<WorkerId>) -> Self {
        let router = Router::new();
        for w in &workers {
            router
                .register_worker(w.clone(), format!("mem://{w}"))
                .expect("worker id non-empty");
        }
        Self {
            router,
            exact_cache: HashMap::new(),
            radix_cache: HashMap::new(),
        }
    }
}

impl RoutingPolicy for PrefixAwarePolicy {
    fn name(&self) -> &str {
        "prefix_aware"
    }

    fn route(&mut self, prompt_tokens: &[u32]) -> (WorkerId, bool, bool) {
        let decision = self
            .router
            .route(prompt_tokens)
            .expect("registered workers are healthy");
        let exact = record_exact_hit(&mut self.exact_cache, &decision.worker_id, prompt_tokens);
        let radix = record_radix_hit(&mut self.radix_cache, &decision.worker_id, prompt_tokens);
        (decision.worker_id, exact, radix)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn workers(n: usize) -> Vec<WorkerId> {
        (0..n).map(|i| format!("w{i}")).collect()
    }

    #[test]
    fn round_robin_cycles_workers() {
        let mut p = RoundRobinPolicy::new(workers(4));
        let picks: Vec<_> = (0..8).map(|_| p.route(&[1, 2, 3]).0).collect();
        assert_eq!(picks, vec!["w0", "w1", "w2", "w3", "w0", "w1", "w2", "w3"]);
    }

    #[test]
    fn round_robin_exact_hit_on_repeat() {
        let mut p = RoundRobinPolicy::new(workers(1));
        let (_, e1, _) = p.route(&[1, 2, 3]);
        let (_, e2, _) = p.route(&[1, 2, 3]);
        assert!(!e1);
        assert!(e2);
    }

    #[test]
    fn radix_hit_fires_on_shared_prefix_even_without_exact_match() {
        let mut p = RoundRobinPolicy::new(workers(1));
        let (_, _, r1) = p.route(&[1, 2, 3]);
        let (_, e2, r2) = p.route(&[1, 2, 3, 4, 5]);
        assert!(!r1, "first route cannot hit radix (empty tree)");
        assert!(!e2, "exact hit model should miss on a different sequence");
        assert!(r2, "radix hit model should fire on shared prefix");
    }

    #[test]
    fn least_loaded_breaks_ties_by_worker_id() {
        let mut p = LeastLoadedPolicy::new(workers(3));
        let picks: Vec<_> = (0..3).map(|_| p.route(&[1]).0).collect();
        assert_eq!(picks, vec!["w0", "w1", "w2"]);
    }

    #[test]
    fn consistent_hash_stable_for_same_tokens() {
        let mut p = ConsistentHashPolicy::new(workers(8));
        let tokens = vec![9u32, 8, 7, 6];
        let w1 = p.route(&tokens).0;
        let w2 = p.route(&tokens).0;
        assert_eq!(w1, w2);
    }

    #[test]
    fn consistent_hash_second_route_is_exact_hit() {
        let mut p = ConsistentHashPolicy::new(workers(4));
        let tokens = vec![1u32, 2, 3];
        let (_, e1, _) = p.route(&tokens);
        let (_, e2, _) = p.route(&tokens);
        assert!(!e1);
        assert!(e2);
    }

    #[test]
    fn prefix_aware_second_route_is_exact_and_radix_hit() {
        let mut p = PrefixAwarePolicy::new(workers(4));
        let tokens = vec![10u32, 20, 30, 40];
        let (w1, e1, r1) = p.route(&tokens);
        let (w2, e2, r2) = p.route(&tokens);
        assert!(!e1);
        assert!(!r1);
        assert!(e2);
        assert!(r2);
        assert_eq!(w1, w2);
    }

    #[test]
    fn prefix_aware_shares_cache_across_subsequent_prefix() {
        let mut p = PrefixAwarePolicy::new(workers(4));
        let long = vec![1u32, 2, 3, 4, 5, 6];
        let (w_long, _, _) = p.route(&long);
        let (w_sub, _, _) = p.route(&[1, 2, 3, 4, 5, 6, 7]);
        assert_eq!(w_long, w_sub, "longer prefix should land on same worker");
    }
}
