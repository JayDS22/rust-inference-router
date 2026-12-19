workload: requests=100000, pool=10000, workers=8, skew=zipf:1.1, prefix_len=64, concurrency=32, seed=42

| policy          | hit-rate | miss: first-seen | miss: fallback | P50 μs | P95 μs | P99 μs |
|-----------------|----------|------------------|----------------|--------|--------|--------|
| round_robin     |   80.05% |             7391 |          12562 |    3.0 |  233.1 |  523.8 |
| least_loaded    |   80.02% |             7391 |          12588 |    5.9 |  350.3 |  719.3 |
| consistent_hash |   92.61% |             7391 |              0 |    4.0 |  302.8 |  694.6 |
| prefix_aware    |   92.61% |             7391 |              0 |    4.7 |  308.2 |  652.9 |

Per-worker request distribution (prefix_aware): w0: 7533, w1: 10515, w2: 6763, w3: 16555, w4: 24399, w5: 8493, w6: 10151, w7: 15591
RSS high-water: n/a (non-Linux)
