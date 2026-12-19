workload: requests=100000, pool=10000, workers=8, skew=zipf:1.1, prefix_len=64, concurrency=32, seed=42

| policy          | exact hit | radix hit | miss: first-seen | miss: fallback | P50 μs | P95 μs | P99 μs |
|-----------------|-----------|-----------|------------------|----------------|--------|--------|--------|
| round_robin     |    80.05% |    80.05% |             7391 |          12557 |    6.2 |  375.4 |  733.7 |
| least_loaded    |    80.08% |    80.08% |             7391 |          12526 |    6.7 |  452.7 |  869.5 |
| consistent_hash |    92.61% |    92.61% |             7391 |              0 |    6.5 |  408.4 |  779.4 |
| prefix_aware    |    92.61% |    92.61% |             7391 |              0 |    5.6 |  452.2 |  976.4 |

Per-worker request distribution (prefix_aware): w0: 7533, w1: 10515, w2: 6763, w3: 16555, w4: 24399, w5: 8493, w6: 10151, w7: 15591
RSS high-water: n/a (non-Linux)
