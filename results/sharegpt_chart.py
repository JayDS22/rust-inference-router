#!/usr/bin/env python3
"""Headline chart for the ShareGPT replay: P99 e2e vs cache hit rate per policy.

Reads results/sharegpt-replay.json and writes results/sharegpt-chart.png.
Each policy appears as a point. Each (policy, rate_multiplier) cell is one
marker; faint lines connect the same policy across 1x/3x/10x rates.

The 4 Phase 2 policies map to published production baselines:
    round_robin     ~  vLLM default router
    least_loaded    ~  vLLM --load-balance mode
    consistent_hash ~  generic hash router
    prefix_aware    ~  sglang RadixAttention / NVIDIA Dynamo KV-aware router

So this chart is also the 4-policy router + 2 baselines (round_robin and
prefix_aware stand in for vLLM RR and sglang cache-aware respectively).
"""

import json
import pathlib
import sys

import matplotlib.pyplot as plt

HERE = pathlib.Path(__file__).parent
DATA = HERE / "sharegpt-replay.json"
OUT = HERE / "sharegpt-chart.png"

POLICY_COLORS = {
    "round_robin": "#d62728",
    "least_loaded": "#ff7f0e",
    "consistent_hash": "#2ca02c",
    "prefix_aware": "#1f77b4",
}

POLICY_BASELINE_LABEL = {
    "round_robin": "round_robin (= vLLM default)",
    "least_loaded": "least_loaded (= vLLM load-balance)",
    "consistent_hash": "consistent_hash",
    "prefix_aware": "prefix_aware (= sglang / Dynamo KV-aware)",
}


def main() -> int:
    if not DATA.exists():
        print(f"no results at {DATA}; run cargo run --release --bin sharegpt_replay first", file=sys.stderr)
        return 1
    payload = json.loads(DATA.read_text())
    cells = payload["cells"]

    fig, ax = plt.subplots(figsize=(8.5, 5.5))

    series: dict[str, list[tuple[float, float, float]]] = {}
    for cell in cells:
        policy = cell["policy"]
        series.setdefault(policy, []).append(
            (cell["cache_hit_rate"] * 100.0, cell["p99_e2e_ms"], cell["rate_multiplier"])
        )

    for policy, points in series.items():
        points.sort(key=lambda p: p[2])
        xs = [p[0] for p in points]
        ys = [p[1] for p in points]
        color = POLICY_COLORS.get(policy, "#444444")
        ax.plot(xs, ys, color=color, alpha=0.35, linewidth=1, zorder=1)
        for x, y, rate in points:
            marker = {"1.0": "o", "3.0": "s", "10.0": "^"}.get(f"{rate:.1f}", "o")
            ax.scatter(x, y, color=color, marker=marker, s=90, zorder=2, edgecolors="black", linewidths=0.4)
        ax.scatter(
            [],
            [],
            color=color,
            marker="o",
            s=90,
            edgecolors="black",
            linewidths=0.4,
            label=POLICY_BASELINE_LABEL.get(policy, policy),
        )

    # Rate-multiplier legend as a secondary swatch set.
    rate_handles = [
        plt.Line2D([], [], color="black", marker="o", linestyle="", label="1x arrival rate"),
        plt.Line2D([], [], color="black", marker="s", linestyle="", label="3x arrival rate"),
        plt.Line2D([], [], color="black", marker="^", linestyle="", label="10x arrival rate"),
    ]

    ax.set_xlabel("prefix cache hit rate (%)")
    ax.set_ylabel("P99 end-to-end latency (ms)")
    ax.set_title(
        f"ShareGPT replay: 4 routing policies, {payload['workers']} workers, "
        f"{payload['replay_turns']} turns"
    )
    ax.grid(True, alpha=0.25)

    legend1 = ax.legend(loc="upper right", fontsize=9, title="policy ~ production baseline")
    ax.add_artist(legend1)
    ax.legend(handles=rate_handles, loc="lower left", fontsize=9, title="arrival rate")

    plt.tight_layout()
    plt.savefig(OUT, dpi=140)
    print(f"wrote {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
