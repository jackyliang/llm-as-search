"""Plot LLM search quality vs context fill."""

from __future__ import annotations

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np


def plot_scaling(
    docs: list[int],
    ndcg: list[float],
    latency: list[float],
    cost: list[float],
    model_name: str = "Gemini 3.1 Flash Lite (exacto)",
    tokens_per_doc: int = 135,
    context_window: int = 1_000_000,
    output_path: str = "evals/results/scaling.png",
) -> None:
    fill_pct = [d * tokens_per_doc / context_window * 100 for d in docs]
    tokens_k = [d * tokens_per_doc / 1000 for d in docs]

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(16, 5))
    fig.suptitle(f"LLM-as-Search Scaling: {model_name}", fontsize=14, fontweight="bold", y=1.02)

    # --- NDCG vs Docs ---
    ax1.plot(docs, ndcg, "o-", color="#2563eb", linewidth=2, markersize=8, zorder=3)
    ax1.axhline(y=0.903, color="#dc2626", linestyle="--", alpha=0.7, label="JIT Cascade baseline (0.903)")
    ax1.axhline(y=0.80, color="#f59e0b", linestyle=":", alpha=0.7, label="Usability threshold (0.80)")
    ax1.fill_between(docs, 0.80, ndcg, alpha=0.1, color="#2563eb",
                      where=[n >= 0.80 for n in ndcg])
    ax1.set_xlabel("Documents in Context", fontsize=11)
    ax1.set_ylabel("NDCG@10", fontsize=11)
    ax1.set_title("Quality vs Corpus Size", fontsize=12)
    ax1.set_ylim(0, 1.05)
    ax1.legend(fontsize=8, loc="lower left")
    ax1.grid(True, alpha=0.3)

    # Add context fill % as top x-axis
    ax1_top = ax1.twiny()
    ax1_top.set_xlim(ax1.get_xlim())
    tick_positions = ax1.get_xticks()
    ax1_top.set_xticks(tick_positions)
    ax1_top.set_xticklabels([f"{d * tokens_per_doc / context_window:.0%}" for d in tick_positions])
    ax1_top.set_xlabel("Context Fill %", fontsize=10)

    # --- Latency vs Docs ---
    ax2.plot(docs, [l / 1000 for l in latency], "s-", color="#16a34a", linewidth=2, markersize=8)
    ax2.set_xlabel("Documents in Context", fontsize=11)
    ax2.set_ylabel("Latency (seconds)", fontsize=11)
    ax2.set_title("Latency vs Corpus Size", fontsize=12)
    ax2.grid(True, alpha=0.3)

    # --- Cost vs Docs ---
    ax3.plot(docs, cost, "^-", color="#9333ea", linewidth=2, markersize=8)
    ax3.set_xlabel("Documents in Context", fontsize=11)
    ax3.set_ylabel("Cost per Query ($)", fontsize=11)
    ax3.set_title("Cost vs Corpus Size", fontsize=12)
    ax3.yaxis.set_major_formatter(mticker.FormatStrFormatter("$%.3f"))
    ax3.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    print(f"Saved to {output_path}")
    plt.close()


if __name__ == "__main__":
    # Data from scaling test: Gemini 3.1 Flash Lite (exacto), CQADupstack/android
    docs =    [400,   500,   600,   750,   900,   1000,  1250,  1500,  2000,  3000,  5000]
    ndcg =    [0.908, 0.888, 0.861, 0.896, 0.818, 0.809, 0.832, 0.750, 0.637, 0.591, 0.434]
    latency = [1471,  1815,  2322,  1971,  1478,  1694,  2332,  2092,  3448,  5945,  9253]
    cost =    [0.0143,0.0186,0.0226,0.0285,0.0339,0.0378,0.0471,0.0562,0.0768,0.1168,0.1949]

    plot_scaling(docs, ndcg, latency, cost)
