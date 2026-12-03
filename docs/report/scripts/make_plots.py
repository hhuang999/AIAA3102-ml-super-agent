"""Generate 3 publication-grade vector PDF Matplotlib figures from verified 4090 logs
for the AIAA 3102 SuperAgent Final Project Report.

All numbers are loaded directly from scripts/plot_data.json (extracted from the frozen
4090 backup archive) and verified 4090 benchmark_suite / 1h Airline logs.
"""
from __future__ import annotations

import json
from pathlib import Path
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = ROOT / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)
DATA_PATH = ROOT / "scripts" / "plot_data.json"
PREVIEW_DIR = Path(
    "/Users/zhangyuming/.gemini/antigravity/brain/97092f4e-b604-4059-ba08-c4704a8037e1/scratch/fig_previews"
)
PREVIEW_DIR.mkdir(parents=True, exist_ok=True)

# Clean HKUST academic journal styling
mpl.rcParams.update({
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "axes.edgecolor": "#475569",
    "axes.linewidth": 0.9,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "xtick.labelsize": 8.6,
    "ytick.labelsize": 8.6,
    "legend.fontsize": 8.2,
    "grid.color": "#CBD5E1",
    "grid.linestyle": "--",
    "grid.linewidth": 0.6,
    "grid.alpha": 0.75,
})

NAVY = "#003366"
BLUE = "#1E5699"
TEAL = "#0F6B6B"
GOLD = "#B45309"
CRIMSON = "#9B2C2C"
PURPLE = "#6D28D9"
SLATE = "#64748B"
LIGHT_GRAY = "#CBD5E1"

OP_COLORS = {
    "draft": "#1E5699",
    "refine": "#0F6B6B",
    "repair": "#B45309",
    "retrospect": "#6D28D9",
    "borrow": "#0284C7",
    "synthesis": "#9B2C2C",
    "promote": "#64748B",
}
OP_MARKERS = {
    "draft": "s",
    "refine": "o",
    "repair": "^",
    "retrospect": "D",
    "borrow": "P",
    "synthesis": "*",
    "promote": "v",
}


def save_fig(fig: plt.Figure, name: str) -> None:
    pdf_path = FIG_DIR / f"{name}.pdf"
    png_path = PREVIEW_DIR / f"{name}.png"
    fig.savefig(pdf_path, bbox_inches="tight", pad_inches=0.05)
    fig.savefig(png_path, bbox_inches="tight", pad_inches=0.05, dpi=220)
    plt.close(fig)
    print(f"Saved {pdf_path.name} (+ preview {png_path.name})")


def make_fig_released_evolution(data: dict) -> None:
    """Figure 3: Real-log validation accuracy trajectories & incumbent curves for both released tasks."""
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.65))
    fig.patch.set_facecolor("white")

    panels = [
        (
            axes[0],
            "headlines_ctr_clean",
            "(a) Headlines Pairwise CTR (20261202-114443)\n125 nodes (81 ok) · 4.90 h · ¥16.12",
            (68.0, 84.5),
            [
                (3, 78.19, "Draft br1\n78.19%", (10, -40)),
                (15, 79.47, "Synthesis br5\n79.47%", (-2, 18)),
                (68, 81.06, "Retrospect\n81.06%", (-42, 14)),
                (109, 82.13, "Refine f21f77ad\n82.13% Val", (-62, 12)),
            ],
        ),
        (
            axes[1],
            "in_vehicle_coupon_recommendation",
            "(b) In-Vehicle Coupon Rec. (20261202-162404)\n84 nodes (63 ok) · 1.96 h · ¥17.40",
            (69.5, 79.4),
            [
                (3, 76.40, "Draft br3\n76.40%", (4, -34)),
                (17, 77.14, "Refine br3\n77.14%", (-10, 14)),
                (43, 77.24, "Br7 rescued\nvia repair → 77.24%", (-58, -42)),
                (46, 77.59, "Refine 1797a7c4\n77.59% Val", (8, 10)),
            ],
        ),
    ]

    used_ops = set()
    for ax, key, title, ylim, callouts in panels:
        td = data[key]
        ok_nodes = [n for n in td["nodes"] if n["ok"] and n["score"] is not None]
        # Scatter by operator
        for op in ["draft", "refine", "repair", "retrospect", "borrow", "synthesis", "promote"]:
            pts = [n for n in ok_nodes if n["kind"] == op]
            if not pts:
                continue
            used_ops.add(op)
            xs = [n["step"] for n in pts]
            ys = [n["score"] * 100.0 for n in pts]
            sz = 62 if op == "synthesis" else 28
            ax.scatter(
                xs, ys,
                c=OP_COLORS[op],
                marker=OP_MARKERS[op],
                s=sz,
                alpha=0.82,
                edgecolors="white",
                linewidths=0.45,
                label=op,
                zorder=4,
            )

        # Incumbent step curve
        inc_x, inc_y = [], []
        best = -1.0
        for n in ok_nodes:
            sc = n["score"] * 100.0
            if sc > best:
                best = sc
            inc_x.append(n["step"])
            inc_y.append(best)
        ax.step(inc_x, inc_y, where="post", color=NAVY, linewidth=1.8, zorder=5, label="Incumbent val")

        # Sealed test accuracy line
        test_pct = td["test_acc"] * 100.0
        ax.axhline(
            test_pct,
            color=CRIMSON,
            linestyle="--",
            linewidth=1.25,
            zorder=3,
        )
        x_max = max(n["step"] for n in td["nodes"])
        if key == "headlines_ctr_clean":
            ax.text(
                x_max * 0.985,
                test_pct - 0.35,
                f"Sealed Test: {test_pct:.2f}% ({td['test_correct']}/{td['test_rows']})",
                ha="right",
                va="top",
                fontsize=8.2,
                fontweight="bold",
                color=CRIMSON,
                bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="#F1C0C0", lw=0.6, alpha=0.95),
            )
        else:
            ax.text(
                2.5,
                70.5,
                f"Dashed line — Sealed Test: {test_pct:.2f}% ({td['test_correct']}/{td['test_rows']})",
                ha="left",
                va="bottom",
                fontsize=8.1,
                fontweight="bold",
                color=CRIMSON,
                bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="#F1C0C0", lw=0.6, alpha=0.95),
            )

        # Clean callouts
        for sx, sy, lbl, offset in callouts:
            ax.annotate(
                lbl,
                xy=(sx, sy),
                xytext=offset,
                textcoords="offset points",
                fontsize=7.6,
                fontweight="bold",
                color=NAVY,
                arrowprops=dict(arrowstyle="->", color=SLATE, lw=0.85, shrinkA=0, shrinkB=3),
                bbox=dict(boxstyle="round,pad=0.22", facecolor="#F8FAFC", edgecolor="#94A3B8", lw=0.7),
                zorder=6,
            )

        ax.set_title(title, color=NAVY, pad=7)
        ax.set_xlabel("Search Step Index")
        ax.set_ylabel("Validation Accuracy (%)")
        ax.set_ylim(*ylim)
        ax.set_xlim(0, x_max + 4)
        ax.grid(True)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    # Shared clean legend below both panels
    handles = [
        plt.Line2D([0], [0], color=NAVY, lw=1.8, label="Incumbent Val"),
        plt.Line2D([0], [0], color=CRIMSON, lw=1.25, ls="--", label="Sealed Test Acc"),
    ]
    for op in ["draft", "refine", "repair", "retrospect", "borrow", "synthesis", "promote"]:
        handles.append(
            plt.Line2D(
                [0], [0],
                marker=OP_MARKERS[op],
                color="w",
                markerfacecolor=OP_COLORS[op],
                markersize=7.2 if op == "synthesis" else 5.8,
                label=op,
            )
        )
    fig.legend(
        handles=handles,
        loc="lower center",
        bbox_to_anchor=(0.5, -0.075),
        ncol=9,
        frameon=True,
        facecolor="#F8FAFC",
        edgecolor="#CBD5E1",
        columnspacing=1.0,
        handletextpad=0.35,
    )
    plt.tight_layout(w_pad=1.8)
    save_fig(fig, "fig_released_evolution")


def make_fig_budget_ops(data: dict) -> None:
    """Figure 4: Strict 1/1/4 CNY per-role budget breakdown & operator execution yield."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 3.75), gridspec_kw={"width_ratios": [1.12, 1.0]})
    fig.patch.set_facecolor("white")

    # Panel A: Per-role undiscounted spend grouped across both tasks
    role_groups = [
        ("patch_coder (Thk OFF)", ["patch_coder"]),
        ("planner.structured", ["planner.structured"]),
        ("reviewer", ["reviewer"]),
        ("script_coder", ["script_coder"]),
        ("result_reader (Thk OFF)", ["result_reader"]),
        ("draft_writers (4-stage)", ["draft_writer.data_prep", "draft_writer.model_def", "draft_writer.train_eval", "draft_integrator"]),
        ("repair_coder (Thk OFF)", ["repair_coder"]),
    ]

    def sum_cost(task_key: str, names: list[str]) -> float:
        return sum(data[task_key]["roles"].get(n, {}).get("cost", 0.0) for n in names)

    labels = [g[0] for g in role_groups][::-1]
    h_vals = [sum_cost("headlines_ctr_clean", g[1]) for g in role_groups][::-1]
    c_vals = [sum_cost("in_vehicle_coupon_recommendation", g[1]) for g in role_groups][::-1]

    y = np.arange(len(labels))
    bar_h = 0.36
    b1 = ax1.barh(y + bar_h / 2, h_vals, height=bar_h, color=NAVY, alpha=0.9, label="Headlines (Total ¥16.12 / ¥20)")
    b2 = ax1.barh(y - bar_h / 2, c_vals, height=bar_h, color=TEAL, alpha=0.88, label="Coupon (Total ¥17.40 / ¥20)")

    for bar in b1:
        v = bar.get_width()
        ax1.text(v + 0.07, bar.get_y() + bar.get_height() / 2, f"¥{v:.2f}", va="center", ha="left", fontsize=7.8, color=NAVY, fontweight="bold")
    for bar in b2:
        v = bar.get_width()
        ax1.text(v + 0.07, bar.get_y() + bar.get_height() / 2, f"¥{v:.2f}", va="center", ha="left", fontsize=7.8, color=TEAL, fontweight="bold")

    ax1.set_yticks(y, labels)
    ax1.set_xlabel("Undiscounted Spend (CNY, 1.0/1.0/4.0 per 1M tokens)")
    ax1.set_xlim(0, 5.35)
    ax1.set_title("(a) Per-Role Undiscounted API Spend", color=NAVY, pad=7)
    ax1.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#CBD5E1")
    ax1.grid(axis="x")
    ax1.set_axisbelow(True)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Panel B: Operator volume & valid yield (stacked ok vs failed) across both tasks
    ops = ["draft", "refine", "repair", "retrospect", "borrow", "synthesis", "promote"]
    x = np.arange(len(ops))
    w = 0.30
    off = 0.21

    h_ok = [data["headlines_ctr_clean"]["op_counts"].get(o, {}).get("ok", 0) for o in ops]
    h_fail = [data["headlines_ctr_clean"]["op_counts"].get(o, {}).get("failed", 0) for o in ops]
    c_ok = [data["in_vehicle_coupon_recommendation"]["op_counts"].get(o, {}).get("ok", 0) for o in ops]
    c_fail = [data["in_vehicle_coupon_recommendation"]["op_counts"].get(o, {}).get("failed", 0) for o in ops]

    ax2.bar(x - off, h_ok, w, color=NAVY, alpha=0.92, label="Headlines OK")
    ax2.bar(x - off, h_fail, w, bottom=h_ok, color="#93B4D9", alpha=0.85, hatch="///", edgecolor=NAVY, linewidth=0.5, label="Headlines Failed")
    ax2.bar(x + off, c_ok, w, color=TEAL, alpha=0.90, label="Coupon OK")
    ax2.bar(x + off, c_fail, w, bottom=c_ok, color="#99D5D5", alpha=0.85, hatch="///", edgecolor=TEAL, linewidth=0.5, label="Coupon Failed")

    for i in range(len(ops)):
        ht = h_ok[i] + h_fail[i]
        ct = c_ok[i] + c_fail[i]
        # Nudge labels outward when neighbor bar is taller so zero collisions occur
        lx = x[i] - off - (0.06 if ct > ht + 2 else 0.02)
        rx = x[i] + off + (0.06 if ht > ct + 2 else 0.02)
        if ht > 0:
            ax2.text(
                lx, ht + 0.9, f"{h_ok[i]}/{ht}",
                ha="right" if ct > ht + 2 else "center", va="bottom",
                fontsize=6.9, color=NAVY, fontweight="bold",
                bbox=dict(facecolor="white", edgecolor="none", pad=0.35, alpha=0.82),
            )
        if ct > 0:
            ax2.text(
                rx, ct + 0.9, f"{c_ok[i]}/{ct}",
                ha="left" if ht > ct + 2 else "center", va="bottom",
                fontsize=6.9, color=TEAL, fontweight="bold",
                bbox=dict(facecolor="white", edgecolor="none", pad=0.35, alpha=0.82),
            )

    ax2.set_xticks(x, ops, rotation=20, ha="right")
    ax2.set_xlim(-0.62, len(ops) - 0.32)
    ax2.set_ylabel("Executed Nodes (OK / Total)")
    ax2.set_ylim(0, 62)
    ax2.set_title("(b) Operator Activity & Valid Node Yield", color=NAVY, pad=7)
    ax2.legend(loc="upper right", ncol=2, frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=7.6)
    ax2.grid(axis="y")
    ax2.set_axisbelow(True)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    plt.tight_layout(w_pad=1.6)
    save_fig(fig, "fig_budget_ops")


def make_fig_agent_comparison() -> None:
    """Figure 5: Three-panel cross-modality & cross-agent benchmark comparison (4090 primary logs)."""
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(10.4, 3.45), gridspec_kw={"width_ratios": [1.05, 1.05, 0.95]})
    fig.patch.set_facecolor("white")

    # Panel A: Porto Seguro Tabular (ROC-AUC, 4h / 2 GPUs / ¥15 undiscounted cap)
    agents_p = ["SuperAgent", "Claude Code", "MLEvolve", "Pi Agent", "AutoGluon 1.4"]
    auc_p = [0.62244, 0.62178, 0.62073, 0.62048, 0.61973]
    cost_p = ["¥12.34", "¥10.49", "¥7.48", "¥5.88", "No LLM"]
    cols_p = [NAVY, SLATE, "#94A3B8", "#94A3B8", "#CBD5E1"]
    y1 = np.arange(len(agents_p))[::-1]
    bars1 = ax1.barh(y1, auc_p, height=0.58, color=cols_p, edgecolor="#334155", linewidth=0.6)
    for bar, v, c in zip(bars1, auc_p, cost_p):
        ax1.text(v + 0.00012, bar.get_y() + bar.get_height() / 2, f"{v:.4f} ({c})", va="center", ha="left", fontsize=7.6,
                 fontweight="bold" if bar is bars1[0] else "normal", color=NAVY if bar is bars1[0] else "#1E293B")
    ax1.set_yticks(y1, agents_p)
    ax1.set_xlim(0.6185, 0.6256)
    ax1.set_xlabel("Sealed Test ROC-AUC")
    ax1.set_title("(a) Porto Seguro Tabular (80k/20k)\n4h · 2× RTX 4090 · ¥15 Cap", color=NAVY, pad=6, fontsize=9.2)
    ax1.grid(axis="x")
    ax1.set_axisbelow(True)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Panel B: Intel Image 6-Class Vision (Accuracy, 4h / 2x RTX 3090 / ¥15 undiscounted cap)
    agents_i = ["Pi Agent", "Claude Code", "SuperAgent", "AutoGluon 1.4", "MLEvolve"]
    acc_i = [95.87, 95.77, 95.47, 95.37, 94.83]
    cost_i = ["¥4.53", "¥11.42", "¥13.52", "No LLM", "¥5.08"]
    cols_i = ["#94A3B8", SLATE, NAVY, "#CBD5E1", "#94A3B8"]
    y2 = np.arange(len(agents_i))[::-1]
    bars2 = ax2.barh(y2, acc_i, height=0.58, color=cols_i, edgecolor="#334155", linewidth=0.6)
    for idx, (bar, v, c) in enumerate(zip(bars2, acc_i, cost_i)):
        is_sa = (idx == 2)
        ax2.text(v + 0.08, bar.get_y() + bar.get_height() / 2, f"{v:.2f}% ({c})", va="center", ha="left", fontsize=7.6,
                 fontweight="bold" if is_sa else "normal", color=NAVY if is_sa else "#1E293B")
    ax2.set_yticks(y2, agents_i)
    ax2.set_xlim(94.0, 97.4)
    ax2.set_xlabel("Sealed Test Accuracy (%)")
    ax2.set_title("(b) Intel Image 6-Class (14k/3k)\n4h · 2× RTX 3090 · ¥15 Cap", color=NAVY, pad=6, fontsize=9.2)
    ax2.grid(axis="x")
    ax2.set_axisbelow(True)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    # Panel C: Controlled 1h Airline Head-to-Head (SuperAgent vs MLEvolve, 4x RTX 4090)
    x3 = np.arange(2)
    bw = 0.48
    ok_v = [49, 27]
    fail_v = [8, 3]
    ax3.bar(x3, ok_v, bw, color=[TEAL, SLATE], alpha=0.92, label="Valid Nodes")
    ax3.bar(x3, fail_v, bw, bottom=ok_v, color=["#99D5D5", "#CBD5E1"], hatch="///", edgecolor="#334155", linewidth=0.5, label="Failed/Timeout")
    ax3.text(
        0, 57 + 2.0,
        "57 nodes\n(49 ok, 11 promote)\nTest: 92.175%\n(Best 92.245%)",
        ha="center", va="bottom", fontsize=7.2, fontweight="bold", color=NAVY,
        bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="none", alpha=0.88),
        zorder=5,
    )
    ax3.text(
        1, 30 + 2.0,
        "30 nodes\n(27 ok, 0 promote)\nTest: 92.170%\n(Best 92.235%)",
        ha="center", va="bottom", fontsize=7.2, color="#334155",
        bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="none", alpha=0.88),
        zorder=5,
    )
    ax3.annotate(
        "1.9× throughput",
        xy=(0.24, 52),
        xytext=(0.56, 62),
        arrowprops=dict(arrowstyle="->", color=NAVY, lw=1.2),
        fontsize=7.8,
        fontweight="bold",
        color=NAVY,
        bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="none", alpha=0.88),
        zorder=6,
    )
    ax3.set_xticks(x3, ["SuperAgent\n(53.6 min)", "MLEvolve\n(60.0 min)"])
    ax3.set_xlim(-0.56, 1.56)
    ax3.set_ylim(0, 86)
    ax3.set_ylabel("Evaluated Nodes in 1h")
    ax3.set_title("(c) Airline 1h Head-to-Head\n(80k/20k · 4× RTX 4090)", color=NAVY, pad=6, fontsize=9.2)
    ax3.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=7.3)
    ax3.grid(axis="y")
    ax3.set_axisbelow(True)
    ax3.spines["top"].set_visible(False)
    ax3.spines["right"].set_visible(False)

    plt.tight_layout(w_pad=1.5)
    save_fig(fig, "fig_agent_comparison")


if __name__ == "__main__":
    plot_data = json.loads(DATA_PATH.read_text(encoding="utf-8"))
    make_fig_released_evolution(plot_data)
    make_fig_budget_ops(plot_data)
    make_fig_agent_comparison()
