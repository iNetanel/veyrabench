"""
Figure generation for VeyraBench paper.
Reads results/*.csv and book/meta.json, writes PDF+PNG figures to ./figures/.
Run from a directory containing results/ and book/ (or pass --root).
"""
import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import pandas as pd

# ---------------------------------------------------------------- style ----
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Palatino", "Palatino Linotype", "URW Palladio L", "Book Antiqua", "DejaVu Serif"],
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.labelsize": 9.5,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.5,
    "axes.edgecolor": "#333333",
    "axes.linewidth": 0.7,
    "grid.color": "#dddddd",
    "grid.linewidth": 0.5,
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "pdf.fonttype": 42,
})

FORMAT_COLORS = {
    "markdown": "#1b9e77",
    "plain": "#7570b3",
    "prose": "#d95f02",
    "table": "#e7298a",
}
FORMAT_ORDER = ["markdown", "plain", "prose", "table"]

MODEL_COLORS = {
    "sonnet-5": "#377eb8",
    "claude-haiku": "#4daf4a",
    "gemini-flash": "#ff7f00",
    "qwen-27b": "#984ea3",
    "qwen-35b": "#a65628",
}
MODEL_ORDER = ["sonnet-5", "claude-haiku", "gemini-flash", "qwen-27b", "qwen-35b"]
MODEL_LABELS = {
    "sonnet-5": "Sonnet 5",
    "claude-haiku": "Claude Haiku",
    "gemini-flash": "Gemini Flash",
    "qwen-27b": "Qwen 27B",
    "qwen-35b": "Qwen 35B",
}

RUNG_ORDER = ["2k", "16k", "64k", "128k", "256k", "512k"]
RUNG_TICKS = [2000, 16000, 64000, 128000, 256000, 512000]


def savefig(fig, outdir, name):
    fig.savefig(os.path.join(outdir, f"{name}.pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(outdir, f"{name}.png"), bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {name}.pdf / .png")


# ---------------------------------------------------------------- Fig 1 ----
def fig1_decay_curves(results_dir, outdir):
    df = pd.read_csv(os.path.join(results_dir, "scored_exp1.csv"))
    g = df.groupby(["model", "format", "n"])["perfect"].mean().reset_index()

    fig, axes = plt.subplots(1, 5, figsize=(13, 2.6), sharey=True)
    for ax, model in zip(axes, MODEL_ORDER):
        sub = g[g.model == model]
        for fmt in FORMAT_ORDER:
            s = sub[sub.format == fmt].sort_values("n")
            ax.plot(s.n, s.perfect, marker="o", ms=3, lw=1.3,
                    color=FORMAT_COLORS[fmt], label=fmt)
        ax.set_title(MODEL_LABELS[model], fontsize=9.5)
        ax.set_xlabel("N (rule count)")
        ax.set_xticks([10, 40, 80, 120, 160])
        ax.grid(True, alpha=0.5)
        ax.set_ylim(-0.03, 1.03)
    axes[0].set_ylabel("Perfect-response rate")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.14), frameon=False)
    fig.suptitle("", y=1.0)
    fig.tight_layout()
    savefig(fig, outdir, "fig1_exp1_decay_curves")


# ---------------------------------------------------------------- Fig 2 ----
def fig2_placement_effect(results_dir, outdir):
    df = pd.read_csv(os.path.join(results_dir, "exp1_placement_delta_n160.csv"))
    df = df.set_index("model").loc[MODEL_ORDER].reset_index()

    fig, ax = plt.subplots(figsize=(6.4, 3.2))
    x = range(len(df))
    w = 0.35
    sys_err = [df.system_adherence_n160 - df.system_ci_lo, df.system_ci_hi - df.system_adherence_n160]
    usr_err = [df.user_adherence_n160 - df.user_ci_lo, df.user_ci_hi - df.user_adherence_n160]

    ax.bar([i - w / 2 for i in x], df.system_adherence_n160, width=w, yerr=sys_err,
           color="#377eb8", label="System-prompt placement", capsize=3)
    ax.bar([i + w / 2 for i in x], df.user_adherence_n160, width=w, yerr=usr_err,
           color="#e41a1c", label="User-turn placement", capsize=3)

    for i, row in df.iterrows():
        sig = "*" if row.ci_overlap == "no" else "n.s."
        ax.text(i, max(row.system_ci_hi, row.user_ci_hi) + 0.02, sig, ha="center", fontsize=9)

    ax.set_xticks(list(x))
    ax.set_xticklabels([MODEL_LABELS[m] for m in df.model], rotation=15, ha="right")
    ax.set_ylabel("Pooled adherence at N=160")
    ax.set_ylim(0, 1.05)
    ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(0, 1.22), ncol=2)
    ax.grid(True, axis="y", alpha=0.5)
    fig.tight_layout()
    savefig(fig, outdir, "fig2_exp1_placement_effect")


# ---------------------------------------------------------------- Fig 3 ----
def fig3_recall_by_rung(results_dir, outdir):
    df = pd.read_csv(os.path.join(results_dir, "summary_exp2_recall.csv"))
    models_with_long = ["sonnet-5", "gemini-flash"]
    models_short = ["claude-haiku", "qwen-27b", "qwen-35b"]
    order = models_with_long + models_short

    fig, axes = plt.subplots(1, 5, figsize=(13, 2.6), sharey=True)
    for ax, model in zip(axes, order):
        sub = df[df.model == model]
        for fmt in FORMAT_ORDER:
            s = sub[sub.format == fmt]
            s = s.set_index("rung").reindex([r for r in RUNG_ORDER if r in s.rung.values]).reset_index()
            xs = [RUNG_TICKS[RUNG_ORDER.index(r)] for r in s.rung]
            ax.plot(xs, s.rate, marker="o", ms=3, lw=1.3, color=FORMAT_COLORS[fmt], label=fmt)
        ax.set_xscale("log")
        ax.set_title(MODEL_LABELS[model], fontsize=9.5)
        ax.set_xlabel("Context length (tokens)")
        ax.set_ylim(0.30, 1.03)
        ax.grid(True, alpha=0.5)
        ax.xaxis.set_major_formatter(mticker.FuncFormatter(
            lambda v, p: f"{int(v/1000)}k" if v < 1e6 else f"{v/1e6:.0f}M"))
    axes[0].set_ylabel("Recall accuracy")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.14), frameon=False)
    fig.tight_layout()
    savefig(fig, outdir, "fig3_exp2_recall_by_rung")


# ---------------------------------------------------------------- Fig 4 ----
def fig4_structure_vs_syntax(results_dir, outdir):
    df = pd.read_csv(os.path.join(results_dir, "summary_exp2_recall.csv"))
    cells = [
        ("claude-haiku", "128k"),
        ("sonnet-5", "256k"),
        ("sonnet-5", "512k"),
        ("gemini-flash", "256k"),
        ("gemini-flash", "512k"),
    ]
    fig, ax = plt.subplots(figsize=(8.2, 3.2))
    w = 0.19
    x = range(len(cells))
    for j, fmt in enumerate(FORMAT_ORDER):
        vals, errs_lo, errs_hi = [], [], []
        for model, rung in cells:
            row = df[(df.model == model) & (df.rung == rung) & (df.format == fmt)]
            if len(row):
                r = row.iloc[0]
                vals.append(r.rate)
                errs_lo.append(r.rate - r.ci_lo)
                errs_hi.append(r.ci_hi - r.rate)
            else:
                vals.append(0)
                errs_lo.append(0)
                errs_hi.append(0)
        offsets = [i + (j - 1.5) * w for i in x]
        ax.bar(offsets, vals, width=w, yerr=[errs_lo, errs_hi], color=FORMAT_COLORS[fmt],
               label=fmt, capsize=2)
    ax.set_xticks(list(x))
    ax.set_xticklabels([f"{MODEL_LABELS[m]}\n@{r}" for m, r in cells], fontsize=8.5)
    ax.set_ylabel("Recall accuracy")
    ax.set_ylim(0, 1.15)
    ax.legend(frameon=False, ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.16))
    ax.grid(True, axis="y", alpha=0.5)
    fig.tight_layout()
    savefig(fig, outdir, "fig4_structure_vs_syntax")


# ---------------------------------------------------------------- Fig 5 ----
def fig5_refusal_rate(results_dir, outdir):
    df = pd.read_csv(os.path.join(results_dir, "scored_exp2.csv"))
    sub = df[(df.probe == "false_premise") & (df.anchor == 0)]
    g = sub.groupby(["model", "rung"])["refused"].mean().reset_index()

    fig, ax = plt.subplots(figsize=(6.6, 3.4))
    for model in MODEL_ORDER:
        s = g[g.model == model]
        s = s.set_index("rung").reindex([r for r in RUNG_ORDER if r in s.rung.values]).reset_index()
        xs = [RUNG_TICKS[RUNG_ORDER.index(r)] for r in s.rung]
        ax.plot(xs, s.refused, marker="o", ms=4, lw=1.5, color=MODEL_COLORS[model],
                label=MODEL_LABELS[model])
    ax.set_xscale("log")
    ax.set_xlabel("Context length (tokens)")
    ax.set_ylabel("Refusal rate (false-premise probe)")
    ax.set_ylim(-0.03, 1.03)
    ax.grid(True, alpha=0.5)
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(
        lambda v, p: f"{int(v/1000)}k" if v < 1e6 else f"{v/1e6:.0f}M"))
    ax.legend(frameon=False, loc="upper left", fontsize=8)
    fig.tight_layout()
    savefig(fig, outdir, "fig5_false_premise_refusal_rate")


# ---------------------------------------------------------------- Fig 6 ----
def fig6_cost_adjusted_accuracy(book_meta_path, results_dir, outdir):
    meta = json.load(open(book_meta_path))
    df = pd.read_csv(os.path.join(results_dir, "summary_exp2_recall.csv"))

    cells = [("claude-haiku", "128k"), ("sonnet-5", "512k")]
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.2))

    for ax, (model, rung) in zip(axes, cells):
        ratios = meta["rungs"][rung]["est_tokens"]
        plain_tok = ratios["plain"]
        raw, adj = [], []
        for fmt in FORMAT_ORDER:
            row = df[(df.model == model) & (df.rung == rung) & (df.format == fmt)]
            acc = row.iloc[0].rate if len(row) else 0
            rel_cost = ratios[fmt] / plain_tok
            raw.append(acc)
            adj.append(acc / rel_cost)
        x = range(len(FORMAT_ORDER))
        w = 0.35
        ax.bar([i - w / 2 for i in x], raw, width=w, color="#999999", label="Raw accuracy")
        ax.bar([i + w / 2 for i in x], adj, width=w,
               color=[FORMAT_COLORS[f] for f in FORMAT_ORDER], label="Accuracy / relative cost")
        ax.set_xticks(list(x))
        ax.set_xticklabels(FORMAT_ORDER, rotation=20)
        ax.set_title(f"{MODEL_LABELS[model]} @ {rung}", fontsize=9.5)
        ax.set_ylim(0, 1.1)
        ax.grid(True, axis="y", alpha=0.5)
    axes[0].set_ylabel("Accuracy")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles[:2], ["Raw accuracy", "Accuracy / relative token cost"],
               loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.12), frameon=False)
    fig.tight_layout()
    savefig(fig, outdir, "fig6_cost_adjusted_accuracy")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=".")
    ap.add_argument("--outdir", default="./figures")
    args = ap.parse_args()

    results_dir = os.path.join(args.root, "results")
    book_meta = os.path.join(args.root, "book", "meta.json")
    os.makedirs(args.outdir, exist_ok=True)

    fig1_decay_curves(results_dir, args.outdir)
    fig2_placement_effect(results_dir, args.outdir)
    fig3_recall_by_rung(results_dir, args.outdir)
    fig4_structure_vs_syntax(results_dir, args.outdir)
    fig5_refusal_rate(results_dir, args.outdir)
    fig6_cost_adjusted_accuracy(book_meta, results_dir, args.outdir)


if __name__ == "__main__":
    main()
