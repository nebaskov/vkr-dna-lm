r"""Paper figures for the ablation campaign — training curves + probing plots.

Reads per-run `logs/train.log` (eval val_loss curve) and the benchmark
`eval_results.json` files, renders four publication figures to
`docs/figures/` as both PDF (vector, for LaTeX) and PNG (preview):

  fig1_tokenizer_bpn      — BPN vs iter: recursive / BPE / char (matched budget)
  fig2_ablation_curves    — val_loss vs iter: ddp_mode + merge_kind ablations
  fig3_downstream_auroc   — downstream AUROC across NT / GB / BEND / DART
  fig4_span_length        — T3.1 mean span length by ENCODE cCRE label

In-figure text is **Russian** (vkr-masters thesis); technical tokens (BPN,
AUROC, ste/soft/hard_bce, BPE, PLS/dELS/cCRE, benchmark names) stay Latin.
Cyrillic renders via DejaVu Serif (matplotlib default serif). All figures
are A4-text-width (~6.3 in) with legends *outside* the data region. Run:
    uv run python tools/make_paper_figs.py
"""

from __future__ import annotations

# Intentional non-ASCII in labels: en-dash in ranges, Greek rho for Pearson,
# Cyrillic throughout (Russian thesis). Silence the ambiguous-char lint.
# ruff: noqa: RUF001
import json
import math
import re
from pathlib import Path
from typing import Any, cast

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

REPO = Path(__file__).resolve().parent.parent
RUNS = REPO / "outputs" / "runs"
FIGS = REPO / "docs" / "figures"  # tracked (outputs/ is gitignored)
LN2 = math.log(2)

# A4 thesis (vkr-masters) text block ≈ 16 cm. Every figure is sized to this
# full width so it drops into the column without LaTeX rescaling.
WIDTH = 6.3

plt.rcParams.update(
    {
        "figure.dpi": 200,
        "savefig.dpi": 200,
        # DejaVu Serif carries the Cyrillic glyphs for the Russian labels.
        "font.family": "DejaVu Serif",
        "font.size": 9,
        "axes.titlesize": 9.5,
        "axes.labelsize": 9,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linewidth": 0.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "legend.frameon": False,
        "legend.fontsize": 7.8,
        "legend.title_fontsize": 8,
        "lines.linewidth": 1.6,
        "lines.markersize": 4,
        "axes.unicode_minus": False,
    }
)

# Okabe-Ito colour-blind-safe palette.
C = {
    "blue": "#0072B2",
    "orange": "#E69F00",
    "green": "#009E73",
    "red": "#D55E00",
    "purple": "#CC79A7",
    "sky": "#56B4E9",
    "yellow": "#F0E442",
    "grey": "#777777",
}

_EVAL_RE = re.compile(r"eval iter=(\d+) \| val_loss=([0-9.]+)")
_STEP_RE = re.compile(r"iter\s+(\d+)/\d+ \| loss ([0-9.]+)")


def eval_curve(run_id: str) -> tuple[npt.NDArray[np.int_], npt.NDArray[np.float64]]:
    """Parse (iter, val_loss) eval points from a run's train.log."""
    log = RUNS / run_id / "logs" / "train.log"
    its: list[int] = []
    vals: list[float] = []
    for line in log.read_text().splitlines():
        m = _EVAL_RE.search(line)
        if m:
            its.append(int(m.group(1)))
            vals.append(float(m.group(2)))
    return np.array(its), np.array(vals)


def train_curve(run_id: str) -> tuple[npt.NDArray[np.int_], npt.NDArray[np.float64]]:
    """Parse (iter, train_loss) per-step points from a run's train.log."""
    log = RUNS / run_id / "logs" / "train.log"
    its: list[int] = []
    vals: list[float] = []
    for line in log.read_text().splitlines():
        m = _STEP_RE.search(line)
        if m:
            its.append(int(m.group(1)))
            vals.append(float(m.group(2)))
    return np.array(its), np.array(vals)


def _ema(y: npt.NDArray[np.float64], alpha: float = 0.15) -> npt.NDArray[np.float64]:
    """Exponential moving average to de-noise the per-step train loss."""
    out = np.empty_like(y)
    acc = y[0]
    for i, v in enumerate(y):
        acc = alpha * v + (1 - alpha) * acc
        out[i] = acc
    return out


def load_metrics(run_id: str) -> dict[str, Any]:
    p = RUNS / run_id / "eval_results.json"
    return cast("dict[str, Any]", json.loads(p.read_text())["metrics"])


# Run-ids used across the figures.
R_REC = "2026-05-26_21-08-04_recursive_aux0__seed42"  # A1.0 = ste = linear baseline
R_BPE = "2026-06-01_08-18-37_bpe_abl_bpe"
R_CHAR = "2026-05-26_15-46-44_char_abl_char"
R_SOFT = "2026-06-02_21-15-54_recursive_ddp_soft"
R_HARD = "2026-06-03_02-53-55_recursive_ddp_hardbce"
R_MLP = "2026-06-01_22-20-51_recursive_merge_mlp"
BPE_BP_PER_TOK = 4.178  # measured (see ABLATIONS_RESULTS.md A2)


def _training_curve(run: str, fname: str, title: str, ylabel: str) -> None:
    """Render one plain train+val learning curve (own y-scale per model)."""
    fig, ax = plt.subplots(figsize=(WIDTH, 4.0), constrained_layout=True)
    ti, tl = train_curve(run)
    ei, el = eval_curve(run)
    ax.plot(ti, tl, color=C["sky"], lw=1.0, alpha=0.45, label="train loss (шаг)")
    ax.plot(ti, _ema(tl), color=C["blue"], lw=2.0, label="train loss (EMA)")
    ax.plot(ei, el, color=C["red"], marker="o", lw=1.8, label="val loss")
    best = float(el.min())
    bi = int(ei[int(el.argmin())])
    # adaptive annotation offset so it works across loss scales (per-bp vs per-token).
    yr = float(max(tl.max(), el.max()) - min(tl.min(), el.min()))
    ax.scatter([bi], [best], color=C["red"], zorder=5, s=40, edgecolor="white")
    ax.annotate(
        f"лучший val {best:.3f}",
        xy=(bi, best),
        xytext=(bi - 0.30 * float(ti.max()), best + 0.10 * yr),
        fontsize=8,
        arrowprops={"arrowstyle": "->", "color": C["grey"], "lw": 0.8},
    )
    ax.set_xlabel("итерация обучения")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend(loc="upper right")
    _save(fig, fname)


def fig0_training_curves() -> None:
    """Plain train+val learning curves for each tokenizer (separate y-scales)."""
    _training_curve(
        R_REC,
        "fig0_train_recursive",
        "Кривая обучения: рекурсивная модель (CHM13)",
        "loss  (CE на нуклеотид)",
    )
    _training_curve(
        R_BPE,
        "fig0_train_bpe",
        "Кривая обучения: BPE (словарь 1024, CHM13)",
        "loss  (CE на токен BPE)",
    )
    _training_curve(
        R_CHAR,
        "fig0_train_char",
        "Кривая обучения: посимвольная модель (CHM13)",
        "loss  (CE на нуклеотид)",
    )


def fig1_tokenizer_bpn() -> None:
    """BPN-vs-iter for the three tokenizers at matched budget."""
    fig, ax = plt.subplots(figsize=(WIDTH, 4.3), constrained_layout=True)
    specs = [
        (R_REC, "Рекурсивный (адаптивный)", C["blue"], 1.0, "o"),
        (R_BPE, "BPE (словарь 1024)", C["orange"], BPE_BP_PER_TOK, "s"),
        (R_CHAR, "Посимвольный (по нукл.)", C["green"], 1.0, "^"),
    ]
    for run, label, col, bp_per_tok, mk in specs:
        it, val = eval_curve(run)
        bpn = (val / LN2) / bp_per_tok
        ax.plot(
            it,
            bpn,
            color=col,
            marker=mk,
            lw=2.2,
            markersize=5,
            label=f"{label} — лучш. {bpn.min():.3f}",
        )
    # focus on the meaningful band; the char curve overfits and shoots off-top.
    ax.set_ylim(1.730, 1.875)
    ax.annotate(
        "переобучение\nпосимвольной (A5)",
        xy=(7000, 1.872),
        xytext=(8200, 1.812),
        fontsize=7.5,
        ha="left",
        color=C["green"],
        arrowprops={"arrowstyle": "->", "color": C["green"], "lw": 0.8},
    )
    ax.set_xlabel("итерация обучения")
    ax.set_ylabel("val BPN  (бит / нуклеотид)")
    ax.set_title("Сравнение токенизаторов по val BPN (равный бюджет ~40M, CHM13)")
    ax.legend(loc="upper right", title="лучший BPN ↓")
    _save(fig, "fig1_tokenizer_bpn")


def fig2_ablation_curves() -> None:
    """ddp_mode (left) and merge_kind (right) val-loss curves."""
    fig, (axa, axb) = plt.subplots(1, 2, figsize=(WIDTH, 4.0), sharey=True, constrained_layout=True)

    for run, label, col, mk in [
        (R_REC, "ste (по умолч.)", C["blue"], "o"),
        (R_SOFT, "soft", C["sky"], "s"),
        (R_HARD, "hard_bce (aux=0.5)", C["red"], "^"),
    ]:
        it, val = eval_curve(run)
        axa.plot(it, val, color=col, marker=mk, label=f"{label} — {val[-1]:.4f}")
    axa.set_title("Режим обратного распространения")
    axa.set_xlabel("итерация обучения")
    axa.set_ylabel("val loss  (CE на нуклеотид)")
    axa.legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=1)

    for run, label, col, mk in [
        (R_REC, "linear (по умолч.)", C["blue"], "o"),
        (R_MLP, "mlp_hadamard", C["purple"], "D"),
    ]:
        it, val = eval_curve(run)
        axb.plot(it, val, color=col, marker=mk, label=f"{label} — {val[-1]:.4f}")
    axb.set_title("Оператор слияния")
    axb.set_xlabel("итерация обучения")
    axb.legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=1)

    fig.suptitle("Архитектурные абляции (рекурсивный, 15k итер., aux=0)", fontsize=10)
    _save(fig, "fig2_ablation_curves")


def fig3_downstream_auroc() -> None:
    """Downstream AUROC (and AUROC-like) metrics across benchmarks."""
    nt = load_metrics("eval_2026-06-01_12-30-06_recursive_nt_benchmarks")
    gb = load_metrics("eval_2026-06-01_12-30-06_recursive_genomic_benchmarks")
    bend = load_metrics("eval_2026-06-01_12-30-06_recursive_bend")
    dart = load_metrics("eval_dart_recursive")

    bars: list[tuple[str, str, float, str]] = [
        ("NT", "promoter_all", nt["promoter_all/auroc"], C["blue"]),
        ("NT", "enhancers", nt["enhancers/auroc"], C["blue"]),
        ("NT", "H3K4me3", nt["H3K4me3/auroc"], C["blue"]),
        ("GB", "nontata_prom", gb["human_nontata_promoters/auroc"], C["orange"]),
        ("GB", "enh_cohn", gb["human_enhancers_cohn/auroc"], C["orange"]),
        ("GB", "ocr", gb["human_ocr_ensembl/auroc"], C["orange"]),
        ("BEND", "chromatin", bend["chromatin_accessibility/auroc_macro"], C["green"]),
        ("BEND", "variant", bend["variant_effect/disease/auroc"], C["green"]),
        ("BEND", "histone", bend["histone_modification/auroc_macro"], C["green"]),
        ("DART", "motif (acc)", dart["task1_motif_discovery/accuracy"], C["red"]),
        ("DART", "chromatin (ρ)", dart["task4_chromatin_activity/pearson_mean"], C["red"]),
    ]
    fig, ax = plt.subplots(figsize=(WIDTH, 4.6), constrained_layout=True)
    x = np.arange(len(bars))
    vals = [b[2] for b in bars]
    cols = [b[3] for b in bars]
    ax.bar(x, vals, color=cols, width=0.72, edgecolor="white", linewidth=0.5)
    ax.axhline(0.5, color=C["grey"], ls="--", lw=1.0)
    for xi, v in zip(x, vals, strict=True):
        ax.text(float(xi), v + 0.012, f"{v:.2f}", ha="center", va="bottom", fontsize=6.5)
    ax.set_xticks(x)
    ax.set_xticklabels([b[1] for b in bars], rotation=40, ha="right", fontsize=7)
    ax.set_ylim(0, 0.82)
    ax.set_ylabel("AUROC  (DART: точность / ρ Пирсона)")
    ax.set_title("Оценка на бенчмарках — рекурсивный A1.0 (итер. 15k)")
    handles = [
        Patch(color=C["blue"], label="NT-Bench"),
        Patch(color=C["orange"], label="Genomic Bench"),
        Patch(color=C["green"], label="BEND"),
        Patch(color=C["red"], label="DART-Eval"),
        Line2D([], [], color=C["grey"], ls="--", lw=1.0, label="случайность"),
    ]
    # legend below the rotated tick labels — clear of the title
    ax.legend(
        handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.26), ncol=5, columnspacing=1.0
    )
    _save(fig, "fig3_downstream_auroc")


def fig4_span_length() -> None:
    """T3.1 mean span length by ENCODE cCRE label."""
    js = json.loads((RUNS / R_REC / "artifacts" / "span_dist" / "span_analysis.json").read_text())
    by = js["t3_1_length_by_label"]
    items = sorted(by.items(), key=lambda kv: kv[1]["mean"])
    labels = [k for k, _ in items]
    means = [v["mean"] for _, v in items]
    sems = [v["std"] / math.sqrt(v["count"]) for _, v in items]
    cols = [
        C["red"] if k == "PLS" else (C["grey"] if k == "background" else C["sky"]) for k in labels
    ]
    fig, ax = plt.subplots(figsize=(WIDTH, 4.6), constrained_layout=True)
    x = np.arange(len(labels))
    ax.bar(x, means, yerr=sems, color=cols, width=0.7, capsize=2.5, edgecolor="white")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=35, ha="right", fontsize=7.5)
    ax.set_ylabel("средняя длина спана  (п.н.)")
    ax.set_ylim(9.5, 11.0)
    ax.set_title("Длина адаптивных спанов по классам cCRE (chr8)")
    handles = [
        Patch(color=C["red"], label="PLS (промотор)"),
        Patch(color=C["sky"], label="другие классы cCRE"),
        Patch(color=C["grey"], label="фон"),
    ]
    # legend below the rotated tick labels — clear of the title
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=3)
    _save(fig, "fig4_span_length")


def fig5_functional_spans() -> None:
    """Span length over functional elements (JASPAR motif, PLS) vs background."""
    sd = json.loads((RUNS / R_REC / "artifacts" / "span_dist" / "span_analysis.json").read_text())
    md = json.loads((RUNS / R_REC / "artifacts" / "motif_dist" / "span_analysis.json").read_text())
    cc = sd["t3_1_length_by_label"]
    mm = md["t3_1_length_by_label"]
    rows = [
        ("JASPAR-мотив", mm["motif"]["mean"], mm["motif"], C["red"]),
        ("PLS (промотор)", cc["PLS"]["mean"], cc["PLS"], C["orange"]),
        ("фон", mm["background"]["mean"], mm["background"], C["grey"]),
        ("gene_body", cc["gene_body"]["mean"], cc["gene_body"], C["sky"]),
    ]
    fig, ax = plt.subplots(figsize=(WIDTH, 4.0), constrained_layout=True)
    x = np.arange(len(rows))
    means = [r[1] for r in rows]
    sems = [r[2]["std"] / math.sqrt(r[2]["count"]) for r in rows]
    cols = [r[3] for r in rows]
    ax.bar(x, means, yerr=sems, color=cols, width=0.62, capsize=3, edgecolor="white")
    for xi, m in zip(x, means, strict=True):
        ax.text(float(xi), m + 0.02, f"{m:.2f}", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels([r[0] for r in rows], fontsize=8.5)
    ax.set_ylim(9.4, 11.0)
    ax.set_ylabel("средняя длина спана  (п.н.)")
    ax.set_title("Функциональные элементы получают более короткие спаны (chr8)")
    _save(fig, "fig5_functional_spans")


def _save(fig: Figure, name: str) -> None:
    FIGS.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(FIGS / f"{name}.{ext}", bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {FIGS / name}.{{pdf,png}}")


def main() -> int:
    fig0_training_curves()
    fig1_tokenizer_bpn()
    fig2_ablation_curves()
    fig3_downstream_auroc()
    fig4_span_length()
    fig5_functional_spans()
    print(f"all figures → {FIGS}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
