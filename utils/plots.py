"""Render benchmark metric plots and markdown tables from eval result JSONs.

Reads every `outputs/runs/*/eval_results.json` (via `utils.results`),
flattens them into a DataFrame, and emits:

- one grouped-bar PNG per benchmark under `outputs/eval/plots/`;
- a markdown fragment (`outputs/report/results.md`) with per-benchmark
  tables + image references, to be `{{< include >}}`-ed by the Quarto
  report.

Run as a script: `uv run python -m utils.plots`.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")  # headless: save PNGs, never open a window.

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from loguru import logger

from utils.results import DEFAULT_RUNS_DIR, load_eval_results

DEFAULT_PLOTS_DIR = Path("outputs/eval/plots")
DEFAULT_REPORT_DIR = Path("outputs/report")
RESULTS_MD = "results.md"

_DF_COLUMNS = ["run_id", "model", "benchmark", "iter_num", "label", "task", "metric", "value"]


def results_dataframe(records: list[dict[str, Any]]) -> pd.DataFrame:
    """Flatten loaded eval records into one row per (run, task, metric)."""
    rows: list[dict[str, Any]] = []
    for r in records:
        model = r.get("model") or "?"
        iter_num = r.get("iter_num")
        label = f"{model}@{iter_num}" if iter_num is not None else (r.get("run_id") or model)
        for key, value in (r.get("metrics") or {}).items():
            task, _, metric = key.partition("/")
            rows.append(
                {
                    "run_id": r.get("run_id"),
                    "model": model,
                    "benchmark": r.get("benchmark"),
                    "iter_num": iter_num,
                    "label": label,
                    "task": task,
                    "metric": metric or "value",
                    "value": float(value),
                }
            )
    return pd.DataFrame(rows, columns=_DF_COLUMNS)


def benchmark_barplot(
    df: pd.DataFrame,
    benchmark: str,
    out_dir: str | Path = DEFAULT_PLOTS_DIR,
) -> Path:
    """Grouped bar chart of every task's metric for one benchmark."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    sub = df[df["benchmark"] == benchmark].sort_values(["task", "label"])
    n_tasks = max(int(sub["task"].nunique()), 1)
    fig, ax = plt.subplots(figsize=(max(6.0, 1.6 * n_tasks + 2.0), 4.5))
    sns.barplot(sub, x="task", y="value", hue="label", ax=ax)
    ax.set_title(f"{benchmark} — benchmark metrics")
    ax.set_xlabel("")
    ax.set_ylabel("score")
    ax.tick_params(axis="x", rotation=20)
    ax.legend(title="run", fontsize="small", loc="best")
    fig.tight_layout()
    path = out_dir / f"{benchmark}.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def make_plots(
    runs_dir: str | Path = DEFAULT_RUNS_DIR,
    out_dir: str | Path = DEFAULT_PLOTS_DIR,
) -> list[Path]:
    """Build one bar chart per benchmark; empty input → no files written."""
    df = results_dataframe(load_eval_results(runs_dir))
    if df.empty:
        logger.warning("no eval results found; nothing to plot")
        return []
    benchmarks = sorted(b for b in df["benchmark"].dropna().unique())
    return [benchmark_barplot(df, b, out_dir) for b in benchmarks]


def _md_table(pivot: pd.DataFrame) -> str:
    """Render a pivot table (index=task, columns=label) as a pipe-table."""
    cols = [str(c) for c in pivot.columns]
    head = "| task | " + " | ".join(cols) + " |"
    sep = "|" + " --- |" * (len(cols) + 1)
    body = []
    for task, row in pivot.iterrows():
        cells = " | ".join("" if pd.isna(v) else f"{float(v):.4f}" for v in row)
        body.append(f"| {task} | {cells} |")
    return "\n".join([head, sep, *body])


def write_results_markdown(
    df: pd.DataFrame,
    png_by_benchmark: dict[str, Path],
    path: str | Path,
) -> Path:
    """Write a markdown fragment with one section per benchmark.

    Each section has a pivot table (task by run-label) of metric values
    and, if a PNG was generated for that benchmark, an absolute-path
    image reference so include-path resolution can't break it.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if df.empty:
        path.write_text("_No evaluation results found. Run `make eval ...` first._\n")
        return path
    chunks: list[str] = []
    for benchmark in sorted(b for b in df["benchmark"].dropna().unique()):
        sub = df[df["benchmark"] == benchmark]
        pivot = sub.pivot_table(index="task", columns="label", values="value")
        pivot = pivot.reindex(sorted(pivot.index))
        chunks.append(f"## {benchmark}\n")
        chunks.append(_md_table(pivot) + "\n")
        png = png_by_benchmark.get(benchmark)
        if png is not None:
            chunks.append(f"\n![{benchmark} metrics]({png.resolve()})\n")
    path.write_text("\n".join(chunks))
    return path


def main() -> None:
    """Generate plot PNGs + the markdown results fragment for the report."""
    p = argparse.ArgumentParser(description=main.__doc__)
    p.add_argument("--runs-dir", type=Path, default=DEFAULT_RUNS_DIR)
    p.add_argument("--plots-dir", type=Path, default=DEFAULT_PLOTS_DIR)
    p.add_argument("--report-dir", type=Path, default=DEFAULT_REPORT_DIR)
    args = p.parse_args()

    records = load_eval_results(args.runs_dir)
    df = results_dataframe(records)
    pngs = make_plots(args.runs_dir, args.plots_dir) if not df.empty else []
    md_path = write_results_markdown(df, {p.stem: p for p in pngs}, args.report_dir / RESULTS_MD)
    logger.info(f"report fragment → {md_path}")
    for png in pngs:
        logger.info(f"plot → {png}")
    if df.empty:
        logger.warning("no plots written")


if __name__ == "__main__":
    main()
