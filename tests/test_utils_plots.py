from __future__ import annotations

import sys
from pathlib import Path

from utils.plots import (
    benchmark_barplot,
    make_plots,
    results_dataframe,
    write_results_markdown,
)
from utils.plots import (
    main as plots_main,
)
from utils.results import dump_eval_results, load_eval_results


def _seed(runs: Path) -> None:
    dump_eval_results(
        runs / "2026-01-01_00-00-00_char",
        run_id="r1",
        model="char",
        benchmark="genomic_benchmarks",
        checkpoint=None,
        iter_num=100,
        metrics={"human_nontata_promoters/accuracy": 0.6, "human_ocr_ensembl/accuracy": 0.55},
    )
    dump_eval_results(
        runs / "2026-01-02_00-00-00_bpe",
        run_id="r2",
        model="bpe",
        benchmark="genomic_benchmarks",
        checkpoint=None,
        iter_num=200,
        metrics={"human_nontata_promoters/accuracy": 0.65, "human_ocr_ensembl/accuracy": 0.50},
    )


def test_dataframe_shape(tmp_path: Path):
    runs = tmp_path / "runs"
    runs.mkdir()
    _seed(runs)
    df = results_dataframe(load_eval_results(runs))
    assert {"benchmark", "task", "label", "value"} <= set(df.columns)
    assert len(df) == 4
    assert set(df["task"]) == {"human_nontata_promoters", "human_ocr_ensembl"}
    assert set(df["label"]) == {"char@100", "bpe@200"}


def test_benchmark_barplot_writes_png(tmp_path: Path):
    runs = tmp_path / "runs"
    runs.mkdir()
    _seed(runs)
    df = results_dataframe(load_eval_results(runs))
    out = tmp_path / "plots"
    path = benchmark_barplot(df, "genomic_benchmarks", out)
    assert path.exists()
    assert path.suffix == ".png"
    assert path.stat().st_size > 0


def test_make_plots(tmp_path: Path):
    runs = tmp_path / "runs"
    runs.mkdir()
    _seed(runs)
    out = tmp_path / "plots"
    paths = make_plots(runs, out)
    assert [p.name for p in paths] == ["genomic_benchmarks.png"]
    assert paths[0].exists()


def test_make_plots_empty(tmp_path: Path):
    assert make_plots(tmp_path / "no_runs", tmp_path / "plots") == []


def test_write_results_markdown(tmp_path: Path):
    runs = tmp_path / "runs"
    runs.mkdir()
    _seed(runs)
    df = results_dataframe(load_eval_results(runs))
    png = tmp_path / "plots" / "genomic_benchmarks.png"
    png.parent.mkdir()
    png.write_bytes(b"\x89PNG\r\n\x1a\n")
    md = write_results_markdown(df, {"genomic_benchmarks": png}, tmp_path / "results.md")
    text = md.read_text()
    assert "## genomic_benchmarks" in text
    assert "human_nontata_promoters" in text
    assert str(png.resolve()) in text  # absolute path embedded


def test_write_results_markdown_empty(tmp_path: Path):
    md = write_results_markdown(results_dataframe([]), {}, tmp_path / "r.md")
    assert "No evaluation results" in md.read_text()


def test_main_cli(tmp_path: Path, monkeypatch):
    runs = tmp_path / "runs"
    runs.mkdir()
    _seed(runs)
    plots = tmp_path / "pl"
    report = tmp_path / "rep"
    monkeypatch.setattr(
        sys,
        "argv",
        ["plots", "--runs-dir", str(runs), "--plots-dir", str(plots), "--report-dir", str(report)],
    )
    plots_main()
    assert (plots / "genomic_benchmarks.png").exists()
    assert (report / "results.md").exists()


def test_main_cli_empty(tmp_path: Path, monkeypatch):
    runs = tmp_path / "empty"
    report = tmp_path / "rep"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "plots",
            "--runs-dir",
            str(runs),
            "--plots-dir",
            str(tmp_path / "pl"),
            "--report-dir",
            str(report),
        ],
    )
    plots_main()
    assert "No evaluation results" in (report / "results.md").read_text()
