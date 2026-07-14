import pytest
from evaluators.base import Evaluator as BaseEvaluator
from evaluators.base import Task
from evaluators.bend import Evaluator as BendEval
from evaluators.dart_eval import Evaluator as DartEval
from evaluators.genomic_benchmarks import Evaluator as GBEval
from evaluators.nt_benchmarks import Evaluator as NTEval


def test_all_evaluators_inherit_base():
    for cls in (GBEval, DartEval, NTEval, BendEval):
        assert issubclass(cls, BaseEvaluator)


def test_genomic_benchmarks_lists_tasks():
    e = GBEval()
    tasks = e.tasks()
    assert len(tasks) == 5
    assert all(isinstance(t, Task) for t in tasks)
    assert {t.name for t in tasks} == {
        "human_nontata_promoters",
        "human_enhancers_cohn",
        "human_enhancers_ensembl",
        "human_ensembl_regulatory",
        "human_ocr_ensembl",
    }
    # human_ensembl_regulatory is the only non-binary task (enhancer/ocr/promoter).
    by_name = {t.name: t for t in tasks}
    assert by_name["human_ensembl_regulatory"].n_classes == 3
    assert by_name["human_enhancers_ensembl"].n_classes == 2


def test_nt_benchmarks_lists_tasks():
    e = NTEval()
    names = {t.name for t in e.tasks()}
    assert names >= {"promoter_all", "enhancers", "splice_sites_all", "H3K4me3"}


def test_dart_eval_tasks_need_downloaded_data(tmp_path):
    tasks = DartEval(data_dir=tmp_path).tasks()
    assert len(tasks) >= 3
    # All three tasks are implemented (zero-shot); without inputs they fail fast.
    for t in tasks:
        with pytest.raises(FileNotFoundError):
            t.evaluate(model=None)


def test_bend_lists_tasks_and_handle_missing_data(tmp_path):
    wired = {
        "chromatin_accessibility",
        "histone_modification",
        "cpg_methylation",
        "variant_effect",
        "gene_finding",
        "enhancer_annotation",
    }
    tasks = BendEval(data_dir=tmp_path).tasks()
    assert len(tasks) >= 7
    for t in tasks:
        # wired tasks fail because the data isn't downloaded; only splice_site
        # stays a scaffold (no data on the ERDA share).
        expected = FileNotFoundError if t.name in wired else NotImplementedError
        with pytest.raises(expected):
            t.evaluate(model=None)


def test_evaluator_filter_by_task_names():
    e = GBEval(task_names=["human_nontata_promoters"])
    tasks = e.tasks()
    assert len(tasks) == 1
    assert tasks[0].name == "human_nontata_promoters"


def test_nt_benchmarks_download_creates_dirs(tmp_path):
    from evaluators.nt_benchmarks import Evaluator

    e = Evaluator(data_dir=tmp_path / "nt")
    e.prepare()
    assert (tmp_path / "nt").exists()


class _FixedTask(Task):
    def __init__(self, name: str, result: dict[str, float] | None) -> None:
        self.name = name
        self._result = result

    def evaluate(self, model: object) -> dict[str, float]:
        if self._result is None:
            raise RuntimeError(f"{self.name} failed")  # NotImplementedError is treated as a stub
        return self._result


class _StubTask(Task):
    def __init__(self, name: str) -> None:
        self.name = name

    def evaluate(self, model: object) -> dict[str, float]:
        raise NotImplementedError(f"{self.name} not wired")


class _FakeEvaluator(BaseEvaluator):
    def __init__(self, tasks: list[Task]) -> None:
        self._tasks = tasks

    def download(self) -> None:  # pragma: no cover - unused
        pass

    def prepare(self) -> None:  # pragma: no cover - unused
        pass

    def tasks(self) -> list[Task]:
        return self._tasks


def test_evaluate_skips_failing_task_and_keeps_the_rest():
    e = _FakeEvaluator([_FixedTask("ok", {"accuracy": 1.0}), _FixedTask("broken", None)])
    assert e.evaluate(model=None) == {"ok/accuracy": 1.0}


def test_evaluate_reraises_when_every_task_fails():
    e = _FakeEvaluator([_FixedTask("a", None), _FixedTask("b", None)])
    with pytest.raises(RuntimeError):
        e.evaluate(model=None)


def test_evaluate_skips_stub_tasks_silently():
    # NotImplementedError counts as a "stub", not a failure: warning, no traceback,
    # not in errors → all-stub run returns {} instead of raising.
    e = _FakeEvaluator([_StubTask("a"), _StubTask("b")])
    assert e.evaluate(model=None) == {}


def test_evaluate_mixes_stubs_and_real_results():
    e = _FakeEvaluator([_FixedTask("ok", {"acc": 0.9}), _StubTask("stub")])
    assert e.evaluate(model=None) == {"ok/acc": 0.9}
