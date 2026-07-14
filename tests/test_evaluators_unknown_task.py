import pytest
from evaluators.bend import Evaluator as BendEval
from evaluators.dart_eval import Evaluator as DartEval
from evaluators.genomic_benchmarks import Evaluator as GBEval
from evaluators.nt_benchmarks import Evaluator as NTEval


@pytest.mark.parametrize("cls", [GBEval, DartEval, NTEval, BendEval])
def test_unknown_task_name_raises(cls):
    e = cls(task_names=["does_not_exist"])
    with pytest.raises(ValueError, match="unknown task_names"):
        e.tasks()
