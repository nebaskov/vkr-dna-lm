from evaluators.dart_eval.tasks.base import DartEvalTask
from evaluators.dart_eval.tasks.task1_motif_discovery import Task1MotifDiscovery
from evaluators.dart_eval.tasks.task2_footprinting import Task2Footprinting
from evaluators.dart_eval.tasks.task3_peak_classification import Task3PeakClassification
from evaluators.dart_eval.tasks.task4_chromatin_activity import Task4ChromatinActivity
from evaluators.dart_eval.tasks.task5_variant_effect import Task5VariantEffect

ALL: list[type[DartEvalTask]] = [
    Task1MotifDiscovery,
    Task2Footprinting,
    Task3PeakClassification,
    Task4ChromatinActivity,
    Task5VariantEffect,
]

__all__ = [
    "ALL",
    "DartEvalTask",
    "Task1MotifDiscovery",
    "Task2Footprinting",
    "Task3PeakClassification",
    "Task4ChromatinActivity",
    "Task5VariantEffect",
]
