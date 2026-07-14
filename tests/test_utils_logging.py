from pathlib import Path

from loguru import logger
from utils.logging import setup_logging


def test_setup_logging_creates_log_file(tmp_path):
    log_path = setup_logging(tmp_path / "run", mode="train")
    logger.info("hello world")
    logger.complete()
    assert log_path.exists()
    assert log_path.name == "train.log"
    assert log_path.parent == tmp_path / "run" / "logs"


def test_setup_logging_eval_mode(tmp_path):
    log_path = setup_logging(tmp_path / "run2", mode="eval")
    logger.info("eval msg")
    logger.complete()
    assert log_path.name == "eval.log"


def test_setup_logging_accepts_path_object(tmp_path):
    p: Path = tmp_path / "p"
    log_path = setup_logging(p)
    assert log_path.parent.parent == p
