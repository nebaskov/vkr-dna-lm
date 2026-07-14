from __future__ import annotations

import sys
from pathlib import Path

from loguru import logger
from omegaconf import DictConfig, OmegaConf

_FMT_CONSOLE = (
    "<green>{time:HH:mm:ss}</green> "
    "<level>{level: <8}</level> "
    "<cyan>{name}:{function}:{line}</cyan> - "
    "<level>{message}</level>"
)

_FMT_FILE = "{time:YYYY-MM-DD HH:mm:ss.SSS} | {level: <8} | {name}:{function}:{line} | {message}"


def setup_logging(
    out_dir: str | Path,
    mode: str = "train",
    level: str = "INFO",
    rotation: str = "100 MB",
    retention: int = 10,
) -> Path:
    out_dir = Path(out_dir)
    log_dir = out_dir / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_file = log_dir / f"{mode}.log"

    logger.remove()
    logger.add(sys.stderr, level=level, format=_FMT_CONSOLE, colorize=True)
    logger.add(
        log_file,
        level="DEBUG",
        format=_FMT_FILE,
        rotation=rotation,
        retention=retention,
        enqueue=True,
    )
    logger.info(f"logs → {log_file}")
    return log_file


def log_config(cfg: DictConfig) -> None:
    """Pretty-print a resolved Hydra config to the logger."""
    sep = "=" * 70
    logger.info(sep)
    logger.info("Hydra config:")
    for line in OmegaConf.to_yaml(cfg, resolve=True).rstrip().splitlines():
        logger.info(f"  {line}")
    logger.info(sep)
