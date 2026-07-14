from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
os.chdir(ROOT)

from utils.env import load_env

load_env()

# Yadan 2019 -- Hydra config framework (yadan2019hydra).
import hydra
from hydra.core.hydra_config import HydraConfig
from hydra.utils import instantiate
from loguru import logger
from omegaconf import DictConfig, OmegaConf
from utils.checkpoints import load_pretrained, save_tokenizer_state
from utils.data import make_train_val_loaders
from utils.logging import log_config, setup_logging
from utils.paths import register_resolvers
from utils.results import run_and_record
from utils.seed import set_seed

register_resolvers(ROOT)


@hydra.main(version_base=None, config_path="configs", config_name="config")
def main(cfg: DictConfig) -> None:
    out_dir = Path(HydraConfig.get().run.dir).resolve()
    setup_logging(out_dir, mode=cfg.mode)
    run_id = str(cfg.run_id)
    logger.info(f"run_id → {run_id} | out_dir → {out_dir}")
    log_config(cfg)
    set_seed(int(cfg.seed), bool(cfg.get("deterministic", False)))

    model = instantiate(cfg.model)
    tracker = instantiate(cfg.tracker)
    model_choice = HydraConfig.get().runtime.choices["model"]

    if cfg.mode == "train":
        dataset = instantiate(cfg.data)
        dataset.load()
        logger.info(f"dataset {type(dataset).__module__} | {len(dataset):,} samples")
        if hasattr(model.tokenizer, "fit"):
            model.tokenizer.fit(dataset)
            if hasattr(model, "resize_token_embeddings"):
                model.resize_token_embeddings(len(model.tokenizer))
        save_tokenizer_state(model, out_dir)

        collator_kwargs = (
            OmegaConf.to_container(cfg.collator, resolve=True) if "collator" in cfg else {}
        )

        # Warm restart: load only the model weights from a prior checkpoint, keep
        # optimizer/scheduler/iter_num fresh so the new cosine schedule actually runs.
        # Distinct from `resume_from`, which restores full trainer state for an interrupt.
        from utils.checkpoints import load_into

        if init_from := cfg.get("pretrained_init"):
            model.to("cuda" if cfg.get("device") is None else cfg["device"])
            state = load_into(model, Path(init_from))
            logger.info(
                f"warm-restart init ← {init_from} (prior iter={state.get('iter_num', '?')})"
            )

        loader, val_loader = make_train_val_loaders(
            dataset,
            cfg.dataloader,
            model.collator(**collator_kwargs),
            val_split=float(cfg.get("val_split", 0.0)),
        )
        trainer = instantiate(
            cfg.trainer,
            model=model,
            train_loader=loader,
            val_loader=val_loader,
            tracker=tracker,
            out_dir=str(out_dir),
            run_name=run_id,
            full_config=OmegaConf.to_container(cfg, resolve=True),
            _recursive_=False,
        )
        trainer.train(resume_from=cfg.get("resume_from"))
    elif cfg.mode in ("eval", "finetune"):
        state, ckpt_path = load_pretrained(cfg, model, model_choice)
        evaluator = instantiate(cfg.evaluator)
        evaluator.download()
        evaluator.prepare()
        if cfg.mode == "eval":
            metrics = run_and_record(
                lambda: evaluator.evaluate(model=model),
                out_dir,
                run_id=run_id,
                model=model_choice,
                benchmark=str(HydraConfig.get().runtime.choices["evaluator"]),
                checkpoint=str(ckpt_path),
                iter_num=state.get("iter_num"),
                tracker=tracker,
            )
            logger.info(f"eval metrics: {metrics}")
        else:
            instantiate(
                cfg.trainer,
                model=model,
                evaluator=evaluator,
                tracker=tracker,
                full_config=OmegaConf.to_container(cfg, resolve=True),
                model_name=model_choice,
                benchmark=str(HydraConfig.get().runtime.choices["evaluator"]),
                checkpoint=str(ckpt_path),
                iter_num=state.get("iter_num"),
                _recursive_=False,
            ).train()
    else:
        raise ValueError(f"Unknown mode: {cfg.mode}")


if __name__ == "__main__":
    main()
