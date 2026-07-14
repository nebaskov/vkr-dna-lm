from pathlib import Path

from hydra import compose, initialize_config_dir
from hydra.utils import instantiate
from omegaconf import OmegaConf
from torch.utils.data import DataLoader

CONFIG_DIR = str(Path(__file__).resolve().parent.parent / "configs")

MAIN_LOC_BUDGET = 120


def test_compose_train_config():
    with initialize_config_dir(version_base=None, config_dir=CONFIG_DIR):
        cfg = compose(config_name="config")
    assert cfg.mode == "train"
    assert cfg.model._target_.startswith("models.")
    assert cfg.tracker._target_.startswith("trackers.")
    assert cfg.trainer._target_.startswith("trainers.")
    assert cfg.data._target_.startswith("data.")


def test_compose_eval_overrides_evaluator():
    with initialize_config_dir(version_base=None, config_dir=CONFIG_DIR):
        cfg = compose(config_name="config", overrides=["mode=eval"])
    assert cfg.mode == "eval"
    assert "evaluator" in cfg
    assert cfg.evaluator._target_.startswith("evaluators.")


def test_instantiate_components():
    with initialize_config_dir(version_base=None, config_dir=CONFIG_DIR):
        cfg = compose(
            config_name="config",
            overrides=[
                "tracker=noop",
                "model.n_layer=1",
                "model.n_head=2",
                "model.n_embd=16",
                "model.block_size=32",
            ],
        )
    model = instantiate(cfg.model)
    tracker = instantiate(cfg.tracker)
    assert model.tokenizer is not None
    assert hasattr(model, "collator")
    assert tracker is not None


def test_trainer_instantiate_with_full_config_does_not_recurse(tmp_path):
    """Regression: Hydra must NOT walk full_config and try to instantiate
    nested `_target_` keys (e.g. `dataloader._target_=DataLoader`).
    """
    from models.char import Model
    from trackers.noop import Tracker
    from trainers.vanilla import MLMCollator

    OmegaConf.register_new_resolver("root", lambda *p: "/tmp/" + "/".join(p), replace=True)
    OmegaConf.register_new_resolver("shared", lambda *p: "/tmp/" + "/".join(p), replace=True)
    with initialize_config_dir(version_base=None, config_dir=CONFIG_DIR):
        cfg = compose(
            config_name="config",
            overrides=[
                "tracker=noop",
                "model.n_layer=1",
                "model.n_head=2",
                "model.n_embd=16",
                "model.block_size=32",
                "trainer.use_amp=false",
                f"trainer.out_dir={tmp_path}",
                "run_id=test-run",
            ],
        )
    model = Model(n_layer=1, n_head=2, n_embd=16, block_size=32)
    loader = DataLoader(
        ["ACGT"] * 4, batch_size=2, collate_fn=MLMCollator(model.tokenizer, device="cpu")
    )
    full = OmegaConf.to_container(cfg, resolve=True)
    assert isinstance(full, dict)
    assert full["dataloader"]["_target_"].endswith("DataLoader")

    trainer = instantiate(
        cfg.trainer,
        model=model,
        train_loader=loader,
        tracker=Tracker(),
        out_dir=str(tmp_path),
        full_config=full,
        _recursive_=False,
    )
    # full_config preserved as plain data; no instantiation attempted.
    # (Hydra may wrap dict kwargs in OmegaConf, so accept dict-likes.)
    assert trainer.full_config["dataloader"]["_target_"].endswith("DataLoader")
    assert trainer.full_config["data"]["_target_"].startswith("data.")


def test_main_loc_budget():
    main_py = Path(__file__).resolve().parent.parent / "main.py"
    lines = main_py.read_text().splitlines()
    assert len(lines) <= MAIN_LOC_BUDGET, (
        f"main.py has {len(lines)} LOC, budget is {MAIN_LOC_BUDGET}"
    )


def test_main_no_concrete_imports():
    main_py = Path(__file__).resolve().parent.parent / "main.py"
    src = main_py.read_text()
    assert "isinstance" not in src
    assert "from models.char" not in src
    assert "from models.bpe" not in src
    assert "from trackers.mlflow" not in src
    assert "from trainers.vanilla" not in src
