import torch
from models.char import Model
from torch.utils.data import DataLoader
from trackers.noop import Tracker as NoopTracker
from trainers.vanilla import MLMCollator, Trainer, WarmupCosineSchedule


def test_warmup_cosine_schedule_phases():
    p = torch.nn.Linear(2, 2)
    opt = torch.optim.SGD(p.parameters(), lr=1.0)
    sched = WarmupCosineSchedule(opt, warmup_iters=4, total_iters=10, min_lr_ratio=0.1)
    sched.step()
    assert sched.get_last_lr()[0] == 0.25
    for _ in range(3):
        sched.step()
    assert sched.get_last_lr()[0] == 1.0
    for _ in range(6):
        sched.step()
    assert sched.get_last_lr()[0] == 0.1


def test_trainer_runs_one_step_cpu():
    model = Model(n_layer=1, n_head=2, n_embd=16, block_size=64)
    seqs = ["ACGTACGTACGT"] * 8
    collator = MLMCollator(model.tokenizer, device="cpu")
    loader = DataLoader(seqs, batch_size=2, collate_fn=collator)

    trainer = Trainer(
        model=model,
        train_loader=loader,
        tracker=NoopTracker(),
        device="cpu",
        max_iters=2,
        log_interval=1,
        save_interval=10,
        eval_interval=10,
        use_amp=False,
        out_dir="outputs/runs/test",
    )
    trainer.train()
    assert trainer.iter_num == 2


def test_trainer_checkpoint_round_trip(tmp_path):
    model = Model(n_layer=1, n_head=2, n_embd=16, block_size=64)
    seqs = ["ACGT"] * 4
    collator = MLMCollator(model.tokenizer, device="cpu")
    loader = DataLoader(seqs, batch_size=2, collate_fn=collator)
    trainer = Trainer(
        model=model,
        train_loader=loader,
        tracker=NoopTracker(),
        device="cpu",
        max_iters=1,
        log_interval=1,
        save_interval=1,
        eval_interval=10,
        use_amp=False,
        out_dir=str(tmp_path / "run"),
    )
    trainer.train()
    ckpt = tmp_path / "run" / "checkpoints" / "final.pt"
    assert ckpt.exists()
    fresh = Trainer(
        model=Model(n_layer=1, n_head=2, n_embd=16, block_size=64),
        train_loader=loader,
        tracker=NoopTracker(),
        device="cpu",
        max_iters=2,
        use_amp=False,
        out_dir=str(tmp_path / "run2"),
    )
    iter_num = fresh.load_checkpoint(str(ckpt))
    assert iter_num == 1


def test_early_stopping_halts_when_val_loss_plateaus(tmp_path):
    # Tiny model + identical batches → val loss is flat → patience exhausts
    # before max_iters and `_stopped_early` flips.
    model = Model(n_layer=1, n_head=2, n_embd=16, block_size=64)
    seqs = ["ACGTACGTACGTACGT"] * 4
    collator = MLMCollator(model.tokenizer, device="cpu")
    train_loader = DataLoader(seqs, batch_size=2, collate_fn=collator)
    val_loader = DataLoader(seqs, batch_size=2, collate_fn=collator)
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        tracker=NoopTracker(),
        device="cpu",
        max_iters=50,
        log_interval=10,
        save_interval=100,
        eval_interval=1,
        early_stop_patience=2,
        early_stop_min_delta=1e-6,
        use_amp=False,
        out_dir=str(tmp_path / "es"),
    )
    trainer.train()
    assert trainer._stopped_early is True
    # iter_num must reflect the true stopping iteration, not max_iters.
    assert trainer.iter_num < trainer.cfg.max_iters
    # `best.pt` was saved on the first improvement.
    assert (tmp_path / "es" / "checkpoints" / "best.pt").exists()
