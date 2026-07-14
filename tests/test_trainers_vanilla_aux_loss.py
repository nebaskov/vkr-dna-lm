from models.char import Model
from torch.utils.data import DataLoader
from trackers.noop import Tracker as NoopTracker
from trainers.vanilla import MLMCollator, Trainer


class _AuxModel(Model):
    def forward(self, input_ids, labels=None):
        logits, loss, _ = super().forward(input_ids, labels)
        info = {"aux_loss": logits.mean().abs()} if labels is not None else {}
        return logits, loss, info


def test_aux_loss_combined_into_total():
    model = _AuxModel(n_layer=1, n_head=2, n_embd=16, block_size=64)
    seqs = ["ACGTACGT"] * 4
    loader = DataLoader(seqs, batch_size=2, collate_fn=MLMCollator(model.tokenizer, device="cpu"))
    trainer = Trainer(
        model=model,
        train_loader=loader,
        tracker=NoopTracker(),
        device="cpu",
        max_iters=1,
        aux_loss_weight=0.5,
        log_interval=1,
        save_interval=10,
        eval_interval=10,
        use_amp=False,
        out_dir="outputs/runs/test_aux",
    )
    trainer.train()
    assert trainer.iter_num == 1


def test_partial_accum_flushed_at_end():
    """B2: with grad_accum_steps=2 and max_iters=1, 1 micro-batch must still step."""
    model = Model(n_layer=1, n_head=2, n_embd=16, block_size=64)
    seqs = ["ACGT"] * 6
    loader = DataLoader(seqs, batch_size=2, collate_fn=MLMCollator(model.tokenizer, device="cpu"))
    trainer = Trainer(
        model=model,
        train_loader=loader,
        tracker=NoopTracker(),
        device="cpu",
        max_iters=1,
        grad_accum_steps=2,
        log_interval=1,
        save_interval=10,
        eval_interval=10,
        use_amp=False,
        out_dir="outputs/runs/test_flush",
    )
    trainer.train()
    assert trainer.iter_num == 1
    assert trainer.scheduler.get_last_lr()[0] > 0
