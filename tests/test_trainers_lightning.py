def test_lightning_module_importable():
    from trainers.lightning import LitModule, Trainer

    assert LitModule is not None
    assert Trainer is not None


def test_lightning_module_construction():
    from models.char import Model
    from trainers.lightning.module import LitModule

    model = Model(n_layer=1, n_head=2, n_embd=16, block_size=64)
    lit = LitModule(model=model, total_iters=10)
    assert lit.model is model
