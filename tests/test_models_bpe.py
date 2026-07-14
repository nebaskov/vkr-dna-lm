import torch
from models.bpe import Model, Tokenizer
from models.bpe.helpers import apply_merges, merge_pair, pair_stats, word_freqs


def test_helpers_pipeline():
    seqs = ["ACGT", "ACGT", "ACGA"]
    freqs = word_freqs(seqs)
    stats = pair_stats(freqs)
    best = max(stats, key=lambda p: stats[p])
    new_freqs = merge_pair(best, freqs)
    assert any("".join(best) in w for w in new_freqs)
    out = apply_merges("ACGT", [best])
    assert "".join(best) in "".join(out)


def test_tokenizer_specials_and_mask():
    tok = Tokenizer(vocab_size=64)
    assert tok.pad_token_id == 0
    assert tok.mask_token_id == 2
    assert "<mask>" in tok.vocab


def test_tokenizer_fit_and_encode():
    tok = Tokenizer(vocab_size=64)
    tok.fit(["ACGTACGTACGT"] * 50)
    base_vocab = {"<pad>", "<unk>", "<mask>", "<bos>", "A", "C", "G", "T", "N"}
    assert len(tok) > len(base_vocab)
    ids = tok.encode("ACGTACGT")
    assert ids.dtype == torch.long
    assert int(ids.shape[0]) <= len("ACGTACGT")


def test_tokenizer_save_load_round_trip(tmp_path):
    tok = Tokenizer(vocab_size=64)
    tok.fit(["ACGTACGT"] * 20)
    p = tmp_path / "bpe.json"
    tok.save(p)
    tok2 = Tokenizer(vocab_size=64)
    tok2.load(p)
    assert tok.vocab == tok2.vocab
    assert tok.encode("ACGTACGT").tolist() == tok2.encode("ACGTACGT").tolist()


def test_model_forward_and_collator():
    model = Model(n_layer=1, n_head=2, n_embd=16, block_size=64)
    collator = model.collator()
    batch = collator(["ACGTACGT", "ACGTACGTACGT"])
    logits, loss, info = model(batch["input_ids"], labels=batch["labels"])
    assert logits.shape[:-1] == batch["input_ids"].shape
    assert loss is not None
    assert torch.isfinite(loss)
    assert info == {}


def test_model_param_log():
    model = Model(n_layer=1, n_head=2, n_embd=16, block_size=64)
    assert model.num_params() > 0
    assert "M params" in model.summary()
