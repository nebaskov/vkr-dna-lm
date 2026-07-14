"""Inspect CIF boundary probabilities (p) around splice-site dinucleotides.

Usage:
    uv run python scripts/inspect_cif_alphas.py \
        --checkpoint outputs/runs/2026-06-20_16-59-44_cif_bare/checkpoints/best.pt \
        --n_seqs 50
"""
from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent.parent))

from models.cif.model import Model

DONORS = ["GT"]   # 5' splice site
ACCEPTORS = ["AG"]  # 3' splice site
NUCLEOTIDES = list("ACGT")


def random_seq(length: int = 200) -> str:
    return "".join(random.choices(NUCLEOTIDES, k=length))


def inject_splice_site(seq: str, pos: int, dinuc: str) -> str:
    s = list(seq)
    s[pos] = dinuc[0]
    s[pos + 1] = dinuc[1]
    return "".join(s)


@torch.no_grad()
def get_p_values(model: Model, seq: str) -> torch.Tensor:
    ids = model.tokenizer.encode(seq).unsqueeze(0).to(model.device)
    mask = (ids != model.tokenizer.pad_token_id).long()
    x = model.embed(ids)
    h_local = model.backbone.conv(x, attention_mask=mask)
    cif_out = model.backbone.cif(h_local, attention_mask=mask)
    return cif_out.p.squeeze(0).cpu()  # (L,)


def find_dinuc_positions(seq: str, dinuc: str) -> list[int]:
    return [i for i in range(len(seq) - 1) if seq[i : i + 2] == dinuc]


def analyze(model: Model, n_seqs: int = 50, seq_len: int = 200) -> None:
    gt_p_at: list[float] = []    # p at GT positions
    gt_p_off: list[float] = []   # p elsewhere
    ag_p_at: list[float] = []
    ag_p_off: list[float] = []

    for _ in range(n_seqs):
        seq = random_seq(seq_len)
        # inject GT and AG at fixed positions
        gt_pos = seq_len // 4
        ag_pos = seq_len * 3 // 4
        seq = inject_splice_site(seq, gt_pos, "GT")
        seq = inject_splice_site(seq, ag_pos, "AG")

        p = get_p_values(model, seq)
        L = len(seq)

        # window ±2 around splice site
        for di, positions, p_at, p_off in [
            ("GT", [gt_pos], gt_p_at, gt_p_off),
            ("AG", [ag_pos], ag_p_at, ag_p_off),
        ]:
            splice_idx = set()
            for pos in positions:
                splice_idx.update(range(max(0, pos - 2), min(L, pos + 4)))

            for i in range(L):
                val = float(p[i])
                if i in splice_idx:
                    p_at.append(val)
                else:
                    p_off.append(val)

    def stats(vals: list[float]) -> str:
        t = torch.tensor(vals)
        return f"mean={t.mean():.4f}  std={t.std():.4f}  min={t.min():.4f}  max={t.max():.4f}"

    print(f"\n{'='*60}")
    print(f"Uniform baseline p (init): {1/4:.4f}")
    print(f"{'='*60}")
    print(f"GT (5' donor) window:   {stats(gt_p_at)}")
    print(f"non-GT positions:       {stats(gt_p_off)}")
    print(f"{'='*60}")
    print(f"AG (3' acceptor) window:{stats(ag_p_at)}")
    print(f"non-AG positions:       {stats(ag_p_off)}")
    print(f"{'='*60}")

    # also show raw p distribution
    seq = random_seq(seq_len)
    p = get_p_values(model, seq)
    print(f"\nRandom sequence p histogram (first {seq_len} positions):")
    buckets = [0] * 10
    for v in p.tolist():
        buckets[min(int(v * 10), 9)] += 1
    for i, c in enumerate(buckets):
        bar = "#" * (c * 40 // max(buckets))
        print(f"  [{i/10:.1f}-{(i+1)/10:.1f}): {bar} ({c})")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--n_seqs", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)

    print(f"Loading checkpoint: {args.checkpoint}")
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model = Model()
    state = ckpt.get("model", ckpt)
    model.load_state_dict(state, strict=False)
    model = model.cuda() if torch.cuda.is_available() else model
    model.eval()

    analyze(model, n_seqs=args.n_seqs)


if __name__ == "__main__":
    main()
