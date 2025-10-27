import os
import sys
import random
from typing import List

import torch
import torch.optim as optim

# Ensure project root in path
PROJECT_ROOT = os.path.dirname(os.path.dirname(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from orchestrator import Orchestrator


def synth_stimulus_to_symbols(stimulus: torch.Tensor, vocab: List[str], k: int = 3) -> List[List[str]]:
    """Map stimulus to target command tokens.

    Strategy: take top-K dimensions per sample and map to tokens by index.
    Avoid special tokens by offsetting indices if needed.
    """
    specials = {"<BOS>", "<EOS>", "<PAD>"}
    # Build token list excluding specials
    valid_tokens = [t for t in vocab if t not in specials]
    # If there are too few tokens, fallback to full vocab
    if len(valid_tokens) < k:
        valid_tokens = vocab

    B, D = stimulus.shape
    vals, idxs = torch.topk(stimulus, k=min(k, D), dim=1)
    out: List[List[str]] = []
    for row in idxs.tolist():
        toks = [valid_tokens[i % len(valid_tokens)] for i in row]
        out.append(toks)
    return out


def main():
    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    input_dim = 32
    plan_hidden = 48
    reason_hidden = 24

    orch = Orchestrator(input_dim=input_dim, plan_hidden=plan_hidden, reason_hidden=reason_hidden).to(device)
    orch.train()
    orch.set_batch_size(batch_size=16)

    # Optimize all trainable parameters end-to-end
    opt = optim.Adam(orch.parameters(), lr=1e-3)

    steps = 200
    batch = 16
    for step in range(1, steps + 1):
        stimulus = torch.rand(batch, input_dim, device=device)
        target_syms = synth_stimulus_to_symbols(stimulus, orch.comm.vocab, k=3)

        loss = orch.sequence_loss(stimulus, target_syms)
        opt.zero_grad()
        loss.backward()
        opt.step()

        if step % 20 == 0:
            with torch.no_grad():
                out = orch.step(stimulus[:2])
                gen = orch.comm.generate(out['reason_vector'], max_len=6, greedy=False, top_k=10, top_p=0.9, temperature=0.8)
            print(f"step {step:03d} | loss {loss.item():.4f} | gen {gen}")

    # Save communication weights checkpoint
    ckpt_dir = os.path.join(PROJECT_ROOT, 'checkpoints')
    os.makedirs(ckpt_dir, exist_ok=True)
    ckpt_path = os.path.join(ckpt_dir, 'comm_supervised.pt')
    orch.save_comm(ckpt_path)
    print(f"Saved comm checkpoint to {ckpt_path}")

    # Quick eval with fresh stimuli
    orch.eval()
    stimulus = torch.rand(2, input_dim, device=device)
    out = orch.step(stimulus)
    target_syms = synth_stimulus_to_symbols(stimulus, orch.comm.vocab, k=3)
    gen = orch.comm.generate(out['reason_vector'], max_len=6, greedy=False, top_k=10, top_p=0.9, temperature=0.8)
    print("target:", target_syms)
    print("generated:", gen)


if __name__ == "__main__":
    main()

