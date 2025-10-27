import os
import sys
import json
import csv
import argparse
from typing import List, Tuple, Dict, Any
from collections import Counter

import torch
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader

# Ensure project root in path
PROJECT_ROOT = os.path.dirname(os.path.dirname(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from orchestrator import Orchestrator


class StimulusTokensDataset(Dataset):
    """Loads stimulus vectors and token sequences from JSONL or CSV.

    JSONL: {"stimulus": [float,...], "tokens": ["TOK_1", ...]}
    CSV columns: stimulus, tokens
      - stimulus: JSON list or space/comma-separated floats
      - tokens: space-separated tokens
    """

    def __init__(self, path: str):
        self.path = path
        self.samples: List[Tuple[List[float], List[str]]] = []
        lower = path.lower()
        if lower.endswith('.jsonl'):
            with open(path, 'r', encoding='utf-8') as f:
                for line in f:
                    if not line.strip():
                        continue
                    obj = json.loads(line)
                    stim = obj['stimulus']
                    toks = self._extract_tokens(obj)
                    self.samples.append((list(map(float, stim)), toks))
        elif lower.endswith('.json'):
            with open(path, 'r', encoding='utf-8') as f:
                data = json.load(f)
                if isinstance(data, dict) and 'data' in data:
                    data = data['data']
                if not isinstance(data, list):
                    raise ValueError('JSON dataset must be a list of {stimulus, tokens} objects or wrapped in {"data": [...]}')
                for obj in data:
                    stim = obj['stimulus']
                    toks = self._extract_tokens(obj)
                    self.samples.append((list(map(float, stim)), toks))
        else:
            with open(path, 'r', encoding='utf-8') as f:
                reader = csv.DictReader(f)
                for row in reader:
                    stim_raw = row['stimulus']
                    toks_raw = row['tokens']
                    # Parse stimulus
                    try:
                        stim_list = json.loads(stim_raw)
                    except json.JSONDecodeError:
                        # Split by space or comma
                        parts = [p for p in stim_raw.replace(',', ' ').split() if p]
                        stim_list = [float(x) for x in parts]
                    toks = toks_raw.split()
                    self.samples.append((stim_list, toks))
        # Infer input_dim
        self._input_dim = len(self.samples[0][0]) if self.samples else 0

    @staticmethod
    def _extract_tokens(obj: Dict[str, Any]) -> List[str]:
        toks = obj.get('tokens')
        if toks is not None:
            return [str(t) for t in toks]
        if 'action' in obj:
            action = obj['action']
            if isinstance(action, list):
                return [f"ACT_{str(x)}" for x in action]
            return [f"ACT_{str(action)}"]
        raise KeyError('Expected one of "tokens" or "action" fields in dataset entry.')

    @property
    def input_dim(self) -> int:
        return self._input_dim

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        stim, toks = self.samples[idx]
        return torch.tensor(stim, dtype=torch.float32), toks


def collate_fn(batch: List[Tuple[torch.Tensor, List[str]]]) -> Tuple[torch.Tensor, List[List[str]]]:
    stims = [x for x, _ in batch]
    toks = [t for _, t in batch]
    return torch.stack(stims, dim=0), toks


def build_vocab(ds: StimulusTokensDataset, min_freq: int = 1) -> List[str]:
    cnt = Counter()
    for _, toks in ds.samples:
        cnt.update(toks)
    vocab = [tok for tok, c in cnt.items() if c >= min_freq]
    return vocab


def token_metrics_from_logits(logits: torch.Tensor, tgt_out: torch.Tensor, pad_id: int) -> Dict[str, float]:
    # logits: [B, L, V], tgt_out: [B, L]
    with torch.no_grad():
        pred = logits.argmax(dim=-1)
        mask = (tgt_out != pad_id)
        total = mask.sum().item()
        correct = ((pred == tgt_out) & mask).sum().item()
        acc = correct / total if total > 0 else 0.0
    return {'token_acc': acc}


def exact_match(gen: List[List[str]], targets: List[List[str]]) -> float:
    match = 0
    total = len(targets)
    for g, t in zip(gen, targets):
        # Compare up to target length
        g_cut = g[:len(t)]
        if g_cut == t:
            match += 1
    return match / total if total > 0 else 0.0


def main():
    parser = argparse.ArgumentParser(description='Supervised training: stimulus -> tokens')
    parser.add_argument('--train', type=str, required=True, help='Path to training data (JSONL or CSV)')
    parser.add_argument('--val', type=str, required=False, help='Path to validation data (JSONL or CSV)')
    parser.add_argument('--input-dim', type=int, default=0, help='Input dimension (0 to infer)')
    parser.add_argument('--plan-hidden', type=int, default=64)
    parser.add_argument('--reason-hidden', type=int, default=32)
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--epochs', type=int, default=5)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--save-dir', type=str, default=os.path.join(PROJECT_ROOT, 'checkpoints'))
    parser.add_argument('--save-name', type=str, default='comm_dataset.pt')
    parser.add_argument('--temperature', type=float, default=0.9)
    parser.add_argument('--top-k', type=int, default=10)
    parser.add_argument('--top-p', type=float, default=0.9)
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    train_ds = StimulusTokensDataset(args.train)
    val_ds = StimulusTokensDataset(args.val) if args.val else None

    input_dim = args.input_dim or train_ds.input_dim
    if input_dim <= 0:
        raise ValueError('Could not infer input_dim; specify --input-dim')

    vocab = build_vocab(train_ds)

    train_dl = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, collate_fn=collate_fn)
    val_dl = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, collate_fn=collate_fn) if val_ds else None

    orch = Orchestrator(
        input_dim=input_dim,
        plan_hidden=args.plan_hidden,
        reason_hidden=args.reason_hidden,
        vocab=vocab,
        track_emergence=True,
        emergence_bins=2,
        emergence_lag=1,
    ).to(device)
    orch.train()
    orch.set_batch_size(args.batch_size)
    opt = optim.Adam(orch.parameters(), lr=args.lr)

    best_val = float('inf')
    os.makedirs(args.save_dir, exist_ok=True)
    ckpt_path = os.path.join(args.save_dir, args.save_name)

    for epoch in range(1, args.epochs + 1):
        # Train
        running = 0.0
        for stimulus, tokens in train_dl:
            stimulus = stimulus.to(device)
            loss = orch.sequence_loss(stimulus, tokens)
            opt.zero_grad()
            loss.backward()
            opt.step()
            running += loss.item() * stimulus.size(0)
        train_loss = running / len(train_ds)

        # Validate
        val_loss = None
        tok_acc = None
        em = None
        if val_dl is not None:
            orch.eval()
            total_loss = 0.0
            total_acc = 0.0
            total_count = 0
            total_em = 0.0
            count_batches = 0
            emerg_metrics = {
                'practical_synergy': 0.0,
                'emergence_capacity': 0.0,
                'coalition_synergy': 0.0,
            }
            emerg_counts = {k: 0 for k in emerg_metrics}
            with torch.no_grad():
                for stimulus, tokens in val_dl:
                    stimulus = stimulus.to(device)
                    # Forward latent
                    p_spikes, p_vec = orch.plan(stimulus)
                    r_spikes, r_vec = orch.reason(p_vec)
                    orch.record_emergence(p_vec, r_vec)
                    # Loss
                    loss = orch.comm.sequence_loss(r_vec, tokens)
                    total_loss += loss.item() * stimulus.size(0)
                    # Token accuracy (teacher forcing)
                    tgt_in = orch.comm._ids_from_symbols(tokens, add_bos=True, add_eos=False).to(device)
                    tgt_out = orch.comm._ids_from_symbols(tokens, add_bos=False, add_eos=True).to(device)
                    logits = orch.comm.sequence_logits(r_vec, tgt_in)
                    m = token_metrics_from_logits(logits, tgt_out, orch.comm.pad_id)
                    total_acc += m['token_acc'] * stimulus.size(0)
                    total_count += stimulus.size(0)
                    # Exact-match via generation
                    gen = orch.comm.generate(r_vec, max_len=12, greedy=False, top_k=args.top_k, top_p=args.top_p, temperature=args.temperature)
                    total_em += exact_match(gen, tokens) * stimulus.size(0)
                    count_batches += 1
            if hasattr(orch, 'emergence_metrics'):
                metrics = orch.emergence_metrics(reset=True)
                for key in emerg_metrics:
                    if key in metrics:
                        emerg_metrics[key] = metrics[key]
                        emerg_counts[key] = 1
            val_loss = total_loss / len(val_ds)
            tok_acc = total_acc / total_count if total_count > 0 else 0.0
            em = total_em / total_count if total_count > 0 else 0.0
            orch.train()

        # Logging
        if val_dl is not None:
            extra = []
            if val_dl is not None:
                for key, val in emerg_metrics.items():
                    if emerg_counts[key] > 0:
                        extra.append(f"{key} {val:.4f}")
            extras = " | ".join(extra)
            msg = f"epoch {epoch:03d} | train_loss {train_loss:.4f} | val_loss {val_loss:.4f} | token_acc {tok_acc:.3f} | exact_match {em:.3f}"
            if extras:
                msg = f"{msg} | {extras}"
            print(msg)
        else:
            print(f"epoch {epoch:03d} | train_loss {train_loss:.4f}")

        # Save best
        if val_loss is not None and val_loss < best_val:
            best_val = val_loss
            orch.save_comm(ckpt_path)
            print(f"saved checkpoint: {ckpt_path}")
        elif val_loss is None:
            # No val set; save at end
            orch.save_comm(ckpt_path)

    print("Done.")


if __name__ == '__main__':
    main()
