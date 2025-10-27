import os
import sys
import random
from typing import List

import torch
import torch.optim as optim

# Ensure project root is on path when running as a script
PROJECT_ROOT = os.path.dirname(os.path.dirname(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from zones.communication import CommunicationModule


def sample_symbol_batches(vocab: List[str], batch: int, min_len: int = 2, max_len: int = 5) -> List[List[str]]:
    specials = {"<BOS>", "<EOS>", "<PAD>"}
    atoms = [t for t in vocab if t not in specials]
    seqs: List[List[str]] = []
    for _ in range(batch):
        L = random.randint(min_len, max_len)
        seqs.append(random.sample(atoms, k=min(L, len(atoms))))
    return seqs


def main():
    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    input_dim = 32
    latent_dim = 24
    vocab = [f"TOK_{i}" for i in range(128)]

    comm = CommunicationModule(
        vocab=vocab,
        input_dim=input_dim,
        latent_dim=latent_dim,
        embed_dim=latent_dim,
        k=3,
        use_attention=True,
        temperature=1.0,
    ).to(device)

    # Optimizer over comm params (encoder/decoder/embeddings)
    opt = optim.Adam(comm.parameters(), lr=1e-3)

    steps = 200
    batch = 16
    for step in range(1, steps + 1):
        # Random symbolic sequences
        syms = sample_symbol_batches(comm.vocab, batch)
        # Encode to latent vector target
        vec = comm.symbols_to_vector(syms, dim=latent_dim).to(device)
        # Train the AR decoder to reconstruct the same sequence
        loss = comm.sequence_loss(vec, syms)
        opt.zero_grad()
        loss.backward()
        opt.step()

        if step % 20 == 0:
            with torch.no_grad():
                gen = comm.generate(vec[:2], max_len=6)
            print(f"step {step:03d} | loss {loss.item():.4f} | ex_gen {gen}")

    # Quick eval
    test_syms = sample_symbol_batches(comm.vocab, 2)
    test_vec = comm.symbols_to_vector(test_syms, dim=latent_dim).to(device)
    gen = comm.generate(test_vec, max_len=6)
    print("target:", test_syms)
    print("generated:", gen)


if __name__ == "__main__":
    main()
