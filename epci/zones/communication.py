from typing import List, Tuple, Optional, Dict

import torch
import torch.nn as nn
import torch.nn.functional as F

from neurons import SpikeEncoder
from core.interfaces import SpikeVectorBridge


class CommunicationModule(nn.Module):
    """Learnable bridge between neural activity and human-readable symbols.

    Features
    - Token embeddings with optional attention pooling for symbol -> vector
    - Weight-tied decoder for vector -> token logits with temperature
    - Top-K token extraction with probabilities
    - Still exposes simple `symbols_to_vector` and `vector_to_symbols` used by orchestrator
    """

    def __init__(
        self,
        vocab: Optional[List[str]] = None,
        encoder: Optional[SpikeEncoder] = None,
        input_dim: int = 0,
        latent_dim: int = 0,
        embed_dim: Optional[int] = None,
        k: int = 3,
        use_attention: bool = True,
        temperature: float = 1.0,
    ):
        super().__init__()
        # Vocab and indices (ensure specials)
        base_vocab = vocab or [f"TOK_{i}" for i in range(256)]
        self.BOS = "<BOS>"
        self.EOS = "<EOS>"
        self.PAD = "<PAD>"
        specials = [self.PAD, self.BOS, self.EOS]
        for sp in specials:
            if sp not in base_vocab:
                base_vocab.append(sp)
        self.vocab = base_vocab
        self.token_to_idx: Dict[str, int] = {tok: i for i, tok in enumerate(self.vocab)}
        self.vocab_size = len(self.vocab)
        self.pad_id = self.token_to_idx[self.PAD]
        self.bos_id = self.token_to_idx[self.BOS]
        self.eos_id = self.token_to_idx[self.EOS]

        # Dimensions
        self.input_dim = input_dim
        self.latent_dim = latent_dim if latent_dim > 0 else input_dim
        self.embed_dim = embed_dim if embed_dim is not None else max(8, self.latent_dim)

        # Encoder/decoder utilities
        self.encoder = encoder or SpikeEncoder()
        self.bridge = SpikeVectorBridge(self.encoder)

        # Token Embeddings
        self.embedding = nn.Embedding(self.vocab_size, self.embed_dim)

        # Attention pooling for symbol -> embedding vector
        self.use_attention = use_attention
        if self.use_attention:
            self.attn_query = nn.Parameter(torch.randn(self.embed_dim))

        # Projections for symbol->vector
        self.proj_to_input = nn.Linear(self.embed_dim, max(1, self.input_dim)) if self.input_dim > 0 else None
        self.proj_to_latent = nn.Linear(self.embed_dim, self.latent_dim)

        # Decoder: vector->token logits (weight-tying through embedding)
        self.proj_from_latent = nn.Linear(self.latent_dim, self.embed_dim)
        self.temperature = temperature
        self.k = k

        # Autoregressive sequence decoder
        self.dec_init = nn.Linear(self.latent_dim, self.embed_dim)
        self.decoder = nn.GRU(input_size=self.embed_dim, hidden_size=self.embed_dim, batch_first=True)

    def _pool_embeddings(self, token_ids: torch.Tensor) -> torch.Tensor:
        """Pool token embeddings to a single `[B, E]` representation."""
        # token_ids: [B, L]
        emb = self.embedding(token_ids)  # [B, L, E]
        if not self.use_attention:
            return emb.mean(dim=1)
        # Attention scores
        q = self.attn_query.view(1, 1, -1)  # [1,1,E]
        scores = (emb * q).sum(dim=-1) / (self.embed_dim ** 0.5)  # [B, L]
        weights = torch.softmax(scores, dim=1).unsqueeze(-1)  # [B, L, 1]
        pooled = (emb * weights).sum(dim=1)  # [B, E]
        return pooled

    def _symbols_to_ids(self, symbols: List[List[str]]) -> torch.Tensor:
        ids: List[List[int]] = []
        for toks in symbols:
            ids.append([self.token_to_idx.get(t, 0) for t in toks])
        max_len = max(1, max(len(x) for x in ids))
        # Pad with 0
        padded = [row + [0] * (max_len - len(row)) for row in ids]
        return torch.tensor(padded, dtype=torch.long)

    @torch.no_grad()
    def vector_to_symbols(
        self,
        vec: torch.Tensor,
        top_k: Optional[int] = None,
        temperature: Optional[float] = None,
        return_probs: bool = False,
    ) -> List[List[str]] | List[List[Tuple[str, float]]]:
        """Decode vectors to top-K symbols using a trainable decoder.

        Args:
            vec: [B, D] where D should equal latent_dim
        Returns:
            List of tokens (or tokens with probs) per batch
        """
        if vec.dim() != 2:
            raise ValueError("Expected [batch, dim] vector input")
        if vec.size(1) != self.latent_dim:
            # Project to latent if shapes differ
            vec = F.interpolate(vec.unsqueeze(1), size=self.latent_dim, mode='linear', align_corners=False).squeeze(1)

        # Project to embedding, then similarity against embedding matrix
        emb_vec = self.proj_from_latent(vec)  # [B, E]
        logits = emb_vec @ self.embedding.weight.t()  # [B, V]
        temp = temperature if temperature is not None else self.temperature
        probs = torch.softmax(logits / max(1e-6, temp), dim=-1)

        k = top_k or self.k
        vals, idxs = torch.topk(probs, k=min(k, self.vocab_size), dim=1)
        idxs_list = idxs.tolist()
        vals_list = vals.tolist()
        if return_probs:
            return [[(self.vocab[i], float(p)) for i, p in zip(row_idx, row_p)] for row_idx, row_p in zip(idxs_list, vals_list)]
        else:
            return [[self.vocab[i] for i in row] for row in idxs_list]

    def symbols_to_vector(self, symbols: List[List[str]], dim: int) -> torch.Tensor:
        """Map lists of symbols to a vector via learnable embeddings and pooling.

        The output is projected to the requested `dim` using a linear layer if
        it matches `input_dim` or `latent_dim`; otherwise, a light projection via
        interpolation is applied as a fallback.
        """
        token_ids = self._symbols_to_ids(symbols)  # [B, L]
        pooled = self._pool_embeddings(token_ids)  # [B, E]

        # Select appropriate projection
        if self.input_dim > 0 and dim == self.input_dim and self.proj_to_input is not None:
            out = self.proj_to_input(pooled)
        elif dim == self.latent_dim:
            out = self.proj_to_latent(pooled)
        else:
            # Fallback: project to latent then interpolate to requested dim
            latent = self.proj_to_latent(pooled)
            out = F.interpolate(latent.unsqueeze(1), size=dim, mode='linear', align_corners=False).squeeze(1)
        return out

    # Convenience wrappers for spikes bridge
    def vector_to_spikes(self, vec: torch.Tensor) -> torch.Tensor:
        return self.bridge.vector_to_spikes(vec)

    def spikes_to_vector(self, spikes: torch.Tensor) -> torch.Tensor:
        return self.bridge.spikes_to_vector(spikes)

    # ============================
    # Autoregressive sequence API
    # ============================
    def _ids_from_symbols(self, symbols: List[List[str]], add_bos: bool = False, add_eos: bool = False) -> torch.Tensor:
        rows: List[List[int]] = []
        for toks in symbols:
            row = [self.token_to_idx.get(t, 0) for t in toks]
            if add_bos:
                row = [self.bos_id] + row
            if add_eos:
                row = row + [self.eos_id]
            rows.append(row)
        max_len = max(1, max(len(r) for r in rows))
        padded = [r + [self.pad_id] * (max_len - len(r)) for r in rows]
        return torch.tensor(padded, dtype=torch.long)

    def sequence_logits(self, vec: torch.Tensor, tgt_in_ids: torch.Tensor) -> torch.Tensor:
        """Compute decoder logits given latent vector and teacher-forcing inputs.

        Args:
            vec: [B, D] latent vector (D = latent_dim)
            tgt_in_ids: [B, L] token ids for inputs (e.g., BOS + tokens)
        Returns:
            logits: [B, L, V]
        """
        if vec.size(1) != self.latent_dim:
            vec = F.interpolate(vec.unsqueeze(1), size=self.latent_dim, mode='linear', align_corners=False).squeeze(1)
        tgt_in_ids = tgt_in_ids.to(vec.device)
        h0 = torch.tanh(self.dec_init(vec)).unsqueeze(0)  # [1, B, E]
        inp = self.embedding(tgt_in_ids)  # [B, L, E]
        out, _ = self.decoder(inp, h0)  # [B, L, E]
        logits = out @ self.embedding.weight.t()  # [B, L, V]
        return logits

    def sequence_loss(self, vec: torch.Tensor, target_symbols: List[List[str]]) -> torch.Tensor:
        """Cross-entropy loss to reconstruct a token sequence from the vector.

        Teacher forcing with inputs = [BOS] + tokens and targets = tokens + [EOS].
        Ignores PAD positions.
        """
        device = vec.device
        tgt_in = self._ids_from_symbols(target_symbols, add_bos=True, add_eos=False).to(device)
        tgt_out = self._ids_from_symbols(target_symbols, add_bos=False, add_eos=True).to(device)
        logits = self.sequence_logits(vec, tgt_in)  # [B, L, V]
        B, L, V = logits.shape
        loss = F.cross_entropy(
            logits.reshape(B * L, V),
            tgt_out.reshape(B * L),
            ignore_index=self.pad_id,
        )
        return loss

    @torch.no_grad()
    def generate(
        self,
        vec: torch.Tensor,
        max_len: int = 6,
        temperature: Optional[float] = None,
        greedy: bool = True,
        top_k: Optional[int] = None,
        top_p: Optional[float] = None,
    ) -> List[List[str]]:
        """Generate a token sequence from a vector using the AR decoder.

        Args:
            temperature: softmax temperature
            greedy: if True, argmax; else sample
            top_k: restrict sampling to top-K tokens (sampling mode)
            top_p: nucleus sampling threshold (cumulative probability)
        """
        B = vec.size(0)
        if vec.size(1) != self.latent_dim:
            vec = F.interpolate(vec.unsqueeze(1), size=self.latent_dim, mode='linear', align_corners=False).squeeze(1)
        h = torch.tanh(self.dec_init(vec)).unsqueeze(0)  # [1, B, E]
        inp_id = torch.full((B, 1), self.bos_id, dtype=torch.long, device=vec.device)
        seqs: List[List[str]] = [[] for _ in range(B)]
        temp = temperature if temperature is not None else self.temperature
        for _ in range(max_len):
            inp = self.embedding(inp_id)  # [B, 1, E]
            out, h = self.decoder(inp, h)  # [B, 1, E]
            logits = out @ self.embedding.weight.t()  # [B, 1, V]
            probs = torch.softmax(logits.squeeze(1) / max(1e-6, temp), dim=-1)  # [B, V]
            if greedy:
                next_id = probs.argmax(dim=-1)
            else:
                # Apply top-k and/or top-p filtering per batch element
                filtered_ids = []
                for b in range(B):
                    p = probs[b]
                    indices = torch.arange(self.vocab_size, device=p.device)
                    if top_k is not None and top_k > 0:
                        vals, idxs = torch.topk(p, k=min(top_k, self.vocab_size))
                        p_filtered = torch.zeros_like(p)
                        p_filtered[idxs] = vals
                        p = p_filtered
                    if top_p is not None and 0 < top_p < 1:
                        sorted_p, sorted_idx = torch.sort(p, descending=True)
                        cumsum = torch.cumsum(sorted_p, dim=0)
                        mask = cumsum <= top_p
                        # Ensure at least one token remains
                        if not mask.any():
                            mask[0] = True
                        keep_idx = sorted_idx[mask]
                        p_filtered = torch.zeros_like(p)
                        p_filtered[keep_idx] = p[keep_idx]
                        p = p_filtered
                    # Renormalize and sample one
                    p = p / (p.sum() + 1e-8)
                    sampled = torch.multinomial(p, num_samples=1)
                    filtered_ids.append(sampled)
                next_id = torch.cat(filtered_ids, dim=0)
            for b in range(B):
                tok = self.vocab[int(next_id[b].item())]
                if tok == self.EOS:
                    continue
                if tok != self.PAD and tok != self.BOS:
                    seqs[b].append(tok)
            inp_id = next_id.unsqueeze(1)
        return seqs

    # ============================
    # Checkpointing
    # ============================
    def save_checkpoint(self, path: str):
        state = {
            'model': self.state_dict(),
            'config': {
                'vocab': self.vocab,
                'input_dim': self.input_dim,
                'latent_dim': self.latent_dim,
                'embed_dim': self.embed_dim,
                'k': self.k,
                'use_attention': self.use_attention,
                'temperature': self.temperature,
            }
        }
        torch.save(state, path)

    @staticmethod
    def load_checkpoint(path: str, map_location: Optional[str | torch.device] = None) -> 'CommunicationModule':
        ckpt = torch.load(path, map_location=map_location)
        cfg = ckpt['config']
        comm = CommunicationModule(
            vocab=cfg['vocab'],
            input_dim=cfg['input_dim'],
            latent_dim=cfg['latent_dim'],
            embed_dim=cfg['embed_dim'],
            k=cfg['k'],
            use_attention=cfg['use_attention'],
            temperature=cfg['temperature'],
        )
        comm.load_state_dict(ckpt['model'])
        return comm
