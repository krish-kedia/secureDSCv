"""Data split and scoring helpers shared by V3 training and evaluation."""

import hashlib

import numpy as np
import torch


def _row_view(tokens: torch.Tensor) -> np.ndarray:
    arr = np.ascontiguousarray(tokens.cpu().numpy().astype(np.int32))
    return arr.view(np.dtype((np.void, arr.shape[1] * arr.itemsize))).ravel()


def _split(all_ids: torch.Tensor):
    """The same 90/10 seed-42 split used by every model in the project."""
    n_train = int(0.9 * len(all_ids))
    train_sub, test_sub = torch.utils.data.random_split(
        range(len(all_ids)), [n_train, len(all_ids) - n_train], generator=torch.Generator().manual_seed(42)
    )
    return all_ids[train_sub.indices].contiguous(), all_ids[test_sub.indices].contiguous()


def _unseen(candidates: torch.Tensor, train_tokens: torch.Tensor) -> torch.Tensor:
    """Drop candidates that also occur verbatim in the training split, keeping order."""
    seen = np.isin(_row_view(candidates), _row_view(train_tokens))
    return candidates[torch.from_numpy(~seen)]


def eval_test_split(all_ids: torch.Tensor, n_test: int):
    """Returns (train_tokens, first n_test held-out sentences that never occur in training)."""
    train_tokens, test_tokens = _split(all_ids)
    pool = test_tokens[: 2 * n_test + 200]
    return train_tokens, _unseen(pool, train_tokens)[:n_test]


def val_test_split(all_ids: torch.Tensor, n_val: int):
    """Returns (train_tokens, n_val sentences from the END of the held-out split)."""
    train_tokens, test_tokens = _split(all_ids)
    pool = test_tokens[-(2 * n_val + 200):]
    return train_tokens, _unseen(pool, train_tokens)[-n_val:]


def strip_after_sep(tokens: torch.Tensor, sep_id: int, pad_id: int = 0) -> torch.Tensor:
    """
    Blank everything after the first [SEP]. Targets after [SEP] are PAD and ignored by the loss,
    so what the decoder emits there is untrained and must not be scored.
    """
    is_sep = (tokens == sep_id).long()
    after = (is_sep.cumsum(dim=1) - is_sep) > 0
    return tokens.masked_fill(after, pad_id)


def derive_message_key(session_key: torch.Tensor, nonce: int) -> torch.Tensor:
    """
    Per-message key: SHAKE-256(session key bits || public nonce), as {-1, +1} of the same shape.
    A key recovered from one message then says nothing about the next one.
    """
    bits = (session_key > 0).to(torch.uint8).cpu().numpy()
    n = bits.shape[1]
    out = []
    for row in bits:
        digest = hashlib.shake_256(np.packbits(row).tobytes() + int(nonce).to_bytes(8, "big")).digest((n + 7) // 8)
        out.append(np.unpackbits(np.frombuffer(digest, dtype=np.uint8))[:n])
    return torch.from_numpy(np.stack(out)).to(session_key.device).float() * 2.0 - 1.0


def scramble_matrix(session_key: torch.Tensor, nonce: int, dim: int) -> torch.Tensor:
    """
    One random orthogonal dim x dim matrix per row of session_key, from SHAKE-256(label || key || public nonce).
    A nonce must never be reused with the same session key.
    """
    device, n = session_key.device, dim * dim
    bits = (session_key > 0).to(torch.uint8).cpu().numpy()
    raw = [hashlib.shake_256(b"scramble" + np.packbits(r).tobytes() + int(nonce).to_bytes(8, "big")).digest(4 * n) for r in bits]
    u = torch.from_numpy(np.stack([np.frombuffer(r, dtype=np.uint32) for r in raw]).astype(np.float64)).to(device)
    u = ((u + 0.5) / 2**32).view(len(raw), 2, n // 2)
    rad, ang = torch.sqrt(-2.0 * torch.log(u[:, 0])), 2.0 * np.pi * u[:, 1]
    g = torch.cat([rad * torch.cos(ang), rad * torch.sin(ang)], 1).view(-1, dim, dim).float()
    q, r = torch.linalg.qr(g)
    return q * torch.sign(torch.diagonal(r, dim1=1, dim2=2)).unsqueeze(1)
