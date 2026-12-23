"""
Step 2 Architecture: SecureDSCV2 + DecoupledAdaptiveLambdaScheduler
====================================================================
Fixes both bottlenecks identified in Enhanced SecureDSC (Model D):
  1. Key Generator (Step 1):
       Replaces CSIKeyGenerator with odd-symmetric CSIKeyGeneratorV2Odd
       (Straight-Through Estimator in training, 89% zero-comm agreement @ 12 dB,
       passes NIST SP 800-22 Monobit & Runs) and adds explicit key-injection hooks
       for BCH+Chase-2+Toeplitz reconciled keys (99.5% 1-probe / 100% 2-probe exact).
  2. Decoupled Adaptive Lambda Scheduler (Step 2):
       Replaces symmetric |L_Eve - lambda| (which pulled L_Eve down whenever
       L_Eve > lambda and oscillated at gap_target=1.5) with a one-sided
       deadzone-damped Proportional-Integral (PI) hinge controller:
           tau_E(t) = max(eve_floor, ema_L_Bob + target_gap)
           L_joint  = L_Bob + lam(t) * ReLU(tau_E(t) - L_Eve)
       When Eve is already confused (L_Eve >= tau_E), ReLU=0 so zero adversary
       gradient fights Bob's semantic reconstruction.
"""

import contextlib
import math
import os
import sys

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

import torch
import torch.nn as nn
import torch.nn.functional as F

from evaluate import bleu_n
from model import (
    ChannelDecoder,
    ChannelEncoder,
    Decryptor,
    Encryptor,
    SemanticDecoder,
    SemanticEncoder,
    WirelessChannel,
)
from scripts.refine_csi_keygen import CSIKeyGeneratorV2Odd


def _fp32_context(device: torch.device):
    if device.type != "cuda":
        return contextlib.nullcontext()
    if hasattr(torch, "amp") and hasattr(torch.amp, "autocast"):
        return torch.amp.autocast("cuda", enabled=False)
    return torch.cuda.amp.autocast(enabled=False)


class DecoupledAdaptiveLambdaScheduler:
    """
    One-sided hinge + deadzone-damped PI controller for adversarial privacy balance.

    Joint loss:
        L_joint = L_Bob + lambda(t) * ReLU(tau_E(t) - L_Eve)
    where dynamic threshold tau_E(t) = max(eve_floor, ema_bob + target_gap).

    Key guarantees vs legacy AdaptiveLambdaScheduler (|L_Eve - lam|):
      - Never penalizes L_Eve for being HIGHER than tau_E (eliminates Model D's
        downward pull on Eve's loss).
      - Applies zero adversarial gradient to Alice/Bob whenever Eve's loss clears tau_E.
      - Uses a deadzone around tau_E to prevent bang-bang limit-cycle oscillations.
      - Pure JSON/state_dict serializable (no unsafe pickle dependency).
    """

    def __init__(
        self,
        lambda_init: float = 0.8,
        target_gap: float = 3.35,
        eve_floor: float = 3.60,
        deadband: float = 0.08,
        kp_up: float = 0.40,
        kp_down: float = 0.15,
        ki_up: float = 0.05,
        ema_decay: float = 0.80,
        lambda_min: float = 0.25,
        lambda_max: float = 3.0,
    ):
        self.lam = float(lambda_init)
        self.target_gap = float(target_gap)
        self.eve_floor = float(eve_floor)
        self.deadband = float(deadband)
        self.kp_up = float(kp_up)
        self.kp_down = float(kp_down)
        self.ki_up = float(ki_up)
        self.ema_decay = float(ema_decay)
        self.lam_min = float(lambda_min)
        self.lam_max = float(lambda_max)

        self.ema_bob = None
        self.integral_err = 0.0
        self.tau_e = float(eve_floor)
        self.history = []

    def get_tau_e(self) -> float:
        if self.ema_bob is None:
            return self.eve_floor
        return float(max(self.eve_floor, self.ema_bob + self.target_gap))

    def get_lambda(self) -> float:
        return self.lam

    def joint_loss(self, loss_bob: torch.Tensor, loss_eve: torch.Tensor) -> torch.Tensor:
        """
        One-sided decoupled hinge penalty:
            L_joint = L_Bob + lambda(t) * ReLU(tau_E(t) - L_Eve)
        """
        penalty = F.relu(self.tau_e - loss_eve)
        return loss_bob + self.lam * penalty

    def step(self, loss_bob: float, loss_eve: float) -> float:
        """Call once per epoch with epoch-averaged (loss_bob, loss_eve)."""
        if self.ema_bob is None:
            self.ema_bob = float(loss_bob)
        else:
            self.ema_bob = self.ema_decay * self.ema_bob + (1.0 - self.ema_decay) * float(loss_bob)

        self.tau_e = self.get_tau_e()
        err = self.tau_e - float(loss_eve)  # >0 means Eve is stronger (lower loss) than desired

        if err > self.deadband:
            excess = err - self.deadband
            self.integral_err = min(10.0, self.integral_err + excess)
            self.lam += self.kp_up * excess + self.ki_up * self.integral_err
        elif err < -self.deadband:
            surplus = (-err) - self.deadband
            self.integral_err = max(0.0, 0.5 * self.integral_err - surplus)
            self.lam -= self.kp_down * surplus

        self.lam = float(max(self.lam_min, min(self.lam_max, self.lam)))
        gap = float(loss_eve) - float(loss_bob)
        self.history.append(
            {
                "lambda": round(self.lam, 4),
                "tau_e": round(self.tau_e, 4),
                "gap": round(gap, 4),
                "L_Bob": round(float(loss_bob), 4),
                "L_Eve": round(float(loss_eve), 4),
                "err": round(err, 4),
            }
        )
        return self.lam

    def state_dict(self) -> dict:
        return {
            "lam": self.lam,
            "target_gap": self.target_gap,
            "eve_floor": self.eve_floor,
            "deadband": self.deadband,
            "kp_up": self.kp_up,
            "kp_down": self.kp_down,
            "ki_up": self.ki_up,
            "ema_decay": self.ema_decay,
            "lam_min": self.lam_min,
            "lam_max": self.lam_max,
            "ema_bob": self.ema_bob,
            "integral_err": self.integral_err,
            "tau_e": self.tau_e,
            "history": self.history,
        }

    def load_state_dict(self, state: dict):
        for k, v in state.items():
            setattr(self, k, v)


class SecureDSCV2(nn.Module):
    """
    Step 2 SecureDSC combining CSIKeyGeneratorV2Odd + DecoupledAdaptiveLambdaScheduler.
    Compatible with all SecureDSC semantic/cipher/channel modules for optional warm-start
    from Model B (securedsc_model_B.pt) or training cleanly from scratch.
    """

    def __init__(
        self,
        vocab_size: int,
        d_model: int = 128,
        channel_dim: int = 16,
        csi_dim: int = 64,
        key_dim: int = 64,
        key_hidden_dim: int = 256,
        nhead: int = 8,
        num_layers: int = 4,
        target_gap: float = 3.35,
        eve_floor: float = 3.60,
    ):
        super().__init__()
        self.sem_encoder = SemanticEncoder(vocab_size, d_model, nhead, num_layers)
        self.encryptor = Encryptor(d_model, nhead, num_layers)
        self.ch_encoder = ChannelEncoder(d_model, channel_dim)
        self.ch_decoder = ChannelDecoder(channel_dim, d_model)
        self.decryptor = Decryptor(d_model, nhead, num_layers)
        self.sem_decoder = SemanticDecoder(vocab_size, d_model, nhead, num_layers)

        # Step 1 upgraded odd-symmetric CSI key generator
        self.csi_key_gen = CSIKeyGeneratorV2Odd(csi_dim, key_hidden_dim, key_dim, quantize=True)
        self.key_proj = nn.Sequential(nn.Linear(key_dim, d_model), nn.Tanh())

        # Independent eavesdropper receiver
        self.eve_ch_dec = ChannelDecoder(channel_dim, d_model)
        self.eve_decryptor = Decryptor(d_model, nhead, num_layers)
        self.eve_sem_dec = SemanticDecoder(vocab_size, d_model, nhead, num_layers)

        self.channel = WirelessChannel("AWGN")
        self.lambda_sched = DecoupledAdaptiveLambdaScheduler(
            target_gap=target_gap,
            eve_floor=eve_floor,
        )
        self.d_model = d_model
        self.key_dim = key_dim

    def _key_embedding(self, key_vec: torch.Tensor) -> torch.Tensor:
        return self.key_proj(key_vec.float()).unsqueeze(1)

    def forward_alice_with_key(self, src, key_a, snr_db: float = 12.0):
        key_emb = self._key_embedding(key_a)
        feat = self.sem_encoder(src)
        cipher = self.encryptor(feat, key_emb)
        sym = self.ch_encoder(cipher)
        with _fp32_context(sym.device):
            sym_f = sym.float()
            y_hat = self.channel(sym_f, snr_db)
            y_bar = self.channel(sym_f, snr_db)
        return y_hat, y_bar

    def forward_alice(self, src, h_alice, snr_db: float = 12.0):
        with _fp32_context(h_alice.device):
            key_a = self.csi_key_gen(h_alice)
        y_hat, y_bar = self.forward_alice_with_key(src, key_a, snr_db=snr_db)
        return y_hat, y_bar, key_a

    def forward_bob_with_key(self, y_hat, key_b, tgt):
        key_emb = self._key_embedding(key_b)
        feat_hat = self.ch_decoder(y_hat)
        feat_dec = self.decryptor(feat_hat, key_emb, feat_hat)
        return self.sem_decoder(feat_dec, tgt)

    def forward_bob(self, y_hat, h_bob, tgt):
        with _fp32_context(h_bob.device):
            key_b = self.csi_key_gen(h_bob)
        logits = self.forward_bob_with_key(y_hat, key_b, tgt)
        return logits, key_b

    def forward_eve(self, y_bar, tgt, random_key_emb):
        feat_bar = self.eve_ch_dec(y_bar)
        feat_dec = self.eve_decryptor(feat_bar, random_key_emb, feat_bar)
        return self.eve_sem_dec(feat_dec, tgt)

    def forward(self, src, tgt, h_alice, h_bob, snr_db: float = 12.0):
        y_hat, y_bar, key_a = self.forward_alice(src, h_alice, snr_db=snr_db)
        bob_logits, key_b = self.forward_bob(y_hat, h_bob, tgt)
        rnd = torch.randn(src.size(0), self.d_model, device=src.device).unsqueeze(1)
        eve_logits = self.forward_eve(y_bar, tgt, rnd)
        return bob_logits, eve_logits, key_a, key_b

    def forward_with_keys(self, src, tgt, key_a, key_b, snr_db: float = 12.0):
        y_hat, y_bar = self.forward_alice_with_key(src, key_a, snr_db=snr_db)
        bob_logits = self.forward_bob_with_key(y_hat, key_b, tgt)
        rnd = torch.randn(src.size(0), self.d_model, device=src.device).unsqueeze(1)
        eve_logits = self.forward_eve(y_bar, tgt, rnd)
        return bob_logits, eve_logits

    @torch.no_grad()
    def autoregressive_decode_with_key(self, y_received, key_b, max_len: int, sos_token: int):
        device = y_received.device
        key_emb = self._key_embedding(key_b)
        feat = self.ch_decoder(y_received)
        memory = self.decryptor(feat, key_emb, feat)
        generated = torch.full((y_received.size(0), 1), sos_token, dtype=torch.long, device=device)
        for _ in range(max_len - 1):
            logits = self.sem_decoder(memory, generated)
            next_token = logits[:, -1, :].argmax(dim=-1, keepdim=True)
            generated = torch.cat([generated, next_token], dim=1)
        return generated

    @torch.no_grad()
    def autoregressive_decode(self, y_received, h_csi, max_len: int, sos_token: int):
        key_b = self.csi_key_gen(h_csi)
        return self.autoregressive_decode_with_key(y_received, key_b, max_len=max_len, sos_token=sos_token)

    @torch.no_grad()
    def autoregressive_decode_eve(self, y_received, max_len: int, sos_token: int):
        device = y_received.device
        rnd = torch.randn(y_received.size(0), self.d_model, device=device).unsqueeze(1)
        return self.autoregressive_decode_eve_with_emb(y_received, rnd, max_len=max_len, sos_token=sos_token)

    @torch.no_grad()
    def autoregressive_decode_eve_with_emb(self, y_received, key_emb, max_len: int, sos_token: int):
        device = y_received.device
        feat = self.eve_ch_dec(y_received)
        memory = self.eve_decryptor(feat, key_emb, feat)
        generated = torch.full((y_received.size(0), 1), sos_token, dtype=torch.long, device=device)
        for _ in range(max_len - 1):
            logits = self.eve_sem_dec(memory, generated)
            next_token = logits[:, -1, :].argmax(dim=-1, keepdim=True)
            generated = torch.cat([generated, next_token], dim=1)
        return generated

    @torch.no_grad()
    def autoregressive_decode_eve_with_key(self, y_received, key_e, max_len: int, sos_token: int):
        return self.autoregressive_decode_eve_with_emb(
            y_received, self._key_embedding(key_e), max_len=max_len, sos_token=sos_token
        )


def load_bert_tokenizer(tokenizer_path: str = ""):
    """
    Load bert-base-uncased tokenizer cleanly offline (local directory / bundle)
    or online fallback for Kaggle/Colab compatibility.
    """
    from transformers import AutoTokenizer

    candidates = []
    if tokenizer_path:
        candidates.append(tokenizer_path if os.path.isabs(tokenizer_path) else os.path.join(ROOT_DIR, tokenizer_path))
    candidates.extend([
        os.path.join(ROOT_DIR, "tokenizer"),
        os.path.join(ROOT_DIR, "cloud", "tokenizer"),
    ])
    for cand in candidates:
        if os.path.isdir(cand):
            try:
                tok = AutoTokenizer.from_pretrained(cand, local_files_only=True)
                return tok, cand
            except Exception:
                pass
    try:
        tok = AutoTokenizer.from_pretrained("bert-base-uncased", local_files_only=True)
        return tok, "hf-cache:bert-base-uncased"
    except Exception:
        pass
    try:
        tok = AutoTokenizer.from_pretrained("bert-base-uncased")
        return tok, "hf-hub:bert-base-uncased"
    except Exception:
        return None, None


def load_eval_split_tokens(cache_path: str = "europarl_cache_seqlen20.pt", num_sentences: int = 200) -> torch.Tensor:
    """Recreate exact train.py/evaluate.py 90/10 split (seed=42) from any cache path."""
    resolved = cache_path if os.path.isabs(cache_path) else os.path.join(ROOT_DIR, cache_path)
    all_ids = torch.load(resolved, map_location="cpu", weights_only=True)
    train_size = int(0.9 * len(all_ids))
    test_size = len(all_ids) - train_size
    _, test_subset = torch.utils.data.random_split(
        range(len(all_ids)),
        [train_size, test_size],
        generator=torch.Generator().manual_seed(42),
    )
    eval_indices = test_subset.indices[:num_sentences]
    return all_ids[eval_indices]


def cumulative_bleu4(hypothesis, reference) -> float:
    """Standard geometric-mean BLEU-4 (paper Eq. 16)."""
    bp = min(1.0, math.exp(1.0 - len(reference) / max(1, len(hypothesis))))
    log_sum = 0.0
    for n in range(1, 5):
        p_n = bleu_n(hypothesis, reference, n)
        log_sum += 0.25 * math.log(max(p_n, 1e-10))
    return bp * math.exp(log_sum)


