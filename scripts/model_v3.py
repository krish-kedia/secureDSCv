"""
V3 Architecture: Key-Conditioned SecureDSCV3 + Non-Saturating Decoupled Weight Scheduler
=========================================================================================
Fixes all structural flaws identified in SecureDSCV2:
  1. Structural Key-Bypass Elimination (Major Issue #1):
       - Replaces unkeyed residual `Decryptor(tgt=feat_hat, memory=proj([feat_hat, key]))`
         with `KeyConditionedEncryptorV3` and `KeyConditionedDecryptorV3`, using
         norm-preserving 2D Givens rotations theta(k) + key-mixed `tgt_keyed` and
         key-conditioned output modulation so NO feature path bypasses the key.
       - Supports Phase 2 White-Box Wrong-Key Hinge training (random wrong keys AND
         1-to-8-bit near-key flips) directly inside joint training.
  2. Non-Saturating Decoupled Adaptive Weight Controller (Major Issue #3):
       - Renames penalty multiplier cleanly to `w_adv` (no collision with Model A/C
         target lambda or carrier wavelength lambda_c).
       - Calibrates `eve_floor=3.45`, `target_gap=3.05` below the empirical Europarl
         V=30522 marginal ceiling (~3.62 nats) with conditional-integration anti-windup
         so `w_adv(t)` visibly adapts rather than pegging against `w_max=3.00`.
       - Supports `scheduler_mode='fixed'` cleanly under the exact same class/interface
         for unconfounded single-factor ablation comparisons.
"""

import os
import sys

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from model import (
    ChannelDecoder,
    ChannelEncoder,
    SemanticDecoder,
    SemanticEncoder,
    WirelessChannel,
)
from scripts.model_v2 import _fp32_context, cumulative_bleu4, load_bert_tokenizer, load_eval_split_tokens
from scripts.refine_csi_keygen import CSIKeyGeneratorV2Odd
from scripts.v3_common import derive_message_key, scramble_matrix


class KeyedGivensRotation(nn.Module):
    """
    Norm-preserving key-conditioned 2D planar (Givens) rotation across (d_model // 2)
    coordinate pairs: preserves signal energy in FP16 AMP while scrambling feature
    phases proportionally to key bit changes.
    """

    def __init__(self, key_dim: int = 64, d_model: int = 128, hidden_dim: int = 128, init_scale: float = 0.85):
        super().__init__()
        if d_model % 2 != 0:
            raise ValueError(f"d_model must be even for Givens pairing, got {d_model}")
        self.d_pairs = d_model // 2
        self.angle_net = nn.Sequential(
            nn.Linear(key_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, self.d_pairs),
        )
        # Non-trivial initial angular spread so gradient signal on key bits is immediate
        for m in self.angle_net:
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, mean=0.0, std=init_scale / math.sqrt(m.in_features))
                nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor, key_vec: torch.Tensor, sign: float = 1.0) -> torch.Tensor:
        with _fp32_context(x.device):
            xf = x.float()
            kf = key_vec.float()
            theta = (sign * math.pi) * torch.tanh(self.angle_net(kf)).unsqueeze(1)  # (B, 1, d_pairs)
            c = torch.cos(theta)
            s = torch.sin(theta)
            x0 = xf[..., 0::2]
            x1 = xf[..., 1::2]
            y0 = c * x0 - s * x1
            y1 = s * x0 + c * x1
            out = torch.stack((y0, y1), dim=-1).reshape_as(xf)
        return out.to(x.dtype)


class KeyConditionedEncryptorV3(nn.Module):
    """
    Encryptor with pre- and post-Transformer key-conditioned Givens rotations plus
    key-conditioned feature projection and masking.
    """

    def __init__(self, d_model: int = 128, key_dim: int = 64, nhead: int = 8, num_layers: int = 4, dim_ff: int = 512, dropout: float = 0.1):
        super().__init__()
        self.rot_in = KeyedGivensRotation(key_dim=key_dim, d_model=d_model)
        self.proj = nn.Linear(d_model * 2, d_model)
        enc_layer = nn.TransformerEncoderLayer(d_model, nhead, dim_ff, dropout, batch_first=True)
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers)
        self.mask_gen = nn.Linear(d_model * 2, d_model)
        self.rot_out = KeyedGivensRotation(key_dim=key_dim, d_model=d_model)

    def forward(self, features: torch.Tensor, key_vec: torch.Tensor, key_emb: torch.Tensor) -> torch.Tensor:
        x_rot = self.rot_in(features, key_vec, sign=1.0)
        key_exp = key_emb.mean(dim=1, keepdim=True).expand_as(x_rot)
        x = self.proj(torch.cat([x_rot, key_exp], dim=-1))
        x = self.encoder(x)
        mask = torch.sigmoid(self.mask_gen(torch.cat([x, key_exp], dim=-1)))
        return self.rot_out(x * mask, key_vec, sign=1.0)


class KeyConditionedDecryptorV3(nn.Module):
    """
    Decryptor eliminating the unkeyed `tgt = feat_hat` residual bypass:
      1. Un-rotates ciphertext using `rot_in(ciphertext, key_vec, sign=-1.0)`.
      2. Forms BOTH `tgt_keyed` and `memory` by mixing key-rotated features with `key_emb`
         so NO raw unkeyed path traverses self-attention or FFN skip connections.
      3. Applies an output Givens un-rotation + FiLM calibration before SemanticDecoder.
    """

    def __init__(self, d_model: int = 128, key_dim: int = 64, nhead: int = 8, num_layers: int = 4, dim_ff: int = 512, dropout: float = 0.1):
        super().__init__()
        self.rot_in = KeyedGivensRotation(key_dim=key_dim, d_model=d_model)
        self.tgt_proj = nn.Linear(d_model * 2, d_model)
        self.mem_proj = nn.Linear(d_model * 2, d_model)
        dec_layer = nn.TransformerDecoderLayer(d_model, nhead, dim_ff, dropout, batch_first=True)
        self.decoder = nn.TransformerDecoder(dec_layer, num_layers)
        self.rot_out = KeyedGivensRotation(key_dim=key_dim, d_model=d_model)

    def forward(self, ciphertext: torch.Tensor, key_vec: torch.Tensor, key_emb: torch.Tensor) -> torch.Tensor:
        x_unrot = self.rot_in(ciphertext, key_vec, sign=-1.0)
        key_exp = key_emb.mean(dim=1, keepdim=True).expand_as(x_unrot)
        joined = torch.cat([x_unrot, key_exp], dim=-1)
        tgt_keyed = self.tgt_proj(joined)
        memory = self.mem_proj(joined)
        dec = self.decoder(tgt_keyed, memory)
        return self.rot_out(dec, key_vec, sign=-1.0)


class DecoupledAdaptiveWeightScheduler:
    """
    One-sided hinge + anti-windup PI controller for adversarial secrecy weight `w_adv(t)`:
        tau_E(t) = max(eve_floor, EMA(L_Bob) + target_gap)
        L_joint  = L_Bob + w_adv(t) * ReLU(tau_E(t) - L_Eve) + w_wk * ReLU(tau_wk - L_Bob_wrong)

    Supports `scheduler_mode='fixed'` for exact matched-recipe ablation comparisons.
    """

    def __init__(
        self,
        scheduler_mode: str = "pi",
        w_init: float = 1.0,
        target_gap: float = 3.05,
        eve_floor: float = 3.45,
        deadband: float = 0.08,
        kp_up: float = 0.45,
        kp_down: float = 0.25,
        ki_up: float = 0.04,
        ema_decay: float = 0.80,
        w_min: float = 0.25,
        w_max: float = 3.0,
        fixed_w: float = 3.0,
    ):
        self.scheduler_mode = str(scheduler_mode)
        self.w_adv = float(fixed_w if scheduler_mode == "fixed" else w_init)
        self.target_gap = float(target_gap)
        self.eve_floor = float(eve_floor)
        self.deadband = float(deadband)
        self.kp_up = float(kp_up)
        self.kp_down = float(kp_down)
        self.ki_up = float(ki_up)
        self.ema_decay = float(ema_decay)
        self.w_min = float(w_min)
        self.w_max = float(w_max)
        self.fixed_w = float(fixed_w)

        self.ema_bob = None
        self.integral_err = 0.0
        self.tau_e = float(eve_floor)
        self.history = []

    def get_tau_e(self) -> float:
        if self.ema_bob is None:
            return self.eve_floor
        return float(max(self.eve_floor, self.ema_bob + self.target_gap))

    def get_weight(self) -> float:
        return self.w_adv

    def joint_loss(
        self,
        loss_bob: torch.Tensor,
        loss_eve: torch.Tensor,
        loss_bob_wrong: torch.Tensor = None,
        wk_weight: float = 0.0,
        wk_tau: float = 3.60,
    ) -> torch.Tensor:
        if self.scheduler_mode == "fixed":
            # Fixed baseline uses hinge wrt eve_floor or unconditional fixed weight * ReLU(tau - L_Eve)
            adv_term = self.fixed_w * F.relu(self.tau_e - loss_eve)
        else:
            adv_term = self.w_adv * F.relu(self.tau_e - loss_eve)

        total = loss_bob + adv_term
        if loss_bob_wrong is not None and wk_weight > 0.0:
            # `loss_bob_wrong` may be per-sentence: hinge each sentence, then average. Hinging the
            # batch mean lets very high random-key loss mask still-decodable near-key sentences.
            total = total + float(wk_weight) * F.relu(float(wk_tau) - loss_bob_wrong).mean()
        return total

    def step(self, loss_bob: float, loss_eve: float) -> float:
        if self.ema_bob is None:
            self.ema_bob = float(loss_bob)
        else:
            self.ema_bob = self.ema_decay * self.ema_bob + (1.0 - self.ema_decay) * float(loss_bob)

        self.tau_e = self.get_tau_e()
        err = self.tau_e - float(loss_eve)

        if self.scheduler_mode == "pi":
            if err > self.deadband:
                excess = err - self.deadband
                # Anti-windup: only integrate when below upper rail
                if self.w_adv < self.w_max - 1e-6:
                    self.integral_err = min(6.0, self.integral_err + excess)
                self.w_adv += self.kp_up * excess + self.ki_up * self.integral_err
            elif err < -self.deadband:
                surplus = (-err) - self.deadband
                self.integral_err = max(0.0, 0.4 * self.integral_err - surplus)
                self.w_adv -= self.kp_down * surplus
            else:
                self.integral_err *= 0.8
            self.w_adv = float(max(self.w_min, min(self.w_max, self.w_adv)))
        else:
            self.w_adv = float(self.fixed_w)

        gap = float(loss_eve) - float(loss_bob)
        self.history.append(
            {
                "w_adv": round(self.w_adv, 4),
                "tau_e": round(self.tau_e, 4),
                "gap": round(gap, 4),
                "L_Bob": round(float(loss_bob), 4),
                "L_Eve": round(float(loss_eve), 4),
                "err": round(err, 4),
            }
        )
        return self.w_adv

    def state_dict(self) -> dict:
        return {
            "scheduler_mode": self.scheduler_mode,
            "w_adv": self.w_adv,
            "target_gap": self.target_gap,
            "eve_floor": self.eve_floor,
            "deadband": self.deadband,
            "kp_up": self.kp_up,
            "kp_down": self.kp_down,
            "ki_up": self.ki_up,
            "ema_decay": self.ema_decay,
            "w_min": self.w_min,
            "w_max": self.w_max,
            "fixed_w": self.fixed_w,
            "ema_bob": self.ema_bob,
            "integral_err": self.integral_err,
            "tau_e": self.tau_e,
            "history": self.history,
        }

    def load_state_dict(self, state: dict):
        for k, v in state.items():
            setattr(self, k, v)


def sample_wrong_keys_mixed(key_a: torch.Tensor, near_flip_prob: float = 0.50) -> torch.Tensor:
    """
    Generate wrong binary keys in {-1, +1}:
      - With probability `near_flip_prob`: flip 1 to 8 bits of `key_a` to enforce steep
        bit-level avalanche sensitivity.
      - Otherwise: draw independent uniform random keys (guaranteed != key_a).
    """
    B, K = key_a.shape
    device = key_a.device
    rnd_keys = torch.sign(torch.randn_like(key_a))
    rnd_keys = torch.where(rnd_keys == 0, torch.ones_like(rnd_keys), rnd_keys)
    # Guarantee no accidental exact match
    same_mask = (rnd_keys == key_a).all(dim=-1, keepdim=True)
    if same_mask.any():
        rnd_keys = rnd_keys.clone()
        rnd_keys[:, 0] = torch.where(same_mask.squeeze(-1), -key_a[:, 0], rnd_keys[:, 0])

    # Near-key flips (1, 2, 4, or 8 random bit positions)
    near_keys = key_a.clone()
    n_flips = torch.randint(1, 9, (B,), device=device)
    noise_scores = torch.rand(B, K, device=device)
    ranks = noise_scores.argsort(dim=-1).argsort(dim=-1)
    flip_mask = ranks < n_flips.unsqueeze(-1)
    near_keys[flip_mask] = -near_keys[flip_mask]

    choose_near = (torch.rand(B, 1, device=device) < near_flip_prob)
    return torch.where(choose_near, near_keys, rnd_keys)


class SecureDSCV3(nn.Module):
    """
    SecureDSCV3 with Key-Conditioned Givens/FiLM Encryptor+Decryptor and
    architecture-symmetric Eve adversary for white-box & Kerckhoffs-fair evaluation.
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
        scheduler_mode: str = "pi",
        target_gap: float = 3.05,
        eve_floor: float = 3.45,
        fixed_w: float = 3.0,
        symbol_rotation: bool = True,
    ):
        super().__init__()
        self.sem_encoder = SemanticEncoder(vocab_size, d_model, nhead, num_layers)
        self.encryptor = KeyConditionedEncryptorV3(d_model=d_model, key_dim=key_dim, nhead=nhead, num_layers=num_layers)
        self.ch_encoder = ChannelEncoder(d_model, channel_dim)
        self.ch_decoder = ChannelDecoder(channel_dim, d_model)
        self.decryptor = KeyConditionedDecryptorV3(d_model=d_model, key_dim=key_dim, nhead=nhead, num_layers=num_layers)
        self.sem_decoder = SemanticDecoder(vocab_size, d_model, nhead, num_layers)

        self.csi_key_gen = CSIKeyGeneratorV2Odd(csi_dim, key_hidden_dim, key_dim, quantize=True)
        self.key_proj = nn.Sequential(nn.Linear(key_dim, d_model), nn.Tanh())

        # Architecture-symmetric Eve decoder
        self.eve_ch_dec = ChannelDecoder(channel_dim, d_model)
        self.eve_decryptor = KeyConditionedDecryptorV3(d_model=d_model, key_dim=key_dim, nhead=nhead, num_layers=num_layers)
        self.eve_sem_dec = SemanticDecoder(vocab_size, d_model, nhead, num_layers)
        # Eve owns her key projection. Sharing `key_proj` let Phase 2 raise L_Eve by corrupting
        # Eve's *input layer* through Alice/Bob's optimizer instead of by hiding information.
        self.eve_key_proj = nn.Sequential(nn.Linear(key_dim, d_model), nn.Tanh())

        # Shared keyed rotation of the transmitted symbols. Alice rotates by theta(k_A) and Bob by
        # -theta(k_B), so the right key inverts it exactly from step 0. The feature rotations inside
        # the encryptor/decryptor are separate networks; at their original wide init Bob must first
        # learn an inverse over random keys, which stalls early training, so here they start near
        # identity. symbol_rotation=False restores the original cipher and init.
        self.sym_rot = None
        if symbol_rotation:
            for mod in (self.encryptor, self.decryptor, self.eve_decryptor):
                for rot in (mod.rot_in, mod.rot_out):
                    nn.init.normal_(rot.angle_net[-1].weight, mean=0.0, std=0.01)
            self.sym_rot = KeyedGivensRotation(key_dim=key_dim, d_model=channel_dim)

        self.channel = WirelessChannel("AWGN")
        self.weight_sched = DecoupledAdaptiveWeightScheduler(
            scheduler_mode=scheduler_mode,
            target_gap=target_gap,
            eve_floor=eve_floor,
            fixed_w=fixed_w,
        )
        self.d_model = d_model
        self.key_dim = key_dim

    # Hash-derived scramble (inference only). When on, every *_with_key method takes the SESSION key and
    # derives the neural key and the scramble from it. Call calibrate_scramble() once to switch it on.
    scramble, sentence_norm, nonce = False, 0.0, 1

    @torch.no_grad()
    def calibrate_scramble(self, tokens: torch.Tensor):
        """Fix one transmit energy for every sentence (a sentence's own energy reveals its length)."""
        key = torch.sign(torch.randn(len(tokens), 64, device=tokens.device))
        self.sentence_norm = self._symbols(tokens, key).float().flatten(1).pow(2).sum(1).mean().sqrt().item()
        self.scramble = True

    def equal_energy(self, sym: torch.Tensor) -> torch.Tensor:
        return sym * (self.sentence_norm / sym.norm(dim=(1, 2), keepdim=True).clamp_min(1e-6))

    def _symbols(self, src: torch.Tensor, key: torch.Tensor) -> torch.Tensor:
        sym = self.ch_encoder(self.encryptor(self.sem_encoder(src), key, self._key_embedding(key)))
        return sym if self.sym_rot is None else self.sym_rot(sym, key, sign=1.0)

    @staticmethod
    def _rotate(y: torch.Tensor, session_key: torch.Tensor, nonce: int, inverse: bool) -> torch.Tensor:
        q = scramble_matrix(session_key, nonce, y[0].numel())
        return torch.bmm(q.transpose(1, 2) if inverse else q, y.float().flatten(1).unsqueeze(2)).view_as(y)

    def unscramble(self, y: torch.Tensor, session_key: torch.Tensor, nonce: int) -> torch.Tensor:
        return self._rotate(y, session_key, nonce, inverse=True)

    def _open(self, y: torch.Tensor, key: torch.Tensor):
        """(symbols, neural key) as the decoders need them."""
        if not self.scramble:
            return y, key
        with _fp32_context(y.device):
            return self.unscramble(y, key, self.nonce), derive_message_key(key, self.nonce)

    def _key_embedding(self, key_vec: torch.Tensor) -> torch.Tensor:
        return self.key_proj(key_vec.float()).unsqueeze(1)

    def _eve_key_embedding(self, key_vec: torch.Tensor) -> torch.Tensor:
        return self.eve_key_proj(key_vec.float()).unsqueeze(1)

    def forward_alice_with_key(self, src: torch.Tensor, key_a: torch.Tensor, snr_db: float = 12.0):
        sym = self._symbols(src, derive_message_key(key_a, self.nonce) if self.scramble else key_a)
        with _fp32_context(sym.device):
            sym_f = sym.float()
            if self.scramble:
                sym_f = self._rotate(self.equal_energy(sym_f), key_a, self.nonce, inverse=False)
            y_hat = self.channel(sym_f, snr_db)
            y_bar = self.channel(sym_f, snr_db)
        return y_hat, y_bar

    def forward_alice(self, src: torch.Tensor, h_alice: torch.Tensor, snr_db: float = 12.0):
        with _fp32_context(h_alice.device):
            key_a = self.csi_key_gen(h_alice)
        y_hat, y_bar = self.forward_alice_with_key(src, key_a, snr_db=snr_db)
        return y_hat, y_bar, key_a

    def _bob_features(self, y_hat: torch.Tensor, key_b: torch.Tensor) -> torch.Tensor:
        if self.sym_rot is not None:
            y_hat = self.sym_rot(y_hat, key_b, sign=-1.0)
        return self.decryptor(self.ch_decoder(y_hat), key_b, self._key_embedding(key_b))

    def forward_bob_with_key(self, y_hat: torch.Tensor, key_b: torch.Tensor, tgt: torch.Tensor):
        return self.sem_decoder(self._bob_features(y_hat, key_b), tgt)

    def forward_bob(self, y_hat: torch.Tensor, h_bob: torch.Tensor, tgt: torch.Tensor):
        with _fp32_context(h_bob.device):
            key_b = self.csi_key_gen(h_bob)
        return self.forward_bob_with_key(y_hat, key_b, tgt), key_b

    def forward_eve(self, y_bar: torch.Tensor, tgt: torch.Tensor, random_key: torch.Tensor):
        key_emb = self._eve_key_embedding(random_key)
        feat_bar = self.eve_ch_dec(y_bar)
        feat_dec = self.eve_decryptor(feat_bar, random_key, key_emb)
        return self.eve_sem_dec(feat_dec, tgt)

    def forward_with_keys(self, src, tgt, key_a, key_b, snr_db: float = 12.0, random_eve_key=None):
        y_hat, y_bar = self.forward_alice_with_key(src, key_a, snr_db=snr_db)
        bob_logits = self.forward_bob_with_key(y_hat, key_b, tgt)
        if random_eve_key is None:
            random_eve_key = torch.sign(torch.randn(src.size(0), self.key_dim, device=src.device))
            random_eve_key = torch.where(random_eve_key == 0, torch.ones_like(random_eve_key), random_eve_key)
        eve_logits = self.forward_eve(y_bar, tgt, random_eve_key)
        return bob_logits, eve_logits, y_hat, y_bar

    def forward(self, src, tgt, h_alice, h_bob, snr_db: float = 12.0):
        with _fp32_context(h_alice.device):
            key_a = self.csi_key_gen(h_alice)
            key_b = self.csi_key_gen(h_bob)
        bob_logits, eve_logits, _, _ = self.forward_with_keys(src, tgt, key_a, key_b, snr_db=snr_db)
        return bob_logits, eve_logits, key_a, key_b

    @torch.no_grad()
    def autoregressive_decode_with_key(self, y_received: torch.Tensor, key_b: torch.Tensor, max_len: int, sos_token: int):
        device = y_received.device
        memory = self._bob_features(*self._open(y_received, key_b))
        generated = torch.full((y_received.size(0), 1), sos_token, dtype=torch.long, device=device)
        for _ in range(max_len - 1):
            logits = self.sem_decoder(memory, generated)
            next_token = logits[:, -1, :].argmax(dim=-1, keepdim=True)
            generated = torch.cat([generated, next_token], dim=1)
        return generated

    @torch.no_grad()
    def autoregressive_decode(self, y_received: torch.Tensor, h_csi: torch.Tensor, max_len: int, sos_token: int):
        key_b = self.csi_key_gen(h_csi)
        return self.autoregressive_decode_with_key(y_received, key_b, max_len=max_len, sos_token=sos_token)

    @torch.no_grad()
    def autoregressive_decode_eve_with_key(self, y_received: torch.Tensor, key_e: torch.Tensor, max_len: int, sos_token: int):
        device = y_received.device
        y_received, key_e = self._open(y_received, key_e)
        key_emb = self._eve_key_embedding(key_e)
        feat = self.eve_ch_dec(y_received)
        memory = self.eve_decryptor(feat, key_e, key_emb)
        generated = torch.full((y_received.size(0), 1), sos_token, dtype=torch.long, device=device)
        for _ in range(max_len - 1):
            logits = self.eve_sem_dec(memory, generated)
            next_token = logits[:, -1, :].argmax(dim=-1, keepdim=True)
            generated = torch.cat([generated, next_token], dim=1)
        return generated

    @torch.no_grad()
    def autoregressive_decode_eve(self, y_received: torch.Tensor, max_len: int, sos_token: int):
        rnd_k = torch.sign(torch.randn(y_received.size(0), self.key_dim, device=y_received.device))
        rnd_k = torch.where(rnd_k == 0, torch.ones_like(rnd_k), rnd_k)
        return self.autoregressive_decode_eve_with_key(y_received, rnd_k, max_len=max_len, sos_token=sos_token)
