"""
Step 1 Refined: Odd-Symmetric CSIKeyGeneratorV2 + Bob-Filtered Guard-Band
                + Shortened BCH(127) + Chase-2 Soft-Decision Reconciliation
                + Toeplitz Universal Hash Privacy Amplification
===========================================================================
Preserves all original repository files and scripts/tune_csi_keygen.py untouched.

Compares:
  1. Baseline CSIKeyGenerator (loaded from securedsc_enhanced.pt)
  2. CSIKeyGeneratorV2Odd (zero-communication 64-bit drop-in):
       - Exact antipodal odd symmetry f(-h) = -f(h) (bias=False, Tanh MLP)
       - Straight-Through Estimator (STE) + multi-SNR training [6, 9, 12, 15] dB
       - Bit-level orthogonal decorrelation + squared pairwise diversity loss
  3. V2_1Probe_Hamming_Ref (baseline reconciliation from Step 1 initial):
       - 1 snapshot -> symmetric top-108/keep-90 -> Hamming(15,11) -> Toeplitz(64,90)
  4. V2_1Probe_BCH_Chase (single-snapshot refined, net = 66 secret bits):
       - 1 snapshot (64 complex taps) -> Alice top-92 mask -> Bob picks 80 strongest
         -> BCH(127, 113, t=2) shortened to (80, 66, r=14 syndromes) + Chase-2 (L=5)
         -> Toeplitz(64, 80)
  5. V2_2Probe_BCH_Chase (2-probe subband/pilot refined, net = 66 secret bits):
       - 2 probes (2x64 complex taps) -> Alice top-144 mask -> Bob picks 108 strongest
         -> BCH(127, 85, t=6) shortened to (108, 66, r=42 syndromes) + Chase-2 (L=4)
         -> Toeplitz(64, 108)

Run from repo root:
    python scripts/refine_csi_keygen.py
"""

import json
import math
import os
import sys
import time

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

import numpy as np
import scipy.special
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

from model import CSIKeyGenerator, SecureDSC
from scripts.tune_csi_keygen import (
    build_toeplitz_matrix,
    evaluate_binary_keys,
    hamming15_11_reconcile,
    jakes_rho,
    run_attacker_test,
)


# ---------------------------------------------------------------------------
# 1. Exact Odd-Symmetric Zero-Comm CSI Key Generator
# ---------------------------------------------------------------------------
class CSIKeyGeneratorV2Odd(nn.Module):
    """
    Strictly antipodal-odd (f(-h) = -f(h)) drop-in replacement for CSIKeyGenerator.
    Guarantees E[sign(f(h))] = 0 under any zero-mean sign-symmetric CSI distribution.
    """

    def __init__(self, csi_dim: int = 64, hidden_dim: int = 256, key_dim: int = 64, quantize: bool = True):
        super().__init__()
        in_dim = csi_dim * 2
        self.skip = nn.Linear(in_dim, key_dim, bias=False)
        nn.init.orthogonal_(self.skip.weight)

        self.mlp = nn.Sequential(
            nn.Linear(in_dim, hidden_dim, bias=False),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim, bias=False),
            nn.Tanh(),
            nn.Linear(hidden_dim, key_dim, bias=False),
        )
        nn.init.zeros_(self.mlp[-1].weight)
        self.alpha = nn.Parameter(torch.tensor(0.1))
        self.scale = nn.Parameter(torch.tensor(2.0))
        self.quantize = quantize
        self.csi_dim = csi_dim
        self.key_dim = key_dim

    def forward_raw(self, h_complex):
        h_in = torch.cat([torch.real(h_complex).float(), torch.imag(h_complex).float()], dim=-1)
        logits = self.skip(h_in) + self.alpha * self.mlp(h_in)
        return torch.tanh(self.scale * logits)

    def forward(self, h_complex):
        soft = self.forward_raw(h_complex)
        if not self.quantize:
            return soft
        hard = torch.sign(soft)
        hard = torch.where(hard == 0, torch.ones_like(hard), hard)
        if self.training:
            return soft + (hard - soft).detach()
        return hard

    @staticmethod
    def loss_fn(soft_a, soft_b, margin: float = 0.75):
        l_mse = F.mse_loss(soft_a, soft_b)
        l_cos = (1.0 - F.cosine_similarity(soft_a, soft_b, dim=-1)).mean()
        l_cons = l_mse + 0.5 * l_cos

        l_margin = F.relu(margin - soft_a.abs()).mean() + F.relu(margin - soft_b.abs()).mean()

        b, d = soft_a.shape
        l_bias = (soft_a.mean(dim=0) ** 2).mean()
        perm = torch.randperm(b, device=soft_a.device)
        l_contr = (F.cosine_similarity(soft_a, soft_a[perm], dim=-1) ** 2).mean()

        # Bit-level decorrelation drives inter-bit lag autocorrelation -> 0.50 and high Runs p
        s_norm = soft_a / (soft_a.pow(2).mean(dim=0, keepdim=True).sqrt() + 1e-6)
        corr = (s_norm.T @ s_norm) / b
        off_mask = ~torch.eye(d, dtype=torch.bool, device=soft_a.device)
        l_bit_decorr = (corr[off_mask] ** 2).mean()

        l_div = l_bias + 0.5 * l_contr + 1.0 * l_bit_decorr
        return l_cons + 0.1 * l_margin + 2.0 * l_div


# ---------------------------------------------------------------------------
# 2. Vectorized GF(2^7) Shortened BCH(127) + Chase-2 Soft-Decision Decoder
# ---------------------------------------------------------------------------
def _build_gf128_tables():
    exp_tbl = np.zeros(255, dtype=np.int32)
    log_tbl = np.full(128, -1, dtype=np.int32)
    x = 1
    for i in range(127):
        exp_tbl[i] = x
        exp_tbl[i + 127] = x
        log_tbl[x] = i
        x <<= 1
        if x & 128:
            x ^= 0x83  # x^7 + x + 1

    gf_mul = np.zeros((128, 128), dtype=np.int32)
    for a in range(1, 128):
        for b in range(1, 128):
            gf_mul[a, b] = exp_tbl[(log_tbl[a] + log_tbl[b]) % 127]

    inv_aj = np.array([exp_tbl[(127 - j) % 127] if j > 0 else 1 for j in range(127)], dtype=np.int32)
    alpha_pow = np.ones((12, 127), dtype=np.int32)
    for p in range(1, 12):
        alpha_pow[p] = gf_mul[alpha_pow[p - 1], inv_aj]

    return exp_tbl, log_tbl, gf_mul, alpha_pow


EXP_128, LOG_128, GF_MUL_LUT, ALPHA_POW_LUT = _build_gf128_tables()


def build_bch127_H(t: int, n: int) -> np.ndarray:
    """Parity-check matrix H of binary BCH(127, 127 - 7*t, t) shortened to length n."""
    H = np.zeros((7 * t, n), dtype=np.uint8)
    for ti in range(t):
        p = 2 * ti + 1
        for j in range(n):
            val = int(EXP_128[(p * j) % 127])
            for b in range(7):
                H[7 * ti + b, j] = (val >> b) & 1
    return H


def bch_decode_single(syn_diff: np.ndarray, t: int, n: int):
    """Exact Berlekamp-Massey + vectorized Chien search over GF(2^7)."""
    S = [0] * (2 * t + 1)
    for ti in range(t):
        val = 0
        base = 7 * ti
        for b in range(7):
            if syn_diff[base + b]:
                val |= 1 << b
        S[2 * ti + 1] = val
    for k in range(2, 2 * t + 1, 2):
        S[k] = int(GF_MUL_LUT[S[k // 2], S[k // 2]])

    if not any(S[1:]):
        return []

    C = [1] + [0] * (2 * t)
    B = [1] + [0] * (2 * t)
    L = 0
    m = 1
    b_val = 1
    for n_step in range(2 * t):
        d = S[n_step + 1]
        for i in range(1, L + 1):
            d ^= int(GF_MUL_LUT[C[i], S[n_step + 1 - i]])
        if d == 0:
            m += 1
        else:
            T = C[:]
            inv_b = int(EXP_128[(127 - LOG_128[b_val]) % 127])
            coef = int(GF_MUL_LUT[d, inv_b])
            for i in range(m, 2 * t + 1):
                if B[i - m]:
                    C[i] ^= int(GF_MUL_LUT[coef, B[i - m]])
            if 2 * L <= n_step:
                L = n_step + 1 - L
                B = T
                b_val = d
                m = 1
            else:
                m += 1
    if L > t:
        return None

    acc = np.full(n, C[0], dtype=np.int32)
    ap = ALPHA_POW_LUT[:, :n]
    for i in range(1, L + 1):
        ci = C[i]
        if ci:
            acc ^= GF_MUL_LUT[ci, ap[i]]
    errs = np.flatnonzero(acc == 0)
    return errs.tolist() if len(errs) == L else None


def chase_decode_single(xb_row: np.ndarray, sb_conf_row: np.ndarray, syn_diff: np.ndarray, H: np.ndarray, t: int, L_chase: int) -> np.ndarray:
    """
    Bounded-distance BCH decoding enhanced with Chase-2 soft-reliability search
    over Bob's L_chase least-confident coordinates (zero extra public bits).
    """
    n = len(xb_row)
    base_errs = bch_decode_single(syn_diff, t, n)
    if base_errs is not None and len(base_errs) <= max(0, t - 2):
        out = xb_row.copy()
        if base_errs:
            out[base_errs] ^= 1
        return out

    weak_idx = np.argsort(np.abs(sb_conf_row))[:L_chase]
    best_out = None
    best_cost = 1e18

    for mask in range(1 << L_chase):
        test_syn = syn_diff.copy()
        flipped = []
        for b in range(L_chase):
            if (mask >> b) & 1:
                pos = int(weak_idx[b])
                test_syn ^= H[:, pos]
                flipped.append(pos)
        errs = bch_decode_single(test_syn, t, n)
        if errs is not None:
            tot = list(set(flipped).symmetric_difference(errs))
            cost = float(np.sum(np.abs(sb_conf_row[tot]))) if tot else 0.0
            if cost < best_cost:
                best_cost = cost
                out = xb_row.copy()
                if tot:
                    out[tot] ^= 1
                best_out = out
    return best_out if best_out is not None else xb_row.copy()


def prepare_alice_selection(sa: np.ndarray, sb: np.ndarray, ka_top: int, n_keep: int, H: np.ndarray):
    """
    Bob-filtered guard-band selection:
      1. Alice advertises mask of her top `ka_top` indices by |s_a|.
      2. Bob picks the `n_keep` indices inside Alice's mask maximizing |s_b|
         and returns them sorted canonically (hiding magnitude-rank order).
      3. Both extract binary bits; Alice computes H @ sel_a mod 2.
    Returns: sel_a (N, n_keep), sel_b (N, n_keep), sb_conf (N, n_keep),
             syn_a (N, r), pub_mask (N, D)
    """
    n, d = sa.shape
    ia = np.argsort(-np.abs(sa), axis=1)
    sel_a = np.zeros((n, n_keep), dtype=np.uint8)
    sel_b = np.zeros((n, n_keep), dtype=np.uint8)
    sb_conf = np.zeros((n, n_keep), dtype=np.float32)
    pub_mask = np.zeros((n, d), dtype=np.uint8)

    for i in range(n):
        cand = ia[i, :ka_top]
        b_order = np.argsort(-np.abs(sb[i, cand]))[:n_keep]
        chosen = np.sort(cand[b_order])
        pub_mask[i, chosen] = 1
        sel_a[i] = (sa[i, chosen] > 0).astype(np.uint8)
        sel_b[i] = (sb[i, chosen] > 0).astype(np.uint8)
        sb_conf[i] = sb[i, chosen]

    syn_a = (sel_a @ H.T) & 1
    return sel_a, sel_b, sb_conf, syn_a, pub_mask


def run_bch_reconcile_pair(sa: np.ndarray, sb: np.ndarray, ka_top: int, n_keep: int, t: int, L_chase: int, H: np.ndarray, toep: np.ndarray, decode_bob: bool = True):
    sel_a, sel_b, sb_conf, syn_a, pub_mask = prepare_alice_selection(sa, sb, ka_top, n_keep, H)
    ka = (sel_a @ toep.T) & 1
    if not decode_bob:
        return ka, None, syn_a, pub_mask

    syn_b = (sel_b @ H.T) & 1
    syn_diff = syn_a ^ syn_b
    n = sa.shape[0]
    rec_b = np.zeros_like(sel_b)
    for i in range(n):
        rec_b[i] = chase_decode_single(sel_b[i], sb_conf[i], syn_diff[i], H, t, L_chase)
    kb = (rec_b @ toep.T) & 1
    return ka, kb, syn_a, pub_mask


# Precompute matrices for Hamming ref, 1-Probe BCH+Chase, 2-Probe BCH+Chase
TOEPLITZ_64_90 = build_toeplitz_matrix(64, 90, seed=1234)
H_1P = build_bch127_H(t=2, n=80)
TOEP_1P = build_toeplitz_matrix(64, 80, seed=1234)
H_2P = build_bch127_H(t=6, n=108)
TOEP_2P = build_toeplitz_matrix(64, 108, seed=1234)


def run_hamming_ref(sa: np.ndarray, sb: np.ndarray, top_k_each: int = 108, keep_n: int = 90):
    n = sa.shape[0]
    ia = np.argsort(-np.abs(sa), axis=1)
    ib = np.argsort(-np.abs(sb), axis=1)
    top_b_mask = np.zeros((n, 128), dtype=bool)
    top_b_mask[np.arange(n)[:, None], ib[:, :top_k_each]] = True
    sel_a = np.zeros((n, keep_n), dtype=np.uint8)
    sel_b = np.zeros((n, keep_n), dtype=np.uint8)
    for i in range(n):
        oa = ia[i]
        both = [int(idx) for idx in oa[:top_k_each] if top_b_mask[i, idx]]
        if len(both) < keep_n:
            u = set(both)
            both.extend([int(idx) for idx in oa if idx not in u][: keep_n - len(both)])
        chosen = np.array(both[:keep_n], dtype=np.int32)
        sel_a[i] = (sa[i, chosen] > 0).astype(np.uint8)
        sel_b[i] = (sb[i, chosen] > 0).astype(np.uint8)
    sel_b_rec, syn = hamming15_11_reconcile(sel_a, sel_b)
    return (sel_a @ TOEPLITZ_64_90.T) & 1, (sel_b_rec @ TOEPLITZ_64_90.T) & 1, syn


def train_odd_kg(key_dim=64, n_steps=1200, batch_size=512, lr=2e-3, seed=42):
    torch.manual_seed(seed)
    kg = CSIKeyGeneratorV2Odd(csi_dim=64, hidden_dim=256, key_dim=key_dim, quantize=True)
    opt = optim.Adam(kg.parameters(), lr=lr)
    sched = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_steps)
    snr_choices = [6.0, 9.0, 12.0, 15.0]
    t0 = time.perf_counter()
    kg.train()
    for step in range(1, n_steps + 1):
        snr = snr_choices[step % len(snr_choices)]
        ha, hb, _ = CSIKeyGenerator.simulate_csi(batch_size, csi_dim=64, snr_db=snr, device="cpu")
        opt.zero_grad()
        loss = CSIKeyGeneratorV2Odd.loss_fn(kg.forward_raw(ha), kg.forward_raw(hb))
        loss.backward()
        opt.step()
        sched.step()
    dt = time.perf_counter() - t0
    kg.eval()
    print(f"[Train CSIKeyGeneratorV2Odd (key_dim={key_dim})] {n_steps} steps ({n_steps*batch_size:,} pairs) in {dt:.2f}s")
    return kg, dt


def main():
    torch.manual_seed(42)
    np.random.seed(42)

    base_model = SecureDSC(vocab_size=30522)
    base_model.load_state_dict(
        torch.load(os.path.join(ROOT_DIR, "securedsc_enhanced.pt"), map_location="cpu", weights_only=True)
    )
    base_model.eval()
    kg_base = base_model.csi_key_gen

    kg_odd_64, t_odd_64 = train_odd_kg(key_dim=64, n_steps=1200, batch_size=512, lr=2e-3, seed=42)
    kg_odd_128, t_odd_128 = train_odd_kg(key_dim=128, n_steps=1200, batch_size=512, lr=2e-3, seed=43)

    results_dir = os.path.join(ROOT_DIR, "results")
    os.makedirs(results_dir, exist_ok=True)
    torch.save(
        {"kg_odd_64": kg_odd_64.state_dict(), "kg_odd_128": kg_odd_128.state_dict()},
        os.path.join(results_dir, "csi_keygen_v2_refined.pt"),
    )

    snr_list = [0, 3, 6, 9, 12, 15]
    summary = {
        "training": {
            "kg_odd_64_seconds": round(t_odd_64, 2),
            "kg_odd_128_seconds": round(t_odd_128, 2),
            "steps": 1200,
            "batch_size": 512,
            "snr_schedule": [6.0, 9.0, 12.0, 15.0],
        },
        "reconcile_configs": {
            "V2_1Probe_Hamming_Ref": {"probes": 1, "ka_top": 108, "keep_n": 90, "parity_bits": 24, "net_secret_bits": 66, "ecc": "6x Hamming(15,11,t=1)"},
            "V2_1Probe_BCH_Chase": {"probes": 1, "ka_top": 92, "keep_n": 80, "parity_bits": 14, "net_secret_bits": 66, "ecc": "BCH(127,113,t=2) shortened(80,66) + Chase-2(L=5)"},
            "V2_2Probe_BCH_Chase": {"probes": 2, "ka_top": 144, "keep_n": 108, "parity_bits": 42, "net_secret_bits": 66, "ecc": "BCH(127,85,t=6) shortened(108,66) + Chase-2(L=4)"},
        },
        "kar_sweep_2000_trials": {
            "Baseline": {},
            "V2_Odd_ZeroComm_64": {},
            "V2_1Probe_Hamming_Ref": {},
            "V2_1Probe_BCH_Chase": {},
            "V2_2Probe_BCH_Chase": {},
        },
        "diversity_and_nist": {},
        "attacker_test": {},
        "jakes_doppler_12db": {},
        "correlated_eve_12db": {},
    }

    # 1. Multi-SNR KAR Sweep (2,000 trials per SNR)
    print("\n=== 1. Multi-SNR Key Agreement Comparison (n=2,000 trials/SNR) ===")
    torch.manual_seed(42)
    with torch.no_grad():
        for snr in snr_list:
            ha1, hb1, _ = CSIKeyGenerator.simulate_csi(2000, 64, snr_db=snr)
            ha2, hb2, _ = CSIKeyGenerator.simulate_csi(2000, 64, snr_db=snr)

            qa_b = (kg_base(ha1) > 0).float(); qb_b = (kg_base(hb1) > 0).float()
            summary["kar_sweep_2000_trials"]["Baseline"][str(snr)] = {
                "bit_pct": round(float((qa_b == qb_b).float().mean().item() * 100.0), 2),
                "exact_pct": round(float((qa_b == qb_b).all(dim=-1).float().mean().item() * 100.0), 2),
            }

            qa_o = (kg_odd_64(ha1) > 0).float(); qb_o = (kg_odd_64(hb1) > 0).float()
            summary["kar_sweep_2000_trials"]["V2_Odd_ZeroComm_64"][str(snr)] = {
                "bit_pct": round(float((qa_o == qb_o).float().mean().item() * 100.0), 2),
                "exact_pct": round(float((qa_o == qb_o).all(dim=-1).float().mean().item() * 100.0), 2),
            }

            sa1 = kg_odd_128.forward_raw(ha1).numpy(); sb1 = kg_odd_128.forward_raw(hb1).numpy()
            sa2 = kg_odd_128.forward_raw(ha2).numpy(); sb2 = kg_odd_128.forward_raw(hb2).numpy()

            ka_h, kb_h, _ = run_hamming_ref(sa1, sb1)
            summary["kar_sweep_2000_trials"]["V2_1Probe_Hamming_Ref"][str(snr)] = {
                "bit_pct": round(float(np.mean(ka_h == kb_h) * 100.0), 2),
                "exact_pct": round(float(np.mean(np.all(ka_h == kb_h, axis=1)) * 100.0), 2),
            }

            ka_1p, kb_1p, _, _ = run_bch_reconcile_pair(sa1, sb1, 92, 80, 2, 5, H_1P, TOEP_1P)
            summary["kar_sweep_2000_trials"]["V2_1Probe_BCH_Chase"][str(snr)] = {
                "bit_pct": round(float(np.mean(ka_1p == kb_1p) * 100.0), 2),
                "exact_pct": round(float(np.mean(np.all(ka_1p == kb_1p, axis=1)) * 100.0), 2),
            }

            sa_cat = np.concatenate([sa1, sa2], axis=1)
            sb_cat = np.concatenate([sb1, sb2], axis=1)
            ka_2p, kb_2p, _, _ = run_bch_reconcile_pair(sa_cat, sb_cat, 144, 108, 6, 4, H_2P, TOEP_2P)
            summary["kar_sweep_2000_trials"]["V2_2Probe_BCH_Chase"][str(snr)] = {
                "bit_pct": round(float(np.mean(ka_2p == kb_2p) * 100.0), 2),
                "exact_pct": round(float(np.mean(np.all(ka_2p == kb_2p, axis=1)) * 100.0), 2),
            }

            print(
                f"SNR={snr:>2}dB | "
                f"Base={summary['kar_sweep_2000_trials']['Baseline'][str(snr)]['bit_pct']:>5.2f}%/{summary['kar_sweep_2000_trials']['Baseline'][str(snr)]['exact_pct']:>5.2f}% | "
                f"Odd64={summary['kar_sweep_2000_trials']['V2_Odd_ZeroComm_64'][str(snr)]['bit_pct']:>5.2f}%/{summary['kar_sweep_2000_trials']['V2_Odd_ZeroComm_64'][str(snr)]['exact_pct']:>5.2f}% | "
                f"HamRef={summary['kar_sweep_2000_trials']['V2_1Probe_Hamming_Ref'][str(snr)]['bit_pct']:>5.2f}%/{summary['kar_sweep_2000_trials']['V2_1Probe_Hamming_Ref'][str(snr)]['exact_pct']:>6.2f}% | "
                f"1P-BCH={summary['kar_sweep_2000_trials']['V2_1Probe_BCH_Chase'][str(snr)]['bit_pct']:>6.2f}%/{summary['kar_sweep_2000_trials']['V2_1Probe_BCH_Chase'][str(snr)]['exact_pct']:>6.2f}% | "
                f"2P-BCH={summary['kar_sweep_2000_trials']['V2_2Probe_BCH_Chase'][str(snr)]['bit_pct']:>6.2f}%/{summary['kar_sweep_2000_trials']['V2_2Probe_BCH_Chase'][str(snr)]['exact_pct']:>6.2f}%"
            )

    # 2. Diversity & Exact NIST SP 800-22 (10,000 keys @ 12 dB)
    print("\n=== 2. Diversity & Exact NIST SP 800-22 (10,000 keys @ 12 dB) ===")
    torch.manual_seed(42)
    ha10k_1, hb10k_1, _ = CSIKeyGenerator.simulate_csi(10000, 64, snr_db=12.0)
    ha10k_2, hb10k_2, _ = CSIKeyGenerator.simulate_csi(10000, 64, snr_db=12.0)
    with torch.no_grad():
        keys_base_10k = ((kg_base(ha10k_1) > 0).cpu().numpy()).astype(np.uint8)
        keys_odd_10k = ((kg_odd_64(ha10k_1) > 0).cpu().numpy()).astype(np.uint8)
        sa10_1 = kg_odd_128.forward_raw(ha10k_1).numpy()
        sb10_1 = kg_odd_128.forward_raw(hb10k_1).numpy()
        sa10_2 = kg_odd_128.forward_raw(ha10k_2).numpy()
        sb10_2 = kg_odd_128.forward_raw(hb10k_2).numpy()

    _, kb_1p_10k, _, _ = run_bch_reconcile_pair(sa10_1, sb10_1, 92, 80, 2, 5, H_1P, TOEP_1P)
    _, kb_2p_10k, _, _ = run_bch_reconcile_pair(
        np.concatenate([sa10_1, sa10_2], axis=1),
        np.concatenate([sb10_1, sb10_2], axis=1),
        144, 108, 6, 4, H_2P, TOEP_2P,
    )

    for name, arr in [
        ("Baseline", keys_base_10k),
        ("V2_Odd_ZeroComm_64", keys_odd_10k),
        ("V2_1Probe_BCH_Chase", kb_1p_10k),
        ("V2_2Probe_BCH_Chase", kb_2p_10k),
    ]:
        ev = evaluate_binary_keys(arr)
        summary["diversity_and_nist"][name] = ev
        n_res = ev["nist_128k"]
        print(
            f"  {name:22s}: uniq={ev['diversity']['unique_pct']}% | ones={n_res['ones_pct']}% "
            f"| monobit_p={n_res['monobit_p']:.4f} ({n_res['monobit_pass']}) "
            f"| runs_p={n_res['runs_p_exact_nist']:.4f} ({n_res['runs_pass']}) "
            f"| H_min={n_res['min_entropy_total']} (worst={n_res['min_entropy_worst_bit']})"
        )

    # 3. Exp 1.3 Full Public-Channel MLP Attacker (50k train / 10k test @ 12 dB)
    print("\n=== 3. Exp 1.3 MLP Attacker with ALL Public Info (50k train, 10k test) ===")
    torch.manual_seed(42)
    n_tr, n_te = 50000, 10000
    n_tot = n_tr + n_te
    ha_1, hb_1, he_1 = CSIKeyGenerator.simulate_csi(n_tot, 64, snr_db=12.0)
    ha_2, hb_2, he_2 = CSIKeyGenerator.simulate_csi(n_tot, 64, snr_db=12.0)
    eve_csi_1 = torch.cat([he_1.real, he_1.imag], dim=-1)
    eve_csi_2 = torch.cat([he_2.real, he_2.imag], dim=-1)
    with torch.no_grad():
        tgt_base = (kg_base(ha_1) > 0).float()
        tgt_odd = (kg_odd_64(ha_1) > 0).float()
        sa60_1 = kg_odd_128.forward_raw(ha_1).numpy()
        sb60_1 = kg_odd_128.forward_raw(hb_1).numpy()
        sa60_2 = kg_odd_128.forward_raw(ha_2).numpy()
        sb60_2 = kg_odd_128.forward_raw(hb_2).numpy()

    ka_1p_60k, _, syn_1p_60k, mask_1p_60k = run_bch_reconcile_pair(sa60_1, sb60_1, 92, 80, 2, 5, H_1P, TOEP_1P, decode_bob=False)
    ka_2p_60k, _, syn_2p_60k, mask_2p_60k = run_bch_reconcile_pair(
        np.concatenate([sa60_1, sa60_2], axis=1),
        np.concatenate([sb60_1, sb60_2], axis=1),
        144, 108, 6, 4, H_2P, TOEP_2P, decode_bob=False,
    )

    eve_1p_all = torch.cat([eve_csi_1, torch.from_numpy(mask_1p_60k).float(), torch.from_numpy(syn_1p_60k).float()], dim=-1)
    eve_2p_all = torch.cat([eve_csi_1, eve_csi_2, torch.from_numpy(mask_2p_60k).float(), torch.from_numpy(syn_2p_60k).float()], dim=-1)

    summary["attacker_test"]["Baseline"] = run_attacker_test(eve_csi_1[:n_tr], tgt_base[:n_tr], eve_csi_1[n_tr:], tgt_base[n_tr:])
    summary["attacker_test"]["V2_Odd_ZeroComm_64"] = run_attacker_test(eve_csi_1[:n_tr], tgt_odd[:n_tr], eve_csi_1[n_tr:], tgt_odd[n_tr:])
    summary["attacker_test"]["V2_1Probe_BCH_AllPublic"] = run_attacker_test(
        eve_1p_all[:n_tr], torch.from_numpy(ka_1p_60k[:n_tr]).float(), eve_1p_all[n_tr:], torch.from_numpy(ka_1p_60k[n_tr:]).float()
    )
    summary["attacker_test"]["V2_2Probe_BCH_AllPublic"] = run_attacker_test(
        eve_2p_all[:n_tr], torch.from_numpy(ka_2p_60k[:n_tr]).float(), eve_2p_all[n_tr:], torch.from_numpy(ka_2p_60k[n_tr:]).float()
    )
    for k, v in summary["attacker_test"].items():
        print(f"  {k:28s}: acc={v['per_bit_acc_pct']}%, exact={v['exact_match_pct']}%, best_bit={v['best_bit_pct']}%, bits>55%={v['bits_above_55pct']}")

    # 4. Physical Jakes' Doppler Mobility @ 12 dB (fc=2.4 GHz, dt=1 ms)
    print("\n=== 4. Physical Jakes' Doppler Mobility @ 12 dB (fc=2.4 GHz, dt=1 ms) ===")
    torch.manual_seed(42)
    snr_lin = 10 ** (12.0 / 10.0)
    sigma = 1.0 / math.sqrt(2.0 * snr_lin)
    for v_kmh in [0, 3, 15, 30, 60]:
        rho_t, fd = jakes_rho(v_kmh, fc_ghz=2.4, dt_ms=1.0)
        ha_t1 = (torch.randn(2000, 64) + 1j * torch.randn(2000, 64)) / math.sqrt(2.0)
        hb_t1 = rho_t * ha_t1 + math.sqrt(max(0.0, 1.0 - rho_t ** 2)) * ((torch.randn(2000, 64) + 1j * torch.randn(2000, 64)) / math.sqrt(2.0))
        ha_d1 = ha_t1 + sigma * (torch.randn_like(ha_t1.real) + 1j * torch.randn_like(ha_t1.imag))
        hb_d1 = hb_t1 + sigma * (torch.randn_like(hb_t1.real) + 1j * torch.randn_like(hb_t1.imag))

        ha_t2 = (torch.randn(2000, 64) + 1j * torch.randn(2000, 64)) / math.sqrt(2.0)
        hb_t2 = rho_t * ha_t2 + math.sqrt(max(0.0, 1.0 - rho_t ** 2)) * ((torch.randn(2000, 64) + 1j * torch.randn(2000, 64)) / math.sqrt(2.0))
        ha_d2 = ha_t2 + sigma * (torch.randn_like(ha_t2.real) + 1j * torch.randn_like(ha_t2.imag))
        hb_d2 = hb_t2 + sigma * (torch.randn_like(hb_t2.real) + 1j * torch.randn_like(hb_t2.imag))

        with torch.no_grad():
            qa_b = (kg_base(ha_d1) > 0).float(); qb_b = (kg_base(hb_d1) > 0).float()
            qa_o = (kg_odd_64(ha_d1) > 0).float(); qb_o = (kg_odd_64(hb_d1) > 0).float()
            sa_d1 = kg_odd_128.forward_raw(ha_d1).numpy(); sb_d1 = kg_odd_128.forward_raw(hb_d1).numpy()
            sa_d2 = kg_odd_128.forward_raw(ha_d2).numpy(); sb_d2 = kg_odd_128.forward_raw(hb_d2).numpy()

        ka_1d, kb_1d, _, _ = run_bch_reconcile_pair(sa_d1, sb_d1, 92, 80, 2, 5, H_1P, TOEP_1P)
        ka_2d, kb_2d, _, _ = run_bch_reconcile_pair(
            np.concatenate([sa_d1, sa_d2], axis=1),
            np.concatenate([sb_d1, sb_d2], axis=1),
            144, 108, 6, 4, H_2P, TOEP_2P,
        )
        row = {
            "speed_kmh": v_kmh,
            "f_D_hz": round(fd, 2),
            "jakes_rho_t": round(rho_t, 5),
            "Base_bit_pct": round(float((qa_b == qb_b).float().mean().item() * 100.0), 2),
            "V2_Odd64_bit_pct": round(float((qa_o == qb_o).float().mean().item() * 100.0), 2),
            "1P_BCH_bit_pct": round(float(np.mean(ka_1d == kb_1d) * 100.0), 2),
            "1P_BCH_exact_pct": round(float(np.mean(np.all(ka_1d == kb_1d, axis=1)) * 100.0), 2),
            "2P_BCH_bit_pct": round(float(np.mean(ka_2d == kb_2d) * 100.0), 2),
            "2P_BCH_exact_pct": round(float(np.mean(np.all(ka_2d == kb_2d, axis=1)) * 100.0), 2),
        }
        summary["jakes_doppler_12db"][str(v_kmh)] = row
        print(
            f"  v={v_kmh:>2} km/h (rho={rho_t:.4f}): Base={row['Base_bit_pct']}% | Odd64={row['V2_Odd64_bit_pct']}% | "
            f"1P-BCH={row['1P_BCH_bit_pct']}% ({row['1P_BCH_exact_pct']}% ex) | "
            f"2P-BCH={row['2P_BCH_bit_pct']}% ({row['2P_BCH_exact_pct']}% ex)"
        )

    # 5. Correlated-Eve Physical Key Agreement & Reconciliation Avalanche @ 12 dB
    print("\n=== 5. Correlated-Eve Key Agreement vs Spatial Correlation rho_s (12 dB) ===")
    torch.manual_seed(42)
    for rho_s in [0.0, 0.25, 0.50, 0.75, 0.90, 0.99]:
        h_true = (torch.randn(2000, 64) + 1j * torch.randn(2000, 64)) / math.sqrt(2.0)
        h_e_true = rho_s * h_true + math.sqrt(1.0 - rho_s ** 2) * ((torch.randn(2000, 64) + 1j * torch.randn(2000, 64)) / math.sqrt(2.0))
        ha_c = h_true + sigma * (torch.randn_like(h_true.real) + 1j * torch.randn_like(h_true.imag))
        hb_c = h_true + sigma * (torch.randn_like(h_true.real) + 1j * torch.randn_like(h_true.imag))
        he_c = h_e_true + sigma * (torch.randn_like(h_e_true.real) + 1j * torch.randn_like(h_e_true.imag))

        with torch.no_grad():
            qa_b = (kg_base(ha_c) > 0).float(); qe_b = (kg_base(he_c) > 0).float()
            qa_o = (kg_odd_64(ha_c) > 0).float(); qe_o = (kg_odd_64(he_c) > 0).float()
            sa_e = kg_odd_128.forward_raw(ha_c).numpy()
            sb_e = kg_odd_128.forward_raw(hb_c).numpy()
            se_e = kg_odd_128.forward_raw(he_c).numpy()

        # Alice & Bob run 1P-BCH normally; Eve intercepts public chosen mask + Alice syndrome and runs BCH+Chase+Toeplitz on he_c!
        ka_e, _, syn_a_e, mask_e = run_bch_reconcile_pair(sa_e, sb_e, 92, 80, 2, 5, H_1P, TOEP_1P, decode_bob=False)
        ke_rec = np.zeros_like(ka_e)
        for i in range(2000):
            chosen = np.flatnonzero(mask_e[i])
            sel_eve = (se_e[i, chosen] > 0).astype(np.uint8)
            syn_eve = (H_1P @ sel_eve) & 1
            rec_e = chase_decode_single(sel_eve, se_e[i, chosen], syn_a_e[i] ^ syn_eve, H_1P, 2, 5)
            ke_rec[i] = (rec_e @ TOEP_1P.T) & 1

        row = {
            "Base_eve_bit_pct": round(float((qa_b == qe_b).float().mean().item() * 100.0), 2),
            "V2_Odd64_eve_bit_pct": round(float((qa_o == qe_o).float().mean().item() * 100.0), 2),
            "1P_BCH_Toep_eve_bit_pct": round(float(np.mean(ka_e == ke_rec) * 100.0), 2),
            "1P_BCH_Toep_eve_exact_pct": round(float(np.mean(np.all(ka_e == ke_rec, axis=1)) * 100.0), 2),
        }
        summary["correlated_eve_12db"][str(rho_s)] = row
        print(
            f"  rho_s={rho_s:.2f}: Base={row['Base_eve_bit_pct']}% | Odd64={row['V2_Odd64_eve_bit_pct']}% | "
            f"1P-BCH+Toep Eve={row['1P_BCH_Toep_eve_bit_pct']}% (exact={row['1P_BCH_Toep_eve_exact_pct']}%)"
        )

    out_path = os.path.join(results_dir, "csi_keygen_v2_refined_results.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"\n[Done] Saved -> {out_path}")


if __name__ == "__main__":
    main()
