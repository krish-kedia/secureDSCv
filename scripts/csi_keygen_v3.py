"""
V3 Stage 1: Correlated Multipath CSI Key Generation, Classical Baselines,
            Expanded-Margin BCH-LHL, and Full NIST SP 800-22 Validation
===========================================================================
Addresses key review requirements:
  1. Adds a physically correlated Toeplitz Rayleigh CSI model (R_ij = rho_corr^|i-j|,
     default rho_corr=0.80) alongside the i.i.d. CN(0, I) channel (explicitly verifying
     Borell's bound 1 - arccos(rho)/pi on i.i.d. inputs).
  2. Benchmarks learned CSIKeyGeneratorV2Odd against parameter-free classical baselines:
       - RawSign: coordinate-wise sign(Re(h)), sign(Im(h))
       - OrthonormalPCA (KLT): orthogonal eigenbasis projection -> sign()
       - WhitenedPCA: Mahalanobis whitening (R^{-1/2} h) -> sign()
  3. Adds expanded Leftover Hash Lemma (LHL) mode (`3P-BCH-LHL`): concatenates two
     shortened BCH(108, 66, t=6) blocks (216 selected coordinates -> 84 parity syndromes
     -> fresh per-session random 64x216 Toeplitz hash -> 64-bit key). The 132-bit budget is an
     upper bound for independent raw bits; correlated CSI has less.
  4. Implements an extended pure-NumPy/SciPy NIST SP 800-22 battery evaluated over
     multiple independent bitstreams (e.g., 20 x 100,000 bits = 2M bits) reporting
     exact pass proportions alongside classical single-stream diagnostics.

Run standalone / Kaggle GPU or CPU (--self_test runs pure-NumPy checks without PyTorch):
    python scripts/csi_keygen_v3.py
    python scripts/csi_keygen_v3.py --self_test
"""

import argparse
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

try:
    import torch
    import torch.nn as nn
    import torch.optim as optim
    HAS_TORCH = True
except ImportError:
    torch = None
    nn = None
    optim = None
    HAS_TORCH = False

# Reuse verified BCH / Chase-2 / Toeplitz primitives cleanly from Step 1
# Pure-NumPy pieces work even if PyTorch is absent during local verification.
try:
    from scripts.refine_csi_keygen import (
        CSIKeyGeneratorV2Odd,
        H_1P,
        H_2P,
        build_bch127_H,
        chase_decode_single,
        run_bch_reconcile_pair,
    )
    from scripts.tune_csi_keygen import build_toeplitz_matrix, evaluate_binary_keys, jakes_rho, run_attacker_test
except ImportError:
    if HAS_TORCH:
        raise  # a missing project file must fail here, not later as "NoneType is not callable"
    CSIKeyGeneratorV2Odd = None
    H_1P = H_2P = build_bch127_H = chase_decode_single = run_bch_reconcile_pair = None
    build_toeplitz_matrix = evaluate_binary_keys = jakes_rho = run_attacker_test = None


# ---------------------------------------------------------------------------
# 1. Correlated & i.i.d. Complex Channel Simulators (NumPy + PyTorch)
# ---------------------------------------------------------------------------
_CHOL_CACHE_NP = {}
_CHOL_CACHE_TORCH = {}


def get_toeplitz_cov_cholesky_np(dim: int = 64, rho_corr: float = 0.80):
    """Returns (R, L, R_inv_sqrt, eigvecs_desc) for exponential covariance R_ij = rho^|i-j|."""
    key = (int(dim), round(float(rho_corr), 6))
    if key in _CHOL_CACHE_NP:
        return _CHOL_CACHE_NP[key]

    idx = np.arange(dim, dtype=np.float64)
    if rho_corr <= 0.0:
        R = np.eye(dim, dtype=np.float64)
        L = np.eye(dim, dtype=np.float64)
        R_inv_sqrt = np.eye(dim, dtype=np.float64)
        eigvecs = np.eye(dim, dtype=np.float64)
    else:
        R = (float(rho_corr) ** np.abs(idx[:, None] - idx[None, :])).astype(np.float64)
        L = np.linalg.cholesky(R)
        vals, vecs = np.linalg.eigh(R)
        order = np.argsort(-vals)
        vals = np.maximum(vals[order], 1e-12)
        vecs = vecs[:, order]
        R_inv_sqrt = (vecs / np.sqrt(vals)[None, :]) @ vecs.T
        eigvecs = vecs

    _CHOL_CACHE_NP[key] = (R, L, R_inv_sqrt, eigvecs)
    return R, L, R_inv_sqrt, eigvecs


def simulate_csi_np(
    batch_size: int,
    csi_dim: int = 64,
    snr_db: float = 12.0,
    rho_corr: float = 0.80,
    rho_spatial_eve: float = 0.0,
    rng=None,
):
    """
    Generate correlated or i.i.d. reciprocal Rayleigh CSI estimates:
        h_true ~ CN(0, R), where R_ij = rho_corr^|i-j| (I if rho_corr == 0)
        h_A = h_true + n_A, h_B = h_true + n_B, n_A, n_B ~ CN(0, sigma^2 I)
    with sigma^2 = 10^(-snr_db/10) calibrated identically to CSIKeyGenerator.simulate_csi.
    """
    if rng is None:
        rng = np.random.default_rng()
    snr_lin = 10.0 ** (float(snr_db) / 10.0)
    sigma = 1.0 / math.sqrt(2.0 * snr_lin)
    _, L, _, _ = get_toeplitz_cov_cholesky_np(csi_dim, rho_corr)

    z = (rng.standard_normal((batch_size, csi_dim)) + 1j * rng.standard_normal((batch_size, csi_dim))) / math.sqrt(2.0)
    h_true = z @ L.T

    na = sigma * (rng.standard_normal((batch_size, csi_dim)) + 1j * rng.standard_normal((batch_size, csi_dim)))
    nb = sigma * (rng.standard_normal((batch_size, csi_dim)) + 1j * rng.standard_normal((batch_size, csi_dim)))
    h_a = (h_true + na).astype(np.complex64)
    h_b = (h_true + nb).astype(np.complex64)

    ze = (rng.standard_normal((batch_size, csi_dim)) + 1j * rng.standard_normal((batch_size, csi_dim))) / math.sqrt(2.0)
    he_indep = ze @ L.T
    if rho_spatial_eve > 0.0:
        he_true = float(rho_spatial_eve) * h_true + math.sqrt(max(0.0, 1.0 - float(rho_spatial_eve) ** 2)) * he_indep
    else:
        he_true = he_indep
    ne = sigma * (rng.standard_normal((batch_size, csi_dim)) + 1j * rng.standard_normal((batch_size, csi_dim)))
    h_e = (he_true + ne).astype(np.complex64)
    return h_a, h_b, h_e


def simulate_csi_torch(
    batch_size: int,
    csi_dim: int = 64,
    snr_db: float = 12.0,
    rho_corr: float = 0.80,
    device="cpu",
    rho_spatial_eve: float = 0.0,
):
    """PyTorch GPU/CPU equivalent of simulate_csi_np with cached Cholesky factor."""
    dev_str = str(device)
    key = (int(csi_dim), round(float(rho_corr), 6), dev_str)
    if key not in _CHOL_CACHE_TORCH:
        _, L_np, _, _ = get_toeplitz_cov_cholesky_np(csi_dim, rho_corr)
        _CHOL_CACHE_TORCH[key] = torch.from_numpy(L_np.astype(np.float32)).to(device)
    L_t = _CHOL_CACHE_TORCH[key]

    snr_lin = 10.0 ** (float(snr_db) / 10.0)
    sigma = 1.0 / math.sqrt(2.0 * snr_lin)

    zr = torch.randn(batch_size, csi_dim, device=device)
    zi = torch.randn(batch_size, csi_dim, device=device)
    if rho_corr > 0.0:
        hr = zr @ L_t.T / math.sqrt(2.0)
        hi = zi @ L_t.T / math.sqrt(2.0)
    else:
        hr = zr / math.sqrt(2.0)
        hi = zi / math.sqrt(2.0)
    h_true = torch.complex(hr, hi)

    h_a = h_true + torch.complex(sigma * torch.randn_like(hr), sigma * torch.randn_like(hi))
    h_b = h_true + torch.complex(sigma * torch.randn_like(hr), sigma * torch.randn_like(hi))

    zer = torch.randn(batch_size, csi_dim, device=device)
    zei = torch.randn(batch_size, csi_dim, device=device)
    if rho_corr > 0.0:
        her = zer @ L_t.T / math.sqrt(2.0)
        hei = zei @ L_t.T / math.sqrt(2.0)
    else:
        her = zer / math.sqrt(2.0)
        hei = zei / math.sqrt(2.0)
    h_e_ind = torch.complex(her, hei)
    if rho_spatial_eve > 0.0:
        h_e_true = float(rho_spatial_eve) * h_true + math.sqrt(max(0.0, 1.0 - float(rho_spatial_eve) ** 2)) * h_e_ind
    else:
        h_e_true = h_e_ind
    h_e = h_e_true + torch.complex(sigma * torch.randn_like(hr), sigma * torch.randn_like(hi))
    return h_a, h_b, h_e


def borell_gaussian_sign_agreement(snr_db: float) -> float:
    """Analytical agreement 1 - arccos(rho)/pi for balanced 1-bit sign quantizer on i.i.d. CN(0,I)."""
    rho = 1.0 / (1.0 + 10.0 ** (-float(snr_db) / 10.0))
    return (1.0 - math.acos(max(-1.0, min(1.0, rho))) / math.pi) * 100.0


# ---------------------------------------------------------------------------
# 2. Parameter-Free Classical Quantizer Baselines
# ---------------------------------------------------------------------------
def _complex_to_ri(h_complex: np.ndarray) -> np.ndarray:
    return np.concatenate([h_complex.real, h_complex.imag], axis=-1).astype(np.float32)


def classical_raw_sign(h_complex: np.ndarray, key_dim: int = 64) -> np.ndarray:
    """Plain coordinate sign(Re/Im). Uses first key_dim real/imag dims (returns {0,1} uint8)."""
    ri = _complex_to_ri(h_complex)[:, :key_dim]
    return (ri >= 0.0).astype(np.uint8)


def classical_orthonormal_pca(h_complex: np.ndarray, rho_corr: float = 0.80, key_dim: int = 64) -> np.ndarray:
    """
    Exact unitary KLT (PCA eigenvectors of R) without eigenvalue inverse scaling:
    preserves noise variance equally across modes, takes top key_dim highest-SNR modes.
    """
    csi_dim = h_complex.shape[1]
    _, _, _, eigvecs = get_toeplitz_cov_cholesky_np(csi_dim, rho_corr)
    klt_r = h_complex.real @ eigvecs
    klt_i = h_complex.imag @ eigvecs
    # Interleave highest-SNR real and imaginary principal coordinates
    half = key_dim // 2
    if key_dim <= csi_dim:
        feats = np.concatenate([klt_r[:, :half], klt_i[:, : (key_dim - half)]], axis=-1)
    else:
        feats = np.concatenate([klt_r, klt_i], axis=-1)[:, :key_dim]
    return (feats >= 0.0).astype(np.uint8)


def classical_whitened_pca(h_complex: np.ndarray, rho_corr: float = 0.80, key_dim: int = 64) -> np.ndarray:
    """
    Mahalanobis whitening R^{-1/2} h before sign(): decorrelates all coordinates cleanly,
    trading off bit agreement due to noise amplification on smaller eigenvalues.
    """
    csi_dim = h_complex.shape[1]
    _, _, R_inv_sqrt, _ = get_toeplitz_cov_cholesky_np(csi_dim, rho_corr)
    wr = h_complex.real @ R_inv_sqrt.T
    wi = h_complex.imag @ R_inv_sqrt.T
    half = key_dim // 2
    if key_dim <= csi_dim:
        feats = np.concatenate([wr[:, :half], wi[:, : (key_dim - half)]], axis=-1)
    else:
        feats = np.concatenate([wr, wi], axis=-1)[:, :key_dim]
    return (feats >= 0.0).astype(np.uint8)


# ---------------------------------------------------------------------------
# 3. Per-Session Universal Toeplitz + Expanded 3-Probe BCH-LHL Reconciliation
# ---------------------------------------------------------------------------
def build_random_toeplitz_bits(out_bits: int, in_bits: int, rng) -> np.ndarray:
    """Draw a fresh per-session random binary Toeplitz matrix (out_bits x in_bits)."""
    first_col = rng.integers(0, 2, size=out_bits, dtype=np.uint8)
    first_row = rng.integers(0, 2, size=in_bits, dtype=np.uint8)
    first_row[0] = first_col[0]
    r_idx = np.arange(out_bits)[:, None]
    c_idx = np.arange(in_bits)[None, :]
    diff = c_idx - r_idx
    mat = np.where(diff >= 0, first_row[np.maximum(diff, 0)], first_col[np.maximum(-diff, 0)])
    return mat.astype(np.uint8)


def run_bch_reconcile_per_session(
    sa: np.ndarray,
    sb: np.ndarray,
    ka_top: int,
    n_keep: int,
    t: int,
    L_chase: int,
    H: np.ndarray,
    seed: int = 42,
    out_bits: int = 64,
    decode_bob: bool = True,
    fixed_hash: bool = False,
):
    """Single-block guard-band BCH(127) + Chase-2 + fresh per-session random Toeplitz matrix."""
    # prepare_alice_selection & chase_decode_single are reused cleanly
    from scripts.refine_csi_keygen import prepare_alice_selection

    sel_a, sel_b, sb_conf, syn_a, pub_mask = prepare_alice_selection(sa, sb, ka_top, n_keep, H)
    n = sa.shape[0]
    rng = np.random.default_rng(seed)

    ka = np.zeros((n, out_bits), dtype=np.uint8)
    kb = np.zeros((n, out_bits), dtype=np.uint8) if decode_bob else None
    syn_diff = (syn_a ^ ((sel_b @ H.T) & 1)) if decode_bob else None

    for i in range(n):
        if i == 0 or not fixed_hash:
            t_mat = build_random_toeplitz_bits(out_bits, n_keep, rng)
        ka[i] = (sel_a[i] @ t_mat.T) & 1
        if decode_bob:
            rec_b = chase_decode_single(sel_b[i], sb_conf[i], syn_diff[i], H, t, L_chase)
            kb[i] = (rec_b @ t_mat.T) & 1

    return ka, kb, syn_a, pub_mask


def run_3p_bch_lhl_reconcile(
    sa_3probe: np.ndarray,
    sb_3probe: np.ndarray,
    H_block: np.ndarray = None,
    t: int = 6,
    L_chase: int = 4,
    seed: int = 42,
    decode_bob: bool = True,
    fixed_hash: bool = False,
):
    """
    Expanded-margin LHL mode (`3P-BCH-LHL`):
      - Concatenates 3 CSI probes -> 384 soft coordinates.
      - Uses two independent shortened BCH(108, 66, t=6) blocks over 216 guard-band-selected
        coordinates (Alice top-288 -> Bob best-216, interleaved into 2x108 blocks):
          * Total reconciled bits: n_rec = 216
          * Total syndrome leakage: r_syn = 2 * 42 = 84 bits
          * 216 - 84 = 132 is an UPPER bound reached only if all 216 raw bits are independent.
            With rho_corr=0.80 they are not (see raw_entropy_upper_bound_bits), so do not quote
            132 bits or a 68-bit LHL slack for correlated CSI.
          * Per-session random Toeplitz(64, 216) -> 64-bit final key

    fixed_hash=True reuses one public Toeplitz matrix for every key. Statistical tests must use
    it: a fresh random matrix per key makes even a constant (zero-entropy) source look random.
    """
    from scripts.refine_csi_keygen import prepare_alice_selection

    if H_block is None:
        H_block = build_bch127_H(t=t, n=108)

    sel_a, sel_b, sb_conf, _, pub_mask = prepare_alice_selection(sa_3probe, sb_3probe, 288, 216, np.zeros((1, 216), dtype=np.uint8))
    # Split interleaved coordinates into 2 independent 108-bit blocks so spatial bursts distribute evenly
    blk_a0, blk_a1 = sel_a[:, 0::2], sel_a[:, 1::2]
    blk_b0, blk_b1 = sel_b[:, 0::2], sel_b[:, 1::2]
    conf_0, conf_1 = sb_conf[:, 0::2], sb_conf[:, 1::2]

    syn_a0 = (blk_a0 @ H_block.T) & 1
    syn_a1 = (blk_a1 @ H_block.T) & 1
    syn_all = np.concatenate([syn_a0, syn_a1], axis=1)

    n = sa_3probe.shape[0]
    rng = np.random.default_rng(seed)
    ka = np.zeros((n, 64), dtype=np.uint8)
    kb = np.zeros((n, 64), dtype=np.uint8) if decode_bob else None

    if decode_bob:
        syn_diff0 = syn_a0 ^ ((blk_b0 @ H_block.T) & 1)
        syn_diff1 = syn_a1 ^ ((blk_b1 @ H_block.T) & 1)

    for i in range(n):
        vec_a = np.concatenate([blk_a0[i], blk_a1[i]])
        if i == 0 or not fixed_hash:
            t_mat = build_random_toeplitz_bits(64, 216, rng)
        ka[i] = (vec_a @ t_mat.T) & 1
        if decode_bob:
            r0 = chase_decode_single(blk_b0[i], conf_0[i], syn_diff0[i], H_block, t, L_chase)
            r1 = chase_decode_single(blk_b1[i], conf_1[i], syn_diff1[i], H_block, t, L_chase)
            vec_b = np.concatenate([r0, r1])
            kb[i] = (vec_b @ t_mat.T) & 1

    return ka, kb, syn_all, pub_mask


# ---------------------------------------------------------------------------
# 4. Extended Pure-NumPy/SciPy NIST SP 800-22 Statistical Test Battery
# ---------------------------------------------------------------------------
def _nist_monobit(bits: np.ndarray) -> float:
    n = len(bits)
    s_obs = abs(int(np.sum(bits)) * 2 - n) / math.sqrt(n)
    return float(math.erfc(s_obs / math.sqrt(2.0)))


def _nist_block_frequency(bits: np.ndarray, M: int = 128) -> float:
    n = len(bits)
    N = n // M
    if N == 0:
        return 0.0
    blocks = bits[: N * M].reshape(N, M)
    pi = np.mean(blocks, axis=1)
    chi2 = float(4.0 * M * np.sum((pi - 0.5) ** 2))
    return float(scipy.special.gammaincc(N / 2.0, chi2 / 2.0))


def _nist_runs(bits: np.ndarray) -> float:
    n = len(bits)
    pi = float(np.mean(bits))
    if abs(pi - 0.5) >= 2.0 / math.sqrt(n):
        return 0.0
    v_obs = 1 + int(np.sum(bits[1:] != bits[:-1]))
    denom = 2.0 * math.sqrt(2.0 * n) * pi * (1.0 - pi)
    return float(math.erfc(abs(v_obs - 2.0 * n * pi * (1.0 - pi)) / denom))


def _nist_longest_run_ones(bits: np.ndarray) -> float:
    """NIST SP 800-22 Section 2.4 for n >= 6272 (M=10000, K=6)."""
    M = 10000
    n = len(bits)
    N = n // M
    if N == 0:
        return 0.0
    pi_probs = [0.0882, 0.2092, 0.2483, 0.1933, 0.1208, 0.0675, 0.0727]
    nu = [0] * 7
    blocks = bits[: N * M].reshape(N, M)
    for row in blocks:
        # Run length of consecutive ones via sentinel split
        padded = np.concatenate(([0], row, [0]))
        diff = np.diff(padded)
        starts = np.flatnonzero(diff == 1)
        ends = np.flatnonzero(diff == -1)
        longest = int(np.max(ends - starts)) if len(starts) > 0 else 0
        if longest <= 10:
            nu[0] += 1
        elif longest >= 16:
            nu[6] += 1
        else:
            nu[longest - 10] += 1
    chi2 = sum(((nu[i] - N * pi_probs[i]) ** 2) / (N * pi_probs[i]) for i in range(7))
    return float(scipy.special.gammaincc(3.0, chi2 / 2.0))


def _gf2_rank(mat: np.ndarray) -> int:
    """Exact rank over GF(2) for small 32x32 uint8 matrix using Python 32-bit int bitmasks."""
    rows = []
    for r in range(mat.shape[0]):
        v = 0
        for c, bit in enumerate(mat[r]):
            if bit:
                v |= 1 << c
        if v:
            rows.append(v)
    rank = 0
    while rows:
        pivot = rows.pop()
        lsb_pos = (pivot & -pivot).bit_length() - 1
        rank += 1
        rows = [x ^ pivot if (x >> lsb_pos) & 1 else x for x in rows if (x ^ pivot if (x >> lsb_pos) & 1 else x) != 0]
    return rank


def _nist_binary_matrix_rank(bits: np.ndarray) -> float:
    """NIST SP 800-22 Section 2.5 (M=Q=32)."""
    n = len(bits)
    N = n // 1024
    if N == 0:
        return 0.0
    f32 = f31 = 0
    mats = bits[: N * 1024].reshape(N, 32, 32)
    for i in range(N):
        rk = _gf2_rank(mats[i])
        if rk == 32:
            f32 += 1
        elif rk == 31:
            f31 += 1
    f_rem = N - f32 - f31
    p32, p31, p30 = 0.2888, 0.5776, 0.1336
    chi2 = ((f32 - N * p32) ** 2) / (N * p32) + ((f31 - N * p31) ** 2) / (N * p31) + ((f_rem - N * p30) ** 2) / (N * p30)
    return float(math.exp(-chi2 / 2.0))


def _nist_spectral_dft(bits: np.ndarray) -> float:
    """NIST SP 800-22 Section 2.6 DFT Spectral test."""
    n = len(bits)
    x = 2.0 * bits.astype(np.float64) - 1.0
    s = np.fft.fft(x)[: n // 2]
    mags = np.abs(s)
    T = math.sqrt(math.log(1.0 / 0.05) * n)
    N0 = 0.95 * (n / 2.0)
    N1 = int(np.sum(mags < T))
    d = (N1 - N0) / math.sqrt(n * 0.95 * 0.05 / 4.0)
    return float(math.erfc(abs(d) / math.sqrt(2.0)))


def _nist_cumsum(bits: np.ndarray, mode: int = 0) -> float:
    """NIST SP 800-22 Section 2.13 Cumulative Sums (mode 0=forward, 1=reverse)."""
    n = len(bits)
    x = 2 * bits.astype(np.int32) - 1
    if mode == 1:
        x = x[::-1]
    z = int(np.max(np.abs(np.cumsum(x))))
    if z == 0:
        return 1.0
    k_lo1 = int(math.floor((-n / z + 1) / 4.0))
    k_hi1 = int(math.floor((n / z - 1) / 4.0))
    s1 = sum(
        0.5 * (math.erfc(-(4 * k + 1) * z / math.sqrt(2 * n)) - math.erfc(-(4 * k - 1) * z / math.sqrt(2 * n)))
        for k in range(k_lo1, k_hi1 + 1)
    )
    k_lo2 = int(math.floor((-n / z - 3) / 4.0))
    k_hi2 = int(math.floor((n / z - 1) / 4.0))
    s2 = sum(
        0.5 * (math.erfc(-(4 * k + 3) * z / math.sqrt(2 * n)) - math.erfc(-(4 * k + 1) * z / math.sqrt(2 * n)))
        for k in range(k_lo2, k_hi2 + 1)
    )
    return float(max(0.0, min(1.0, 1.0 - s1 + s2)))


def _nist_non_overlapping_template(bits: np.ndarray, m: int = 9, N_blocks: int = 8) -> float:
    """NIST SP 800-22 Section 2.7 non-overlapping template B=000...001."""
    n = len(bits)
    M = n // N_blocks
    if M < m:
        return 0.0
    tmpl = np.zeros(m, dtype=np.uint8)
    tmpl[-1] = 1
    mu = (M - m + 1) / (2.0 ** m)
    var = M * ((1.0 / (2.0 ** m)) - ((2.0 * m - 1.0) / (2.0 ** (2 * m))))
    blocks = bits[: N_blocks * M].reshape(N_blocks, M)
    W = np.zeros(N_blocks, dtype=np.float64)
    for b_idx in range(N_blocks):
        row = blocks[b_idx]
        pos = 0
        cnt = 0
        while pos <= M - m:
            if np.array_equal(row[pos : pos + m], tmpl):
                cnt += 1
                pos += m
            else:
                pos += 1
        W[b_idx] = cnt
    chi2 = float(np.sum(((W - mu) ** 2) / var))
    return float(scipy.special.gammaincc(N_blocks / 2.0, chi2 / 2.0))


def _nist_serial_and_approx_entropy(bits: np.ndarray, m: int = 8):
    """
    NIST SP 800-22 Sections 2.11 & 2.12 (Serial + Approximate Entropy) using fast
    circular-bit integer encoding in NumPy.
    Returns (serial_p1, serial_p2, approx_entropy_p).
    """
    n = len(bits)

    def _psi2(k: int) -> float:
        if k <= 0:
            return 0.0
        aug = np.concatenate([bits, bits[: k - 1]])
        vals = np.zeros(n, dtype=np.int32)
        for j in range(k):
            vals = (vals << 1) | aug[j : j + n].astype(np.int32)
        counts = np.bincount(vals, minlength=1 << k).astype(np.float64)
        return float((2.0 ** k) / n * np.sum(counts ** 2) - n)

    psi_m = _psi2(m)
    psi_m1 = _psi2(m - 1)
    psi_m2 = _psi2(m - 2)
    del1 = psi_m - psi_m1
    del2 = psi_m - 2.0 * psi_m1 + psi_m2
    p_ser1 = float(scipy.special.gammaincc(2.0 ** (m - 2), max(0.0, del1) / 2.0))
    p_ser2 = float(scipy.special.gammaincc(2.0 ** (m - 3), max(0.0, del2) / 2.0))

    # Approximate Entropy (NIST Section 2.12)
    def _phi(k: int) -> float:
        aug = np.concatenate([bits, bits[: k - 1]])
        vals = np.zeros(n, dtype=np.int32)
        for j in range(k):
            vals = (vals << 1) | aug[j : j + n].astype(np.int32)
        counts = np.bincount(vals, minlength=1 << k).astype(np.float64)
        probs = counts[counts > 0] / float(n)
        return float(np.sum(probs * np.log(probs)))

    apen = _phi(m) - _phi(m + 1)
    chi2_ap = max(0.0, 2.0 * n * (math.log(2.0) - apen))
    p_apen = float(scipy.special.gammaincc(2.0 ** (m - 1), chi2_ap / 2.0))
    return p_ser1, p_ser2, p_apen


def _nist_linear_complexity(bits: np.ndarray, M: int = 500) -> float:
    """NIST SP 800-22 Section 2.10 using fast O(M^2) word/int-based Berlekamp-Massey."""
    n = len(bits)
    N = n // M
    if N == 0:
        return 0.0
    mu = M / 2.0 + (9.0 + (-1.0) ** (M + 1)) / 36.0 - (M / 3.0 + 2.0 / 9.0) / (2.0 ** M)
    pi_probs = [0.010417, 0.03125, 0.125, 0.50, 0.25, 0.0625, 0.020833]
    nu = [0] * 7
    blocks = bits[: N * M].reshape(N, M)
    # Clean exact GF(2) bit-reversed Berlekamp-Massey over M=500 bits
    for row in blocks:
        s = row.tolist()
        c_bits = 1
        b_bits = 1
        L = 0
        m = -1
        rev_s = 0  # LSB = s[i], bit j = s[i-j]
        for i, bit in enumerate(s):
            rev_s = (rev_s << 1) | bit
            # inner product of c_bits[0..L] and rev_s[0..L]
            masked = (c_bits & rev_s) & ((1 << (L + 1)) - 1)
            d = masked.bit_count() & 1 if hasattr(int, "bit_count") else bin(masked).count("1") & 1
            if d:
                t_bits = c_bits
                c_bits ^= b_bits << (i - m)
                if 2 * L <= i:
                    L = i + 1 - L
                    b_bits = t_bits
                    m = i
        T = ((-1) ** M) * (L - mu) + 2.0 / 9.0
        if T <= -2.5:
            nu[0] += 1
        elif T <= -1.5:
            nu[1] += 1
        elif T <= -0.5:
            nu[2] += 1
        elif T <= 0.5:
            nu[3] += 1
        elif T <= 1.5:
            nu[4] += 1
        elif T <= 2.5:
            nu[5] += 1
        else:
            nu[6] += 1
    chi2 = sum(((nu[i] - N * pi_probs[i]) ** 2) / (N * pi_probs[i]) for i in range(7))
    return float(scipy.special.gammaincc(3.0, chi2 / 2.0))


def run_full_nist_suite(keys_bin: np.ndarray, n_sequences: int = 20, bits_per_seq: int = 100000):
    """
    Evaluates up to `n_sequences` independent `bits_per_seq`-bit sequences using 11 NIST
    SP 800-22 test statistics (13 distinct p-values per sequence) and reports exact
    NIST pass proportions + median p-values.
    """
    flat = keys_bin.reshape(-1).astype(np.uint8)
    avail = min(n_sequences, len(flat) // bits_per_seq)
    if avail < 1:
        raise ValueError(f"Need at least {bits_per_seq} bits; got {len(flat)}")

    test_names = [
        "monobit",
        "block_freq",
        "cumsum_fwd",
        "cumsum_rev",
        "runs",
        "longest_run",
        "matrix_rank",
        "spectral_dft",
        "non_overlap_tmpl",
        "serial_1",
        "serial_2",
        "approx_entropy",
        "linear_complexity",
    ]
    pvals = {k: [] for k in test_names}

    for seq_i in range(avail):
        seg = flat[seq_i * bits_per_seq : (seq_i + 1) * bits_per_seq]
        pvals["monobit"].append(_nist_monobit(seg))
        pvals["block_freq"].append(_nist_block_frequency(seg, M=128))
        pvals["cumsum_fwd"].append(_nist_cumsum(seg, mode=0))
        pvals["cumsum_rev"].append(_nist_cumsum(seg, mode=1))
        pvals["runs"].append(_nist_runs(seg))
        pvals["longest_run"].append(_nist_longest_run_ones(seg))
        pvals["matrix_rank"].append(_nist_binary_matrix_rank(seg))
        pvals["spectral_dft"].append(_nist_spectral_dft(seg))
        pvals["non_overlap_tmpl"].append(_nist_non_overlapping_template(seg, m=9, N_blocks=8))
        s1, s2, ap = _nist_serial_and_approx_entropy(seg, m=8)
        pvals["serial_1"].append(s1)
        pvals["serial_2"].append(s2)
        pvals["approx_entropy"].append(ap)
        pvals["linear_complexity"].append(_nist_linear_complexity(seg, M=500))

    # NIST pass threshold proportion (SP 800-22 Sec 4.2.1 with alpha=0.01):
    # p_hat = 0.99, min_pass = ceil(avail * (0.99 - 3 * sqrt(0.99*0.01/avail)))
    alpha = 0.01
    min_prop = 0.99 - 3.0 * math.sqrt(0.99 * 0.01 / avail)
    min_passes = max(1, int(math.floor(min_prop * avail)))

    summary = {}
    tests_passed = 0
    for name in test_names:
        arr = np.array(pvals[name], dtype=np.float64)
        n_pass = int(np.sum(arr >= alpha))
        passed = bool(n_pass >= min_passes)
        if passed:
            tests_passed += 1
        summary[name] = {
            "pass_count": n_pass,
            "total_seq": avail,
            "min_required": min_passes,
            "median_p": round(float(np.median(arr)), 4),
            "min_p": round(float(np.min(arr)), 4),
            "pass": passed,
        }

    # Joint min-entropy check across byte-level & bit-level blocks
    n_bytes = min(10000, len(flat) // 8)
    byte_vals = np.packbits(flat[: n_bytes * 8].reshape(n_bytes, 8), axis=1).reshape(-1)
    byte_probs = np.bincount(byte_vals, minlength=256).astype(np.float64) / n_bytes
    joint_8bit_min_ent = float(-math.log2(max(float(np.max(byte_probs)), 1e-12)))

    return {
        "n_sequences": avail,
        "bits_per_sequence": bits_per_seq,
        "total_bits_tested": avail * bits_per_seq,
        "tests_passed": tests_passed,
        "total_tests": len(test_names),
        "joint_8bit_byte_min_entropy": round(joint_8bit_min_ent, 4),
        "tests": summary,
    }


# ---------------------------------------------------------------------------
# 5. Train & Benchmark Correlated vs i.i.d. Key Generators
# ---------------------------------------------------------------------------
def train_odd_kg_channel(key_dim=64, rho_corr=0.80, n_steps=1400, batch_size=512, lr=2e-3, seed=42, device="cpu"):
    torch.manual_seed(seed)
    kg = CSIKeyGeneratorV2Odd(csi_dim=64, hidden_dim=256, key_dim=key_dim, quantize=True).to(device)
    opt = optim.Adam(kg.parameters(), lr=lr)
    sched = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_steps)
    snrs = [6.0, 9.0, 12.0, 15.0]
    kg.train()
    for step in range(1, n_steps + 1):
        snr = snrs[step % len(snrs)]
        ha, hb, _ = simulate_csi_torch(batch_size, csi_dim=64, snr_db=snr, rho_corr=rho_corr, device=device)
        opt.zero_grad()
        loss = CSIKeyGeneratorV2Odd.loss_fn(kg.forward_raw(ha), kg.forward_raw(hb))
        loss.backward()
        opt.step()
        sched.step()
    kg.eval()
    return kg


def raw_entropy_upper_bound_bits(kg, rho_corr: float, snr_db: float = 12.0, n: int = 120000, steps: int = 1500, device="cpu") -> float:
    """
    Upper bound (bits) on the Shannon entropy of one probe's raw key bits, from the held-out
    code length of a linear autoregressive predictor. True min-entropy can only be lower.
    """
    torch.manual_seed(7)
    with torch.no_grad():
        h, _, _ = simulate_csi_torch(n, 64, snr_db, rho_corr=rho_corr, device=device)
        x = (kg(h) > 0).float() * 2.0 - 1.0
    d, n_fit = x.size(1), int(0.8 * n)
    causal = torch.tril(torch.ones(d, d, device=device), -1)
    w = torch.zeros(d, d, device=device, requires_grad=True)
    opt = optim.Adam([w], lr=0.01)

    def code_len(b):
        return nn.functional.softplus(-(b @ (w * causal).T) * b).sum(1).mean() / math.log(2.0)

    for _ in range(steps):
        loss = code_len(x[torch.randint(0, n_fit, (2048,), device=device)])
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        return round(min(float(d), float(code_len(x[n_fit:]).item())), 1)


def eval_zero_comm_method_suite(name: str, key_fn, rho_corr: float, n_keys_nist: int = 32000, seed: int = 42):
    rng = np.random.default_rng(seed)
    snr_sweep = {}
    for snr in [0, 3, 6, 9, 12, 15]:
        ha, hb, _ = simulate_csi_np(2000, csi_dim=64, snr_db=snr, rho_corr=rho_corr, rng=rng)
        ka = key_fn(ha)
        kb = key_fn(hb)
        snr_sweep[str(snr)] = {
            "bit_pct": round(float(np.mean(ka == kb) * 100.0), 2),
            "exact_pct": round(float(np.mean(np.all(ka == kb, axis=1)) * 100.0), 2),
        }
    ha_n, _, _ = simulate_csi_np(n_keys_nist, csi_dim=64, snr_db=12.0, rho_corr=rho_corr, rng=rng)
    ka_n = key_fn(ha_n)
    div_stats = evaluate_binary_keys(ka_n[:10000])
    nist_full = run_full_nist_suite(ka_n, n_sequences=20, bits_per_seq=100000)
    print(
        f"[{name}] rho={rho_corr:.2f} | 12dB BitKAR={snr_sweep['12']['bit_pct']:.2f}% "
        f"| Ex64={snr_sweep['12']['exact_pct']:.2f}% | Unique10k={div_stats['diversity']['unique_pct']:.2f}% "
        f"| ByteMinH={nist_full['joint_8bit_byte_min_entropy']:.2f}/8 | NIST={nist_full['tests_passed']}/{nist_full['total_tests']}"
    )
    return {
        "snr_sweep_2000": snr_sweep,
        "diversity_and_basic": div_stats,
        "full_nist_2m": nist_full,
    }


def main():
    parser = argparse.ArgumentParser(description="Stage 1 V3: Correlated CSI + Classical Baselines + Expanded BCH-LHL + Full NIST")
    parser.add_argument("--rho_corr", type=float, default=0.80)
    parser.add_argument("--steps", type=int, default=1400)
    parser.add_argument("--out_pt", type=str, default="results/v3/csi_keygen_v3.pt")
    parser.add_argument("--out_json", type=str, default="results/v3/csi_keygen_v3_results.json")
    parser.add_argument("--self_test", action="store_true", help="Pure-NumPy validation of simulator, NIST, PCA, BCH-LHL without PyTorch")
    args = parser.parse_args()

    if args.self_test:
        print("[Self-Test] Verifying pure-NumPy correlated CSI, classical PCA/sign baselines, and full 13-test NIST battery...")
        t0 = time.perf_counter()
        rng = np.random.default_rng(42)
        u_bits = rng.integers(0, 2, size=(32000, 64), dtype=np.uint8)
        u_nist = run_full_nist_suite(u_bits, n_sequences=20, bits_per_seq=100000)
        print(f"  Ideal CSPRNG check: {u_nist['tests_passed']}/{u_nist['total_tests']} passed, ByteMinH={u_nist['joint_8bit_byte_min_entropy']}")
        assert u_nist["tests_passed"] >= 12, f"Expected CSPRNG >=12/13 NIST pass, got {u_nist['tests_passed']}"

        print("  Borell theoretical i.i.d. sign agreement:")
        for s in [0, 3, 6, 9, 12, 15]:
            print(f"    {s:>2} dB -> {borell_gaussian_sign_agreement(s):.2f}%")

        # Compare RawSign vs WhitenedPCA on correlated OFDM/Toeplitz channel (rho_corr=0.80)
        ha, hb, _ = simulate_csi_np(32000, csi_dim=64, snr_db=12.0, rho_corr=args.rho_corr, rng=rng)
        raw_a, raw_b = classical_raw_sign(ha), classical_raw_sign(hb)
        klt_a, klt_b = classical_orthonormal_pca(ha, rho_corr=args.rho_corr), classical_orthonormal_pca(hb, rho_corr=args.rho_corr)
        wht_a, wht_b = classical_whitened_pca(ha, rho_corr=args.rho_corr), classical_whitened_pca(hb, rho_corr=args.rho_corr)
        print(f"  Corr RawSign 12dB KAR={np.mean(raw_a==raw_b)*100:.2f}% | KLT KAR={np.mean(klt_a==klt_b)*100:.2f}% | WhitenedPCA KAR={np.mean(wht_a==wht_b)*100:.2f}%")
        raw_nist = run_full_nist_suite(raw_a, n_sequences=10, bits_per_seq=100000)
        wht_nist = run_full_nist_suite(wht_a, n_sequences=10, bits_per_seq=100000)
        print(f"  Corr RawSign NIST={raw_nist['tests_passed']}/{raw_nist['total_tests']} (ByteMinH={raw_nist['joint_8bit_byte_min_entropy']})")
        print(f"  Corr WhitenedPCA NIST={wht_nist['tests_passed']}/{wht_nist['total_tests']} (ByteMinH={wht_nist['joint_8bit_byte_min_entropy']})")
        print(f"[Self-Test] Completed in {time.perf_counter()-t0:.2f}s.")
        return

    if not HAS_TORCH:
        raise RuntimeError("PyTorch is required for full Stage 1 training (or pass --self_test for NumPy check).")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[Stage 1 V3] Device={device} | Correlated CSI rho_corr={args.rho_corr}")

    t0 = time.perf_counter()
    kg_iid_64 = train_odd_kg_channel(64, rho_corr=0.0, n_steps=args.steps, device=device)
    kg_corr_64 = train_odd_kg_channel(64, rho_corr=args.rho_corr, n_steps=args.steps, device=device)
    kg_corr_128 = train_odd_kg_channel(128, rho_corr=args.rho_corr, n_steps=args.steps, device=device)
    kg_iid_128 = train_odd_kg_channel(128, rho_corr=0.0, n_steps=args.steps, device=device)

    def _torch_fn(mod):
        def fn(h_np):
            with torch.no_grad():
                ht = torch.from_numpy(h_np).to(device)
                return ((mod(ht) > 0).cpu().numpy()).astype(np.uint8)
        return fn

    results = {
        "metadata": {"rho_corr": args.rho_corr, "steps": args.steps, "device": device},
        "borell_analytical_iid_pct": {str(s): round(borell_gaussian_sign_agreement(s), 2) for s in [0, 3, 6, 9, 12, 15]},
        "iid_baselines": {
            "RawSign_64": eval_zero_comm_method_suite("i.i.d. RawSign", lambda h: classical_raw_sign(h, 64), 0.0),
            "V3_Odd_64_iid": eval_zero_comm_method_suite("i.i.d. V3_Odd_64", _torch_fn(kg_iid_64), 0.0),
        },
        "corr_baselines": {
            "RawSign_64": eval_zero_comm_method_suite("Corr RawSign", lambda h: classical_raw_sign(h, 64), args.rho_corr),
            "OrthonormalKLT_64": eval_zero_comm_method_suite(
                "Corr OrthonormalKLT", lambda h: classical_orthonormal_pca(h, args.rho_corr, 64), args.rho_corr
            ),
            "WhitenedPCA_64": eval_zero_comm_method_suite(
                "Corr WhitenedPCA", lambda h: classical_whitened_pca(h, args.rho_corr, 64), args.rho_corr
            ),
            "V3_Odd_64_corr": eval_zero_comm_method_suite("Corr V3_Odd_64", _torch_fn(kg_corr_64), args.rho_corr),
        },
        "reconciled_corr": {},
        "raw_128bit_entropy_upper_bound": {
            "iid": raw_entropy_upper_bound_bits(kg_iid_128, 0.0, device=device),
            "corr": raw_entropy_upper_bound_bits(kg_corr_128, args.rho_corr, device=device),
        },
    }
    print(f"[Entropy] Upper bound on 128 raw bits per probe: {results['raw_128bit_entropy_upper_bound']}")

    # Benchmark 1P-BCH, 2P-BCH, and expanded-margin 3P-BCH-LHL on correlated channel (2,000 trials/SNR + 2M-bit NIST)
    def _eval_reconciled(mode_name: str, rho_c: float):
        rng = np.random.default_rng(777)
        sweep = {}
        for snr in [0, 3, 6, 9, 12, 15]:
            h1a, h1b, _ = simulate_csi_np(2000, 64, snr, rho_c, rng=rng)
            with torch.no_grad():
                sa1 = kg_corr_128.forward_raw(torch.from_numpy(h1a).to(device)).cpu().numpy()
                sb1 = kg_corr_128.forward_raw(torch.from_numpy(h1b).to(device)).cpu().numpy()
            if mode_name == "1P_BCH":
                ka, kb, _, _ = run_bch_reconcile_per_session(sa1, sb1, 92, 80, 2, 5, H_1P, seed=1000 + snr)
            elif mode_name == "2P_BCH":
                h2a, h2b, _ = simulate_csi_np(2000, 64, snr, rho_c, rng=rng)
                with torch.no_grad():
                    sa2 = kg_corr_128.forward_raw(torch.from_numpy(h2a).to(device)).cpu().numpy()
                    sb2 = kg_corr_128.forward_raw(torch.from_numpy(h2b).to(device)).cpu().numpy()
                ka, kb, _, _ = run_bch_reconcile_per_session(
                    np.concatenate([sa1, sa2], 1), np.concatenate([sb1, sb2], 1), 144, 108, 6, 4, H_2P, seed=2000 + snr
                )
            else:  # 3P_BCH_LHL
                h2a, h2b, _ = simulate_csi_np(2000, 64, snr, rho_c, rng=rng)
                h3a, h3b, _ = simulate_csi_np(2000, 64, snr, rho_c, rng=rng)
                with torch.no_grad():
                    sa2 = kg_corr_128.forward_raw(torch.from_numpy(h2a).to(device)).cpu().numpy()
                    sb2 = kg_corr_128.forward_raw(torch.from_numpy(h2b).to(device)).cpu().numpy()
                    sa3 = kg_corr_128.forward_raw(torch.from_numpy(h3a).to(device)).cpu().numpy()
                    sb3 = kg_corr_128.forward_raw(torch.from_numpy(h3b).to(device)).cpu().numpy()
                ka, kb, _, _ = run_3p_bch_lhl_reconcile(
                    np.concatenate([sa1, sa2, sa3], 1), np.concatenate([sb1, sb2, sb3], 1), H_2P, seed=3000 + snr
                )
            sweep[str(snr)] = {
                "bit_pct": round(float(np.mean(ka == kb) * 100.0), 2),
                "exact_pct": round(float(np.mean(np.all(ka == kb, axis=1)) * 100.0), 2),
            }
        # NIST across 32,000 keys at 12 dB (Alice+Bob masks, Alice-side keygen -> no Chase decode needed)
        h1a, h1b, _ = simulate_csi_np(32000, 64, 12.0, rho_c, rng=rng)
        with torch.no_grad():
            sa1 = kg_corr_128.forward_raw(torch.from_numpy(h1a).to(device)).cpu().numpy()
            sb1 = kg_corr_128.forward_raw(torch.from_numpy(h1b).to(device)).cpu().numpy()
        if mode_name == "1P_BCH":
            ka_n, _, _, _ = run_bch_reconcile_per_session(sa1, sb1, 92, 80, 2, 5, H_1P, seed=91, decode_bob=False, fixed_hash=True)
        elif mode_name == "2P_BCH":
            h2a, h2b, _ = simulate_csi_np(32000, 64, 12.0, rho_c, rng=rng)
            with torch.no_grad():
                sa2 = kg_corr_128.forward_raw(torch.from_numpy(h2a).to(device)).cpu().numpy()
                sb2 = kg_corr_128.forward_raw(torch.from_numpy(h2b).to(device)).cpu().numpy()
            ka_n, _, _, _ = run_bch_reconcile_per_session(
                np.concatenate([sa1, sa2], 1), np.concatenate([sb1, sb2], 1), 144, 108, 6, 4, H_2P, seed=92, decode_bob=False, fixed_hash=True
            )
        else:
            h2a, h2b, _ = simulate_csi_np(32000, 64, 12.0, rho_c, rng=rng)
            h3a, h3b, _ = simulate_csi_np(32000, 64, 12.0, rho_c, rng=rng)
            with torch.no_grad():
                sa2 = kg_corr_128.forward_raw(torch.from_numpy(h2a).to(device)).cpu().numpy()
                sb2 = kg_corr_128.forward_raw(torch.from_numpy(h2b).to(device)).cpu().numpy()
                sa3 = kg_corr_128.forward_raw(torch.from_numpy(h3a).to(device)).cpu().numpy()
                sb3 = kg_corr_128.forward_raw(torch.from_numpy(h3b).to(device)).cpu().numpy()
            ka_n, _, _, _ = run_3p_bch_lhl_reconcile(
                np.concatenate([sa1, sa2, sa3], 1), np.concatenate([sb1, sb2, sb3], 1), H_2P, seed=93, decode_bob=False, fixed_hash=True
            )
        div_stats = evaluate_binary_keys(ka_n[:10000])
        nist_full = run_full_nist_suite(ka_n, n_sequences=20, bits_per_seq=100000)
        print(
            f"[Corr {mode_name}] 12dB Ex64={sweep['12']['exact_pct']:.2f}% | 6dB Ex64={sweep['6']['exact_pct']:.2f}% "
            f"| NIST={nist_full['tests_passed']}/{nist_full['total_tests']}"
        )
        return {"snr_sweep_2000": sweep, "diversity_and_basic": div_stats, "full_nist_2m": nist_full}

    for mode_name in ["1P_BCH", "2P_BCH", "3P_BCH_LHL"]:
        results["reconciled_corr"][mode_name] = _eval_reconciled(mode_name, args.rho_corr)

    # ML Key-Prediction Attacker Test (50k train / 10k test @ 12 dB, correlated CSI + public helpers)
    if run_attacker_test is not None:
        print("\n=== ML Key-Prediction Attacker (50k/10k, Correlated CSI + Public Masks/Syndromes) ===")
        rng_atk = np.random.default_rng(123)
        n_tr, n_te = 50000, 10000
        n_tot = n_tr + n_te
        ha1, hb1, he1 = simulate_csi_np(n_tot, 64, 12.0, args.rho_corr, rng=rng_atk)
        ha2, hb2, he2 = simulate_csi_np(n_tot, 64, 12.0, args.rho_corr, rng=rng_atk)
        ha3, hb3, he3 = simulate_csi_np(n_tot, 64, 12.0, args.rho_corr, rng=rng_atk)
        eve_1 = torch.from_numpy(_complex_to_ri(he1))
        eve_2 = torch.from_numpy(_complex_to_ri(he2))
        eve_3 = torch.from_numpy(_complex_to_ri(he3))
        with torch.no_grad():
            tgt_odd = ((kg_corr_64(torch.from_numpy(ha1).to(device)) > 0).cpu().float())
            sa1 = kg_corr_128.forward_raw(torch.from_numpy(ha1).to(device)).cpu().numpy()
            sb1 = kg_corr_128.forward_raw(torch.from_numpy(hb1).to(device)).cpu().numpy()
            sa2 = kg_corr_128.forward_raw(torch.from_numpy(ha2).to(device)).cpu().numpy()
            sb2 = kg_corr_128.forward_raw(torch.from_numpy(hb2).to(device)).cpu().numpy()
            sa3 = kg_corr_128.forward_raw(torch.from_numpy(ha3).to(device)).cpu().numpy()
            sb3 = kg_corr_128.forward_raw(torch.from_numpy(hb3).to(device)).cpu().numpy()

        ka_1p, _, syn_1p, mask_1p = run_bch_reconcile_per_session(sa1, sb1, 92, 80, 2, 5, H_1P, seed=401, decode_bob=False)
        ka_3p, _, syn_3p, mask_3p = run_3p_bch_lhl_reconcile(
            np.concatenate([sa1, sa2, sa3], 1), np.concatenate([sb1, sb2, sb3], 1), H_2P, seed=403, decode_bob=False
        )
        eve_1p_feats = torch.cat([eve_1, torch.from_numpy(mask_1p).float(), torch.from_numpy(syn_1p).float()], dim=-1)
        eve_3p_feats = torch.cat(
            [eve_1, eve_2, eve_3, torch.from_numpy(mask_3p).float(), torch.from_numpy(syn_3p).float()], dim=-1
        )
        atk_res = {
            "V3_Odd_64_corr": run_attacker_test(eve_1[:n_tr], tgt_odd[:n_tr], eve_1[n_tr:], tgt_odd[n_tr:]),
            "1P_BCH_AllPublic": run_attacker_test(
                eve_1p_feats[:n_tr], torch.from_numpy(ka_1p[:n_tr]).float(), eve_1p_feats[n_tr:], torch.from_numpy(ka_1p[n_tr:]).float()
            ),
            "3P_BCH_LHL_AllPublic": run_attacker_test(
                eve_3p_feats[:n_tr], torch.from_numpy(ka_3p[:n_tr]).float(), eve_3p_feats[n_tr:], torch.from_numpy(ka_3p[n_tr:]).float()
            ),
        }
        for k, v in atk_res.items():
            print(f"  {k:24s}: bit_acc={v['per_bit_acc_pct']}%, exact={v['exact_match_pct']}%, bits>55%={v['bits_above_55pct']}")
        results["attacker_test_corr"] = atk_res

    results["elapsed_sec"] = round(time.perf_counter() - t0, 2)
    os.makedirs(os.path.dirname(args.out_pt) or ".", exist_ok=True)
    torch.save(
        {
            "kg_iid_64": kg_iid_64.cpu().state_dict(),
            "kg_iid_128": kg_iid_128.cpu().state_dict(),
            "kg_corr_64": kg_corr_64.cpu().state_dict(),
            "kg_corr_128": kg_corr_128.cpu().state_dict(),
            "rho_corr": args.rho_corr,
        },
        args.out_pt,
    )
    os.makedirs(os.path.dirname(args.out_json) or ".", exist_ok=True)
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\n[Done] Stage 1 V3 saved -> {args.out_pt}, {args.out_json} ({results['elapsed_sec']}s)")


if __name__ == "__main__":
    main()
