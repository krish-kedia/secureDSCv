"""
V3 Comprehensive Evaluation Script: Multi-Mode, Multi-Seed, White-Box Sensitivity,
Post-Hoc Frozen-Alice Strong Eve, Content-Word / Embedding Leakage & Hardware Profile
======================================================================================
Evaluates any V3 checkpoint (e.g., results/v3/V3_BCH_PI_best.pt) on:
  1. SNR Sweep [0..15] dB (500 test sentences) across:
       - ideal_key (pre-shared upper bound diagnostic)
       - 3p_bch_lhl (expanded-margin 2x BCH(108,66) + per-session Toeplitz)
       - 2p_bch     (2-probe BCH(108,66) + per-session Toeplitz)
       - 1p_bch     (1-probe BCH(80,66) + per-session Toeplitz)
       - zero_comm  (unreconciled 64-bit V3 CSI keygen -> proves causal BCH necessity!)
  2. Multi-Seed Consistency & 1,000-Bootstrap 95% CIs at 12 dB across seeds [42, 123, 999].
  3. White-Box Key Sensitivity & Avalanche Check (Match, 1-bit flip, 4-bit flip, Random wrong).
  4. Post-Hoc Frozen-Alice Strong Eve Attacks (Scratch & WhiteBox-Initialized from Bob's weights)
     evaluated via BLEU-1, Cumul-4, Content-Word F1 (stopword-filtered), and Embedding Cosine Sim.
  5. Spatially Correlated Eve Sweep with J0(2*pi*d/lambda_c) antenna spacing map.
  6. Clean Table IX Accounting: separates Alice+Bob inference params/FLOPs/latency from Eve
     training-only modules and benchmarks BCH+Chase-2+Toeplitz CPU latency.
"""

import argparse
import json
import math
import os
import statistics
import sys
import time

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

from evaluate import bleu_n
from scripts.csi_keygen_v3 import (
    run_3p_bch_lhl_reconcile,
    run_bch_reconcile_per_session,
    simulate_csi_torch,
)
from scripts.model_v2 import cumulative_bleu4, load_bert_tokenizer, load_eval_split_tokens
from scripts.model_v3 import KeyConditionedDecryptorV3, SecureDSCV3
from scripts.refine_csi_keygen import CSIKeyGeneratorV2Odd, H_1P, H_2P, chase_decode_single
from scripts.v3_common import eval_test_split, strip_after_sep
from scripts.train_securedsc_v2 import (
    cross_entropy_loss,
    make_autocast,
    make_grad_scaler,
    resolve_amp_dtype,
)


STOPWORDS = {
    "the", "a", "an", "and", "or", "but", "if", "in", "on", "at", "to", "for", "of",
    "with", "by", "from", "as", "is", "was", "are", "were", "be", "been", "being",
    "have", "has", "had", "do", "does", "did", "will", "would", "could", "should",
    "may", "might", "must", "that", "this", "these", "those", "it", "its", "i", "we",
    "you", "they", "he", "she", "not", "no", "so", "which", "who", "what", "when",
    "where", "while", "how", "all", "also", "more", "very", ",", ".", ":", ";", "!", "?", "'", '"', "-",
}

# Precomputed J0(2*pi*d/lambda_c) = rho_s inverse physical antenna distances (wavelengths)
SPATIAL_DIST_LAMBDA = {
    0.00: 0.383,  # first zero of J0(x) at x=2.4048 -> 2.4048/(2*pi) = 0.3827 lambda
    0.25: 0.311,
    0.50: 0.242,
    0.75: 0.163,
    0.90: 0.101,
    0.99: 0.032,
}


def _pm_from_bits(bits_np: np.ndarray, device: torch.device) -> torch.Tensor:
    return torch.from_numpy(bits_np.astype(np.float32) * 2.0 - 1.0).to(device)


def random_keys(n: int, dim: int, device: torch.device) -> torch.Tensor:
    return torch.randint(0, 2, (n, dim), device=device).float() * 2.0 - 1.0


def flip_k_bits(key_pm: torch.Tensor, k_bits: int, seed: int = 42) -> torch.Tensor:
    if k_bits <= 0:
        return key_pm.clone()
    out = key_pm.clone()
    rng = np.random.default_rng(seed)
    n, d = out.shape
    for i in range(n):
        cols = rng.choice(d, size=min(k_bits, d), replace=False)
        out[i, cols] = -out[i, cols]
    return out


def compute_sentence_metrics(pred_toks: torch.Tensor, ref_toks: torch.Tensor, tokenizer, emb_weight: torch.Tensor = None):
    """Computes per-sentence BLEU-1, BLEU-4, Cumul-4, Content-Word F1, and Embedding Cosine Sim."""
    special = {"[PAD]", "[CLS]", "[SEP]"}
    b1_list, b4_list, c4_list, cf1_list, ecos_list = [], [], [], [], []
    pred_toks = strip_after_sep(pred_toks, tokenizer.sep_token_id)
    if emb_weight is not None:
        emb_norm = F.normalize(emb_weight.detach().cpu().float(), dim=-1)

    for i in range(ref_toks.size(0)):
        r_ids = [t for t in ref_toks[i].tolist() if t not in (0, tokenizer.cls_token_id, tokenizer.sep_token_id)]
        rw = [w for w in tokenizer.convert_ids_to_tokens(ref_toks[i].tolist()) if w not in special]
        if not rw:
            continue
        p_ids = [t for t in pred_toks[i].tolist() if t not in (0, tokenizer.cls_token_id, tokenizer.sep_token_id)]
        pw = [w for w in tokenizer.convert_ids_to_tokens(pred_toks[i].tolist()) if w not in special]

        b1_list.append(bleu_n(pw, rw, 1))
        b4_list.append(bleu_n(pw, rw, 4))
        c4_list.append(cumulative_bleu4(pw, rw))

        # Stopword-filtered content-word unigram F1 (detects keyword leakage missed by BLEU-4)
        rc = set(w for w in rw if w not in STOPWORDS and not w.startswith("##"))
        pc = set(w for w in pw if w not in STOPWORDS and not w.startswith("##"))
        if rc and pc:
            inter = len(rc & pc)
            f1 = 2.0 * inter / (len(rc) + len(pc))
        else:
            f1 = 1.0 if (not rc and not pc) else 0.0
        cf1_list.append(f1)

        if emb_weight is not None and r_ids and p_ids:
            vr = emb_norm[r_ids].mean(dim=0)
            vp = emb_norm[p_ids].mean(dim=0)
            cos = float(F.cosine_similarity(vr.unsqueeze(0), vp.unsqueeze(0)).item())
            ecos_list.append(cos)

    return {
        "bleu1": b1_list,
        "bleu4": b4_list,
        "cumul4": c4_list,
        "content_f1": cf1_list,
        "emb_cos": ecos_list,
    }


def summarize_with_ci(vals, n_boot: int = 1000, seed: int = 42):
    if not vals:
        return {"mean": 0.0, "ci95_lo": 0.0, "ci95_hi": 0.0}
    arr = np.asarray(vals, dtype=np.float64)
    mean = float(np.mean(arr))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    boot = np.mean(arr[idx], axis=1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return {"mean": round(mean, 4), "ci95_lo": round(float(lo), 4), "ci95_hi": round(float(hi), 4)}


@torch.no_grad()
def derive_mode_keys(mode: str, model, kg128, n_sents: int, snr_db: float, rho_corr: float, device: torch.device, seed: int):
    torch.manual_seed(seed)
    np.random.seed(seed)
    ha1, hb1, _ = simulate_csi_torch(n_sents, 64, snr_db, rho_corr=rho_corr, device=device)

    if mode == "ideal_key":
        ka = torch.sign(torch.randn(n_sents, 64, device=device))
        ka = torch.where(ka == 0, torch.ones_like(ka), ka)
        kb = ka.clone()
    elif mode == "zero_comm":
        ka = model.csi_key_gen(ha1)
        kb = model.csi_key_gen(hb1)
    elif mode == "bch_1probe":
        sa1 = kg128.forward_raw(ha1.cpu()).numpy()
        sb1 = kg128.forward_raw(hb1.cpu()).numpy()
        ka_b, kb_b, _, _ = run_bch_reconcile_per_session(sa1, sb1, 92, 80, 2, 5, H_1P, seed=seed)
        ka, kb = _pm_from_bits(ka_b, device), _pm_from_bits(kb_b, device)
    elif mode == "bch_2probe":
        ha2, hb2, _ = simulate_csi_torch(n_sents, 64, snr_db, rho_corr=rho_corr, device=device)
        sa = np.concatenate([kg128.forward_raw(ha1.cpu()).numpy(), kg128.forward_raw(ha2.cpu()).numpy()], 1)
        sb = np.concatenate([kg128.forward_raw(hb1.cpu()).numpy(), kg128.forward_raw(hb2.cpu()).numpy()], 1)
        ka_b, kb_b, _, _ = run_bch_reconcile_per_session(sa, sb, 144, 108, 6, 4, H_2P, seed=seed)
        ka, kb = _pm_from_bits(ka_b, device), _pm_from_bits(kb_b, device)
    elif mode == "3p_bch_lhl":
        ha2, hb2, _ = simulate_csi_torch(n_sents, 64, snr_db, rho_corr=rho_corr, device=device)
        ha3, hb3, _ = simulate_csi_torch(n_sents, 64, snr_db, rho_corr=rho_corr, device=device)
        sa = np.concatenate(
            [kg128.forward_raw(ha1.cpu()).numpy(), kg128.forward_raw(ha2.cpu()).numpy(), kg128.forward_raw(ha3.cpu()).numpy()], 1
        )
        sb = np.concatenate(
            [kg128.forward_raw(hb1.cpu()).numpy(), kg128.forward_raw(hb2.cpu()).numpy(), kg128.forward_raw(hb3.cpu()).numpy()], 1
        )
        ka_b, kb_b, _, _ = run_3p_bch_lhl_reconcile(sa, sb, H_2P, seed=seed)
        ka, kb = _pm_from_bits(ka_b, device), _pm_from_bits(kb_b, device)
    else:
        raise ValueError(f"Unknown mode: {mode}")
    return ka, kb


@torch.no_grad()
def batched_alice_forward(model, srcs, ka, snr_db: float, device: torch.device, bs: int = 128):
    y_bobs, y_eves = [], []
    for s0 in range(0, srcs.size(0), bs):
        s1 = min(s0 + bs, srcs.size(0))
        yb, ye = model.forward_alice_with_key(srcs[s0:s1].to(device), ka[s0:s1], snr_db=snr_db)
        y_bobs.append(yb)
        y_eves.append(ye)
    return torch.cat(y_bobs, 0), torch.cat(y_eves, 0)


@torch.no_grad()
def batched_ar_decode(decode_fn, y_all: torch.Tensor, key_all: torch.Tensor = None, max_len: int = 20, sos_token: int = 101, bs: int = 128):
    toks = []
    for s0 in range(0, y_all.size(0), bs):
        s1 = min(s0 + bs, y_all.size(0))
        if key_all is not None:
            toks.append(decode_fn(y_all[s0:s1], key_all[s0:s1], max_len, sos_token))
        else:
            toks.append(decode_fn(y_all[s0:s1], max_len, sos_token))
    return torch.cat(toks, dim=0)


@torch.no_grad()
def eval_snr_modes(model, kg128, modes, srcs, tokenizer, snr_list, rho_corr: float, device: torch.device, seed: int = 42):
    model.eval()
    sos = tokenizer.cls_token_id
    emb_w = model.sem_encoder.embedding.weight
    out = {}
    for mode in modes:
        print(f"\n=== SNR Sweep [{mode}] ({srcs.size(0)} sents, rho_corr={rho_corr:.2f}) ===")
        print(f"{'SNR':>4} | {'BitKAR':>7} | {'ExKAR':>7} | {'Bob1g':>7} | {'BobC4':>7} | {'BobF1':>7} | {'Eve1g':>7} | {'EveC4':>7} | {'EveF1':>7}")
        print("-" * 82)
        rows = {}
        for snr_db in snr_list:
            ka, kb = derive_mode_keys(mode, model, kg128, srcs.size(0), snr_db, rho_corr, device, seed + int(snr_db) * 100)
            bit_kar = float(((ka > 0) == (kb > 0)).float().mean().item() * 100.0)
            exact_kar = float(((ka > 0) == (kb > 0)).all(dim=-1).float().mean().item() * 100.0)
            yb, ye = batched_alice_forward(model, srcs, ka, snr_db, device)
            bob_tok = batched_ar_decode(model.autoregressive_decode_with_key, yb, kb, srcs.size(1), sos)
            eve_tok = batched_ar_decode(model.autoregressive_decode_eve, ye, None, srcs.size(1), sos)

            bm = compute_sentence_metrics(bob_tok.cpu(), srcs, tokenizer, emb_w)
            em = compute_sentence_metrics(eve_tok.cpu(), srcs, tokenizer, emb_w)
            row = {
                "bit_kar_pct": round(bit_kar, 2),
                "exact_kar_pct": round(exact_kar, 2),
                "bob_1g": summarize_with_ci(bm["bleu1"]),
                "bob_c4": summarize_with_ci(bm["cumul4"]),
                "bob_cf1": summarize_with_ci(bm["content_f1"]),
                "bob_ecos": summarize_with_ci(bm["emb_cos"]),
                "eve_1g": summarize_with_ci(em["bleu1"]),
                "eve_c4": summarize_with_ci(em["cumul4"]),
                "eve_cf1": summarize_with_ci(em["content_f1"]),
                "eve_ecos": summarize_with_ci(em["emb_cos"]),
            }
            rows[str(snr_db)] = row
            print(
                f"{snr_db:>4} | {bit_kar:>6.2f}% | {exact_kar:>6.2f}% | "
                f"{row['bob_1g']['mean']:>7.4f} | {row['bob_c4']['mean']:>7.4f} | {row['bob_cf1']['mean']:>7.4f} | "
                f"{row['eve_1g']['mean']:>7.4f} | {row['eve_c4']['mean']:>7.4f} | {row['eve_cf1']['mean']:>7.4f}"
            )
        out[mode] = rows
    return out


@torch.no_grad()
def eval_whitebox_key_sensitivity(model, srcs, tokenizer, rho_corr: float, device: torch.device, snr_db: float = 12.0):
    """Tests Bob's own weights under exact key, 1-bit flip, 4-bit flip, and random wrong key."""
    n_sents = min(200, srcs.size(0))
    sub = srcs[:n_sents]
    sos = tokenizer.cls_token_id
    emb_w = model.sem_encoder.embedding.weight

    torch.manual_seed(42)
    ka = torch.sign(torch.randn(n_sents, 64, device=device))
    ka = torch.where(ka == 0, torch.ones_like(ka), ka)
    yb, _ = batched_alice_forward(model, sub, ka, snr_db, device)

    conditions = {
        "exact_match_0flips": ka.clone(),
        "avalanche_1bit_flip": flip_k_bits(ka, 1, seed=101),
        "avalanche_4bit_flip": flip_k_bits(ka, 4, seed=102),
        "random_wrong_key": random_keys(n_sents, 64, device),
    }
    print(f"\n=== White-Box Key Sensitivity Test @ {snr_db:.0f} dB ({n_sents} sents) ===")
    res = {}
    for cname, kb_test in conditions.items():
        tok = model.autoregressive_decode_with_key(yb, kb_test, sub.size(1), sos)
        m = compute_sentence_metrics(tok.cpu(), sub, tokenizer, emb_w)
        s = {
            "bleu1": summarize_with_ci(m["bleu1"]),
            "cumul4": summarize_with_ci(m["cumul4"]),
            "content_f1": summarize_with_ci(m["content_f1"]),
            "emb_cos": summarize_with_ci(m["emb_cos"]),
        }
        res[cname] = s
        print(
            f"  {cname:<22} | BLEU-1={s['bleu1']['mean']:.4f} | C4={s['cumul4']['mean']:.4f} "
            f"[{s['cumul4']['ci95_lo']:.4f},{s['cumul4']['ci95_hi']:.4f}] | ContentF1={s['content_f1']['mean']:.4f}"
        )
    return res


def eval_posthoc_strong_eve(
    model,
    train_tokens: torch.Tensor,
    test_srcs: torch.Tensor,
    tokenizer,
    device: torch.device,
    snr_db: float = 12.0,
    eve_epochs: int = 8,
    train_subset_n: int = 120000,
    seed: int = 42,
    key_source: str = "bch_lhl",
    rho_corr: float = 0.80,
):
    """
    Major Issue #4 fix: Freezes trained Alice completely and trains TWO fresh post-hoc
    adversaries independently (no GAN co-training interference):
      1. FreshEve_Scratch: brand new Eve decoder + key_proj trained from scratch on (y_bar, m) pairs.
      2. FreshEve_WhiteBoxInit: initialized with Bob's EXACT trained ch_decoder, decryptor,
         sem_decoder, and key_proj weights (Kerckhoffs topology + weight transfer minus key_A!).
    """
    from model import ChannelDecoder, SemanticDecoder

    model.eval()
    for p in model.parameters():
        p.requires_grad = False

    torch.manual_seed(seed)
    amp_dtype, use_scaler = resolve_amp_dtype(device, "auto")
    sub_train = train_tokens[:train_subset_n]
    sos = tokenizer.cls_token_id
    emb_w = model.sem_encoder.embedding.weight
    vocab_size = tokenizer.vocab_size

    def _sample_alice_keys(n_b: int):
        if key_source == "zero_comm":
            ha, _, _ = simulate_csi_torch(n_b, 64, snr_db, rho_corr=rho_corr, device=device)
            return model.csi_key_gen(ha)
        ka = torch.sign(torch.randn(n_b, 64, device=device))
        return torch.where(ka == 0, torch.ones_like(ka), ka)

    def _build_eve_clone(from_bob: bool):
        ch_dec = ChannelDecoder(16, model.d_model).to(device)
        dec = KeyConditionedDecryptorV3(model.d_model, model.key_dim, 8, 4).to(device)
        sem_dec = SemanticDecoder(vocab_size, model.d_model, 8, 4).to(device)
        k_proj = nn.Sequential(nn.Linear(model.key_dim, model.d_model), nn.Tanh()).to(device)
        if from_bob:
            ch_dec.load_state_dict(model.ch_decoder.state_dict())
            dec.load_state_dict(model.decryptor.state_dict())
            sem_dec.load_state_dict(model.sem_decoder.state_dict())
            k_proj.load_state_dict(model.key_proj.state_dict())
        return ch_dec, dec, sem_dec, k_proj

    print(f"\n=== Post-Hoc Frozen-Alice Strong Eve Evaluation ({train_subset_n:,} pairs, {eve_epochs} epochs @ {snr_db:.0f} dB, key_source={key_source}) ===")
    posthoc_res = {}

    for label, init_from_bob in [("FreshEve_Scratch", False), ("FreshEve_WhiteBoxInit", True)]:
        ch_dec, dec, sem_dec, k_proj = _build_eve_clone(init_from_bob)
        eve_mods = list(ch_dec.parameters()) + list(dec.parameters()) + list(sem_dec.parameters()) + list(k_proj.parameters())
        opt = optim.AdamW(eve_mods, lr=3e-4, betas=(0.9, 0.98), weight_decay=0.01)
        scaler = make_grad_scaler(device, enabled=use_scaler)

        ch_dec.train()
        dec.train()
        sem_dec.train()
        k_proj.train()
        bs = 256
        n_tr = sub_train.size(0)
        for ep in range(1, eve_epochs + 1):
            perm = torch.randperm(n_tr, device=sub_train.device)
            ep_loss = 0.0
            n_b = 0
            for s0 in range(0, n_tr, bs):
                batch = sub_train[perm[s0 : min(s0 + bs, n_tr)]].to(device)
                B = batch.size(0)
                with torch.no_grad():
                    with make_autocast(device, amp_dtype):
                        ka = _sample_alice_keys(B)
                        _, y_bar = model.forward_alice_with_key(batch, ka, snr_db=snr_db)
                k_guess = torch.sign(torch.randn(B, 64, device=device))
                k_guess = torch.where(k_guess == 0, torch.ones_like(k_guess), k_guess)
                opt.zero_grad(set_to_none=True)
                with make_autocast(device, amp_dtype):
                    f_bar = ch_dec(y_bar)
                    f_dec = dec(f_bar, k_guess, k_proj(k_guess.float()).unsqueeze(1))
                    logits = sem_dec(f_dec, batch[:, :-1])
                    loss = cross_entropy_loss(logits, batch[:, 1:])
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(eve_mods, 1.0)
                scaler.step(opt)
                scaler.update()
                ep_loss += float(loss.item())
                n_b += 1
            if ep == 1 or ep == eve_epochs:
                print(f"  [{label}] ep {ep}/{eve_epochs} -> L_Eve={ep_loss / max(1, n_b):.4f}")

        # Evaluate autoregressively on unseen test sentences
        ch_dec.eval()
        dec.eval()
        sem_dec.eval()
        k_proj.eval()
        with torch.no_grad():
            n_te = min(250, test_srcs.size(0))
            te_sub = test_srcs[:n_te]
            ka_te = _sample_alice_keys(n_te)
            _, ye_te = batched_alice_forward(model, te_sub, ka_te, snr_db, device)
            k_g = torch.sign(torch.randn(n_te, 64, device=device))
            k_g = torch.where(k_g == 0, torch.ones_like(k_g), k_g)
            mem = dec(ch_dec(ye_te), k_g, k_proj(k_g.float()).unsqueeze(1))
            gen = torch.full((n_te, 1), sos, dtype=torch.long, device=device)
            for _ in range(te_sub.size(1) - 1):
                lg = sem_dec(mem, gen)
                gen = torch.cat([gen, lg[:, -1, :].argmax(-1, keepdim=True)], dim=1)

        m = compute_sentence_metrics(gen.cpu(), te_sub, tokenizer, emb_w)
        res = {
            "final_train_loss": round(ep_loss / max(1, n_b), 4),
            "bleu1": summarize_with_ci(m["bleu1"]),
            "cumul4": summarize_with_ci(m["cumul4"]),
            "content_f1": summarize_with_ci(m["content_f1"]),
            "emb_cos": summarize_with_ci(m["emb_cos"]),
        }
        posthoc_res[label] = res
        print(
            f"  [{label} Test] BLEU-1={res['bleu1']['mean']:.4f} | C4={res['cumul4']['mean']:.4f} "
            f"| ContentF1={res['content_f1']['mean']:.4f} | EmbCos={res['emb_cos']['mean']:.4f}"
        )
    return posthoc_res


@torch.no_grad()
def eval_correlated_eve_v3(model, kg128, srcs, tokenizer, rho_corr: float, device: torch.device, snr_db: float = 12.0):
    n_sents = min(150, srcs.size(0))
    sub = srcs[:n_sents]
    sos = tokenizer.cls_token_id
    emb_w = model.sem_encoder.embedding.weight
    rho_list = [0.0, 0.25, 0.50, 0.75, 0.90, 0.99]

    print(f"\n=== Correlated Spatial Eve Stress Test (rho_corr={rho_corr:.2f}, {n_sents} sents @ {snr_db:.0f} dB) ===")
    out = {}
    torch.manual_seed(42)
    for rho_s in rho_list:
        ha, hb, he = simulate_csi_torch(n_sents, 64, snr_db, rho_corr=rho_corr, device=device, rho_spatial_eve=rho_s)
        ka_z = model.csi_key_gen(ha)
        ke_z = model.csi_key_gen(he)
        _, y_ez = batched_alice_forward(model, sub, ka_z, snr_db, device)
        et_z = model.autoregressive_decode_eve_with_key(y_ez, ke_z, sub.size(1), sos)
        wb_z = model.autoregressive_decode_with_key(y_ez, ke_z, sub.size(1), sos)
        mz = compute_sentence_metrics(et_z.cpu(), sub, tokenizer, emb_w)
        mwz = compute_sentence_metrics(wb_z.cpu(), sub, tokenizer, emb_w)
        row = {
            "dist_lambda_c": SPATIAL_DIST_LAMBDA[rho_s],
            "zc_eve_bit_kar_pct": round(float(((ka_z > 0) == (ke_z > 0)).float().mean().item() * 100.0), 2),
            "zc_eve_c4": summarize_with_ci(mz["cumul4"])["mean"],
            "zc_eve_cf1": summarize_with_ci(mz["content_f1"])["mean"],
            "zc_whitebox_c4": summarize_with_ci(mwz["cumul4"])["mean"],
        }

        if kg128 is not None:
            ha2, hb2, he2 = simulate_csi_torch(n_sents, 64, snr_db, rho_corr=rho_corr, device=device, rho_spatial_eve=rho_s)
            ha3, hb3, he3 = simulate_csi_torch(n_sents, 64, snr_db, rho_corr=rho_corr, device=device, rho_spatial_eve=rho_s)
            sa = kg128.forward_raw(ha.cpu()).numpy()
            sb = kg128.forward_raw(hb.cpu()).numpy()
            se = kg128.forward_raw(he.cpu()).numpy()
            ka_b, _, syn_a, mask_a = run_bch_reconcile_per_session(sa, sb, 92, 80, 2, 5, H_1P, seed=42 + int(rho_s * 100), decode_bob=False)
            ke_b = np.zeros_like(ka_b)
            rng_t = np.random.default_rng(42 + int(rho_s * 100))
            from scripts.csi_keygen_v3 import build_random_toeplitz_bits

            for i in range(n_sents):
                t_mat = build_random_toeplitz_bits(64, 80, rng_t)
                chosen = np.flatnonzero(mask_a[i])
                sel_e = (se[i, chosen] > 0).astype(np.uint8)
                syn_e = (H_1P @ sel_e) & 1
                rec_e = chase_decode_single(sel_e, se[i, chosen], syn_a[i] ^ syn_e, H_1P, 2, 5)
                ke_b[i] = (rec_e @ t_mat.T) & 1

            ka_pm, ke_pm = _pm_from_bits(ka_b, device), _pm_from_bits(ke_b, device)
            _, y_eb = batched_alice_forward(model, sub, ka_pm, snr_db, device)
            et_b_eve = model.autoregressive_decode_eve_with_key(y_eb, ke_pm, sub.size(1), sos)
            et_b_wb = model.autoregressive_decode_with_key(y_eb, ke_pm, sub.size(1), sos)
            mb_eve = compute_sentence_metrics(et_b_eve.cpu(), sub, tokenizer, emb_w)
            mb_wb = compute_sentence_metrics(et_b_wb.cpu(), sub, tokenizer, emb_w)
            row["bch1p_eve_bit_kar_pct"] = round(float(np.mean(ka_b == ke_b) * 100.0), 2)
            row["bch1p_eve_exact_pct"] = round(float(np.mean(np.all(ka_b == ke_b, axis=1)) * 100.0), 2)
            row["bch1p_eve_c4"] = summarize_with_ci(mb_eve["cumul4"])["mean"]
            row["bch1p_whitebox_c4"] = summarize_with_ci(mb_wb["cumul4"])["mean"]

            # Also evaluate V3 primary 3P-BCH-LHL under spatially correlated Eve
            sa_3 = np.concatenate([sa, kg128.forward_raw(ha2.cpu()).numpy(), kg128.forward_raw(ha3.cpu()).numpy()], 1)
            sb_3 = np.concatenate([sb, kg128.forward_raw(hb2.cpu()).numpy(), kg128.forward_raw(hb3.cpu()).numpy()], 1)
            se_3 = np.concatenate([se, kg128.forward_raw(he2.cpu()).numpy(), kg128.forward_raw(he3.cpu()).numpy()], 1)
            ka_3, _, syn_3, mask_3 = run_3p_bch_lhl_reconcile(sa_3, sb_3, H_2P, seed=42 + int(rho_s * 100), decode_bob=False)
            ke_3 = np.zeros_like(ka_3)
            rng_3 = np.random.default_rng(42 + int(rho_s * 100))
            for i in range(n_sents):
                t_mat3 = build_random_toeplitz_bits(64, 216, rng_3)
                chosen3 = np.flatnonzero(mask_3[i])
                sel_e_all = (se_3[i, chosen3] > 0).astype(np.uint8)
                conf_e_all = se_3[i, chosen3]
                e0, e1 = sel_e_all[0::2], sel_e_all[1::2]
                c0, c1 = conf_e_all[0::2], conf_e_all[1::2]
                syn_e0 = (H_2P @ e0) & 1
                syn_e1 = (H_2P @ e1) & 1
                r0 = chase_decode_single(e0, c0, syn_3[i, :42] ^ syn_e0, H_2P, 6, 4)
                r1 = chase_decode_single(e1, c1, syn_3[i, 42:] ^ syn_e1, H_2P, 6, 4)
                ke_3[i] = (np.concatenate([r0, r1]) @ t_mat3.T) & 1

            ka_3pm, ke_3pm = _pm_from_bits(ka_3, device), _pm_from_bits(ke_3, device)
            _, y_e3 = batched_alice_forward(model, sub, ka_3pm, snr_db, device)
            et_3_eve = model.autoregressive_decode_eve_with_key(y_e3, ke_3pm, sub.size(1), sos)
            et_3_wb = model.autoregressive_decode_with_key(y_e3, ke_3pm, sub.size(1), sos)
            m3_eve = compute_sentence_metrics(et_3_eve.cpu(), sub, tokenizer, emb_w)
            m3_wb = compute_sentence_metrics(et_3_wb.cpu(), sub, tokenizer, emb_w)
            row["bch3p_lhl_eve_bit_kar_pct"] = round(float(np.mean(ka_3 == ke_3) * 100.0), 2)
            row["bch3p_lhl_eve_exact_pct"] = round(float(np.mean(np.all(ka_3 == ke_3, axis=1)) * 100.0), 2)
            row["bch3p_lhl_eve_c4"] = summarize_with_ci(m3_eve["cumul4"])["mean"]
            row["bch3p_lhl_whitebox_c4"] = summarize_with_ci(m3_wb["cumul4"])["mean"]
        print(f"  rho_s={rho_s:.2f} (d~{row['dist_lambda_c']:.3f}l) -> {row}")
        out[str(rho_s)] = row
    return out


def profile_clean_hardware(model, kg128, device: torch.device):
    """Clean Table IX accounting: Alice+Bob inference strictly separated from Eve training-only modules."""
    model.eval()
    p_cnt = lambda m: int(sum(p.numel() for p in m.parameters()))
    alice_p = p_cnt(model.sem_encoder) + p_cnt(model.encryptor) + p_cnt(model.ch_encoder) + p_cnt(model.key_proj) + p_cnt(model.csi_key_gen)
    if model.sym_rot is not None:
        alice_p += p_cnt(model.sym_rot)
    bob_p = p_cnt(model.ch_decoder) + p_cnt(model.decryptor) + p_cnt(model.sem_decoder)
    eve_p = p_cnt(model.eve_ch_dec) + p_cnt(model.eve_decryptor) + p_cnt(model.eve_sem_dec) + p_cnt(model.eve_key_proj)
    kg128_p = p_cnt(kg128) if kg128 is not None else 0

    src = torch.randint(10, 1000, (1, 20), device=device)
    ha, hb, _ = simulate_csi_torch(1, 64, 12.0, rho_corr=0.80, device=device)

    def sync():
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    def bench(fn, warmup=10, runs=50):
        with torch.no_grad():
            for _ in range(warmup):
                fn()
            sync()
            ts = []
            for _ in range(runs):
                t0 = time.perf_counter()
                fn()
                sync()
                ts.append((time.perf_counter() - t0) * 1000.0)
        return {"mean_ms": round(statistics.mean(ts), 3), "median_ms": round(statistics.median(ts), 3)}

    with torch.no_grad():
        yb, _, _ = model.forward_alice(src, ha, snr_db=12.0)

    # Measure CPU protocol reconciliation latency (3P-BCH-LHL: 2x BCH(108,66) Chase-2 + Toeplitz)
    bch_lhl_ms = None
    if kg128 is not None:
        h3 = simulate_csi_torch(3, 64, 12.0, rho_corr=0.80, device="cpu")
        s_a = kg128.forward_raw(h3[0]).detach().numpy().reshape(1, -1)
        s_b = kg128.forward_raw(h3[1]).detach().numpy().reshape(1, -1)
        t_rec = []
        for _ in range(30):
            t0 = time.perf_counter()
            run_3p_bch_lhl_reconcile(s_a, s_b, H_2P, seed=42)
            t_rec.append((time.perf_counter() - t0) * 1000.0)
        bch_lhl_ms = {"mean_ms": round(statistics.mean(t_rec), 3), "median_ms": round(statistics.median(t_rec), 3)}

    flops = {}
    try:
        from scripts.profile_models import count_flops
        flops = {
            "keygen": count_flops(lambda: model.csi_key_gen(ha)),
            "alice_tx": count_flops(lambda: model.forward_alice(src, ha, 12.0)),
            "bob_ar_rx": count_flops(lambda: model.autoregressive_decode(yb, hb, 20, 101)),
        }
        flops["alice_plus_bob_e2e_inference"] = flops["alice_tx"] + flops["bob_ar_rx"]
        flops["eve_ar_rx_training_only"] = count_flops(lambda: model.autoregressive_decode_eve(yb, 20, 101))
    except Exception as exc:
        print(f"[Warn] FLOP profiling skipped due to: {exc}")
        flops = {}

    lat = {
        "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
        "params": {
            "csi_key_gen_64": p_cnt(model.csi_key_gen),
            "alice_tx": alice_p,
            "bob_rx": bob_p,
            "inference_alice_plus_bob_total": alice_p + bob_p,
            "csi_key_gen_128_used_by_bch_modes": kg128_p,
            "inference_total_bch_mode": alice_p + bob_p - p_cnt(model.csi_key_gen) + kg128_p,
            "eve_training_only": eve_p,
            "full_training_checkpoint_total": alice_p + bob_p + eve_p,
        },
        "flops": flops,
        "device_latency_ms": {
            "keygen": bench(lambda: model.csi_key_gen(ha), 20, 100),
            "alice_tx": bench(lambda: model.forward_alice(src, ha, 12.0), 10, 60),
            "bob_ar_rx": bench(lambda: model.autoregressive_decode(yb, hb, 20, 101), 5, 25),
        },
        "cpu_bch_3p_lhl_reconcile_ms": bch_lhl_ms,
    }
    lat["device_latency_ms"]["alice_plus_bob_e2e_mean_ms"] = round(
        lat["device_latency_ms"]["alice_tx"]["mean_ms"] + lat["device_latency_ms"]["bob_ar_rx"]["mean_ms"], 3
    )
    print("\n=== Clean Hardware & Protocol Accounting (Eve Excluded from Inference Total) ===")
    print(json.dumps(lat, indent=2))
    return lat


def main():
    p = argparse.ArgumentParser(description="Evaluate SecureDSCV3 Checkpoint")
    p.add_argument("--model_path", type=str, required=True)
    p.add_argument("--keygen_ckpt", type=str, default="results/v3/csi_keygen_v3.pt")
    p.add_argument("--cache_path", type=str, default="europarl_cache_seqlen20.pt")
    p.add_argument("--tokenizer_path", type=str, default="")
    p.add_argument("--out_json", type=str, default="results/v3/eval_v3_results.json")
    p.add_argument("--rho_corr", type=float, default=0.80)
    p.add_argument("--num_sentences", type=int, default=500)
    p.add_argument("--snr_range", type=float, nargs="+", default=[0, 3, 6, 9, 12, 15])
    p.add_argument("--key_source", choices=["ideal", "bch_lhl", "bch_2p", "zero_comm"], default="bch_lhl")
    p.add_argument("--skip_posthoc_eve", action="store_true")
    p.add_argument("--scramble", action="store_true", help="evaluate with the hash-derived scramble and equal-energy sentences")
    p.add_argument("--posthoc_epochs", type=int, default=8)
    p.add_argument("--posthoc_train_n", type=int, default=120000)
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer, tok_src = load_bert_tokenizer(args.tokenizer_path)
    if tokenizer is None:
        raise RuntimeError("Tokenizer unavailable; bundle ./tokenizer or enable network.")

    cache_path = args.cache_path if os.path.isabs(args.cache_path) else os.path.join(ROOT_DIR, args.cache_path)
    all_ids = torch.load(cache_path, map_location="cpu", weights_only=True)
    train_tokens, srcs = eval_test_split(all_ids, args.num_sentences)
    del all_ids

    mpath = args.model_path if os.path.isabs(args.model_path) else os.path.join(ROOT_DIR, args.model_path)
    loaded = torch.load(mpath, map_location=device, weights_only=False)
    state_dict = loaded["model_state_dict"] if isinstance(loaded, dict) and "model_state_dict" in loaded else loaded
    has_sym_rot = any(k.startswith("sym_rot.") for k in state_dict)
    model = SecureDSCV3(vocab_size=tokenizer.vocab_size, symbol_rotation=has_sym_rot).to(device)
    model.load_state_dict(state_dict)
    model.eval()
    if args.scramble:
        torch.manual_seed(0)
        model.calibrate_scramble(train_tokens[:1000].to(device))
        print(f"[Eval V3] Scramble ON, sentence norm {model.sentence_norm:.4f}")
    print(f"[Eval V3] Loaded {mpath} on {device} (Tokenizer={tok_src})")

    kg128 = None
    kpath = args.keygen_ckpt if os.path.isabs(args.keygen_ckpt) else os.path.join(ROOT_DIR, args.keygen_ckpt)
    if os.path.exists(kpath):
        bundle = torch.load(kpath, map_location="cpu", weights_only=True)
        kg_key = "kg_iid_128" if args.rho_corr <= 0.0 and "kg_iid_128" in bundle else "kg_corr_128" if "kg_corr_128" in bundle else ("kg_odd_128" if "kg_odd_128" in bundle else None)
        if kg_key:
            kg128 = CSIKeyGeneratorV2Odd(64, 256, 128, quantize=True)
            kg128.load_state_dict(bundle[kg_key])
            kg128.eval()
            print(f"[Eval V3] Loaded {kg_key} <- {kpath}")

    if kg128 is None:
        print(f"[Warn] {kpath} missing: BCH modes will be SKIPPED. Run Stage 1 first.")
    modes = ["ideal_key", "zero_comm"] + (["bch_1probe", "bch_2probe", "3p_bch_lhl"] if kg128 is not None else [])
    results = {
        "model_path": mpath,
        "key_source": args.key_source,
        "rho_corr": args.rho_corr,
        "num_sentences": srcs.size(0),
        "symbol_rotation": has_sym_rot,
        "scramble": args.scramble,
        "sentence_norm": round(model.sentence_norm, 4),
        "alice_eval_batch_size": 128,
        "tokenization_note": "Greedy autoregressive decoding, scored up to the first [SEP]; test sentences absent from the training split; WordPiece subword tokens (bert-base-uncased) with [PAD]/[CLS]/[SEP] excluded.",
    }
    out_path = args.out_json if os.path.isabs(args.out_json) else os.path.join(ROOT_DIR, args.out_json)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)

    def save():
        """Called after every section, so a late failure cannot discard earlier results."""
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)

    results["snr_sweeps"] = eval_snr_modes(model, kg128, modes, srcs, tokenizer, args.snr_range, args.rho_corr, device)
    save()
    results["whitebox_key_sensitivity_12db"] = eval_whitebox_key_sensitivity(model, srcs, tokenizer, args.rho_corr, device, snr_db=12.0)
    save()
    results["correlated_eve_12db"] = eval_correlated_eve_v3(model, kg128, srcs, tokenizer, args.rho_corr, device, snr_db=12.0)
    save()
    results["hardware_profile"] = profile_clean_hardware(model, kg128, device)
    save()
    results["multi_seed_12db_3p_bch_lhl"] = {}

    # Multi-seed 12 dB stability check across 3 seeds [42, 123, 999]
    eval_mode_ms = "3p_bch_lhl" if kg128 is not None else "zero_comm"
    for s in [42, 123, 999]:
        results["multi_seed_12db_3p_bch_lhl"][str(s)] = eval_snr_modes(
            model, kg128, [eval_mode_ms], srcs[:200], tokenizer, [12], args.rho_corr, device, seed=s
        )[eval_mode_ms]["12"]

    # Random-seeded sample reconstructions (5 indices drawn cleanly via default_rng(42))
    rng_s = np.random.default_rng(42)
    sample_idx = sorted(rng_s.choice(min(200, srcs.size(0)), size=5, replace=False).tolist())
    s_toks = srcs[sample_idx]
    ka_s, kb_s = derive_mode_keys(eval_mode_ms, model, kg128, 5, 12.0, args.rho_corr, device, seed=42)
    kw_s = flip_k_bits(ka_s, 1, seed=99)
    with torch.no_grad():
        yb_s, ye_s = batched_alice_forward(model, s_toks, ka_s, 12.0, device)
        b_right = model.autoregressive_decode_with_key(yb_s, kb_s, s_toks.size(1), tokenizer.cls_token_id)
        b_1bit = model.autoregressive_decode_with_key(yb_s, kw_s, s_toks.size(1), tokenizer.cls_token_id)
        e_cotr = model.autoregressive_decode_eve(ye_s, s_toks.size(1), tokenizer.cls_token_id)
    results["random_samples_12db"] = [
        {
            "test_index": int(idx),
            "ref": tokenizer.decode(s_toks[j].tolist(), skip_special_tokens=True),
            "bob_reconciled": tokenizer.decode(b_right[j].tolist(), skip_special_tokens=True),
            "bob_1bit_flip_wrong_key": tokenizer.decode(b_1bit[j].tolist(), skip_special_tokens=True),
            "eve_cotrained": tokenizer.decode(e_cotr[j].tolist(), skip_special_tokens=True),
        }
        for j, idx in enumerate(sample_idx)
    ]
    save()

    if not args.skip_posthoc_eve:
        results["posthoc_strong_eve_12db"] = eval_posthoc_strong_eve(
            model,
            train_tokens,
            srcs,
            tokenizer,
            device,
            snr_db=12.0,
            eve_epochs=args.posthoc_epochs,
            train_subset_n=args.posthoc_train_n,
            key_source=args.key_source,
            rho_corr=args.rho_corr,
        )

    save()
    print(f"\n[Done] V3 Evaluation saved -> {out_path}")


if __name__ == "__main__":
    main()
