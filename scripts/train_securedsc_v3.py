"""
V3 Multi-GPU (DDP) / Single-GPU Training Script: SecureDSCV3 + Matched Ablations
=================================================================================
Supports single-GPU (`python scripts/train_securedsc_v3.py`) and Kaggle T4 x2 DDP
(`torchrun --nproc_per_node=2 scripts/train_securedsc_v3.py`).

Fixes all training & experimental flaws in V2:
  1. Uses KeyConditionedEncryptorV3 + KeyConditionedDecryptorV3 (no unkeyed bypass).
  2. Adds Phase 2 White-Box Wrong-Key Hinge penalty (50% random wrong keys + 50%
     1-to-8-bit near-key flips) directly into Alice+Bob joint updates.
  3. Trains on realistic correlated Rayleigh CSI (rho_corr=0.80) and empirical BCH
     exact-agreement distributions read dynamically from Stage 1 (`csi_keygen_v3_results.json`).
  4. Runs ALL ablations under ONE identical recipe (same AdamW/LR/epochs/SNRs/DDP):
       - V3_BCH_PI         (--key_source bch_lhl --scheduler_mode pi)
       - V3_BCH_FixedW     (--key_source bch_lhl --scheduler_mode fixed --fixed_w 3.0)
       - V3_IdealKey_FixedW (--key_source ideal  --scheduler_mode fixed --fixed_w 3.0)
       - V3_ZeroComm_PI    (--key_source zero_comm --scheduler_mode pi)
  5. Uses non-saturating anti-windup PI weight controller (`w_adv`, eve_floor=3.45).
"""

import argparse
import json
import math
import os
import random
import sys
import time

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.optim as optim

from evaluate import bleu_n
from scripts.csi_keygen_v3 import simulate_csi_torch
from scripts.model_v2 import cumulative_bleu4, load_bert_tokenizer
from scripts.model_v3 import SecureDSCV3, sample_wrong_keys_mixed
from scripts.refine_csi_keygen import CSIKeyGeneratorV2Odd
from scripts.v3_common import strip_after_sep, val_test_split
from scripts.train_securedsc_v2 import (
    build_warmup_cosine_scheduler,
    cross_entropy_loss,
    make_autocast,
    make_grad_scaler,
    resolve_amp_dtype,
)


DEFAULT_BCH_EXACT_RATES = {
    "bch_2p": {"0": 0.0, "3": 0.24, "6": 0.985, "9": 1.0, "12": 1.0, "15": 1.0},
    "bch_lhl": {"0": 0.0, "3": 0.20, "6": 0.96, "9": 1.0, "12": 1.0, "15": 1.0},
    "bch_1p": {"0": 0.0, "3": 0.005, "6": 0.11, "9": 0.77, "12": 0.995, "15": 1.0},
}


def load_bch_rate_table(keygen_json_path: str, key_source: str) -> dict:
    fallback = DEFAULT_BCH_EXACT_RATES.get(key_source, DEFAULT_BCH_EXACT_RATES["bch_lhl"])
    resolved = keygen_json_path if os.path.isabs(keygen_json_path) else os.path.join(ROOT_DIR, keygen_json_path)
    if not os.path.exists(resolved):
        print(f"[Warn] {resolved} not found: using hard-coded default BCH rates, NOT measured ones.")
        return {float(k): float(v) for k, v in fallback.items()}
    try:
        with open(resolved, "r", encoding="utf-8") as f:
            data = json.load(f)
        rec = data.get("reconciled_corr", {})
        mode_map = {"bch_1p": "1P_BCH", "bch_2p": "2P_BCH", "bch_lhl": "3P_BCH_LHL"}
        entry = rec.get(mode_map.get(key_source, "3P_BCH_LHL"), {}).get("snr_sweep_2000", {})
        if entry:
            return {float(k): float(v["exact_pct"]) / 100.0 for k, v in entry.items()}
    except (ValueError, KeyError, TypeError) as exc:
        print(f"[Warn] Could not parse {resolved}: {exc!r}")
    print("[Warn] Using hard-coded default BCH rates, NOT measured ones.")
    return {float(k): float(v) for k, v in fallback.items()}


def interpolate_rate(rate_dict: dict, snr_db: float) -> float:
    keys = sorted(rate_dict.keys())
    if snr_db <= keys[0]:
        return rate_dict[keys[0]]
    if snr_db >= keys[-1]:
        return rate_dict[keys[-1]]
    for k0, k1 in zip(keys[:-1], keys[1:]):
        if k0 <= snr_db <= k1:
            t = (snr_db - k0) / max(1e-6, (k1 - k0))
            return (1.0 - t) * rate_dict[k0] + t * rate_dict[k1]
    return 1.0


def per_sentence_ce(logits, targets):
    """Mean CE per sentence over non-PAD targets, shape (B,)."""
    nll = -logits.float().gather(-1, targets.unsqueeze(-1)).squeeze(-1)
    keep = (targets != 0).float()
    return (nll * keep).sum(dim=1) / keep.sum(dim=1).clamp_min(1.0)


def generate_batch_keys(model, h_alice, h_bob, snr_db: float, key_source: str, bch_rates: dict, training: bool = False):
    """
    Produces (key_a, key_b) in {-1, +1}^64 according to key_source.

    training=True returns matched keys for reconciled modes: a failed reconciliation is a
    discarded session, never a training target. Teaching Bob to decode with a random key is
    what made V2 ignore the key.
    """
    B = h_alice.size(0)
    dev = h_alice.device
    if key_source == "ideal":
        ka = torch.sign(torch.randn(B, model.key_dim, device=dev))
        ka = torch.where(ka == 0, torch.ones_like(ka), ka)
        return ka, ka.clone()
    if key_source == "zero_comm":
        ka = model.csi_key_gen(h_alice)
        kb = model.csi_key_gen(h_bob)
        return ka, kb

    # Reconciled BCH (+ Toeplitz) distribution: uniform random key bits matching at p_exact(snr)
    p_exact = interpolate_rate(bch_rates, snr_db)
    with torch.no_grad():
        ka = torch.sign(torch.randn(B, model.key_dim, device=dev))
        ka = torch.where(ka == 0, torch.ones_like(ka), ka)
        if training or p_exact >= 0.9999:
            return ka, ka.clone()
        keep = (torch.rand(B, 1, device=dev) < p_exact).float()
        rand_b = torch.sign(torch.randn_like(ka))
        rand_b = torch.where(rand_b == 0, torch.ones_like(rand_b), rand_b)
        kb = keep * ka + (1.0 - keep) * rand_b
    return ka, kb


def sync_gradients_ddp(params, world_size: int):
    if world_size <= 1:
        return
    grads = []
    for p in params:
        if p.grad is None:
            p.grad = torch.zeros_like(p.data)
        grads.append(p.grad)
    if not grads:
        return
    try:
        from torch._utils import _flatten_dense_tensors, _unflatten_dense_tensors

        flat = _flatten_dense_tensors(grads)
        dist.all_reduce(flat, op=dist.ReduceOp.SUM)
        flat.div_(float(world_size))
        for g, synced in zip(grads, _unflatten_dense_tensors(flat, grads)):
            g.copy_(synced)
    except Exception:
        for g in grads:
            dist.all_reduce(g, op=dist.ReduceOp.SUM)
            g.div_(float(world_size))


@torch.no_grad()
def quick_validate_v3(model, val_tokens, tokenizer, snr_db: float, key_source: str, rho_corr: float, bch_rates: dict, device: torch.device, max_sents: int = 64):
    """Validates right-key Bob, white-box wrong-key Bob, and Eve at 12 dB."""
    model.eval()
    subset = val_tokens[:max_sents].to(device)
    ha, hb, _ = simulate_csi_torch(subset.size(0), csi_dim=64, snr_db=snr_db, rho_corr=rho_corr, device=device)
    ka, kb = generate_batch_keys(model, ha, hb, snr_db, key_source, bch_rates)
    kw = sample_wrong_keys_mixed(ka, near_flip_prob=0.0 if key_source == "zero_comm" else 0.5)

    bob_log, eve_log, y_hat, y_bar = model.forward_with_keys(subset, subset[:, :-1], ka, kb, snr_db=snr_db)
    wk_log = model.forward_bob_with_key(y_hat, kw, subset[:, :-1])

    val_bob_ce = float(cross_entropy_loss(bob_log, subset[:, 1:]).item())
    val_wk_ce = float(cross_entropy_loss(wk_log, subset[:, 1:]).item())
    val_eve_ce = float(cross_entropy_loss(eve_log, subset[:, 1:]).item())
    metrics = {
        "val_bob_ce": round(val_bob_ce, 4),
        "val_wk_ce": round(val_wk_ce, 4),
        "val_eve_ce": round(val_eve_ce, 4),
    }

    if tokenizer is not None:
        sos = tokenizer.cls_token_id
        special = {"[PAD]", "[CLS]", "[SEP]"}
        yb_cat, ye_cat = model.forward_alice_with_key(subset, ka, snr_db=snr_db)
        bob_tok = model.autoregressive_decode_with_key(yb_cat, kb, max_len=subset.size(1), sos_token=sos)
        wk_tok = model.autoregressive_decode_with_key(yb_cat, kw, max_len=subset.size(1), sos_token=sos)
        eve_tok = model.autoregressive_decode_eve(ye_cat, max_len=subset.size(1), sos_token=sos)

        b_c4, w_c4, e_c4, b_1g = [], [], [], []
        bob_tok, wk_tok, eve_tok = [strip_after_sep(t, tokenizer.sep_token_id) for t in (bob_tok, wk_tok, eve_tok)]
        for i in range(subset.size(0)):
            rw = [w for w in tokenizer.convert_ids_to_tokens(subset[i].tolist()) if w not in special]
            if not rw:
                continue
            bw = [w for w in tokenizer.convert_ids_to_tokens(bob_tok[i].tolist()) if w not in special]
            ww = [w for w in tokenizer.convert_ids_to_tokens(wk_tok[i].tolist()) if w not in special]
            ew = [w for w in tokenizer.convert_ids_to_tokens(eve_tok[i].tolist()) if w not in special]
            b_1g.append(bleu_n(bw, rw, 1))
            b_c4.append(cumulative_bleu4(bw, rw))
            w_c4.append(cumulative_bleu4(ww, rw))
            e_c4.append(cumulative_bleu4(ew, rw))

        metrics["val_bob_1g"] = round(sum(b_1g) / max(1, len(b_1g)), 4)
        metrics["val_bob_c4"] = round(sum(b_c4) / max(1, len(b_c4)), 4)
        metrics["val_wk_c4"] = round(sum(w_c4) / max(1, len(w_c4)), 4)
        metrics["val_eve_c4"] = round(sum(e_c4) / max(1, len(e_c4)), 4)
    return metrics


def train(args):
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    rank = int(os.environ.get("RANK", "0"))
    is_master = rank == 0

    if world_size > 1:
        dist.init_process_group(backend="nccl")
        torch.cuda.set_device(local_rank)
        device = torch.device(f"cuda:{local_rank}")
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        if hasattr(torch, "set_float32_matmul_precision"):
            torch.set_float32_matmul_precision("high")

    torch.manual_seed(args.seed + rank)
    random.seed(args.seed + rank)
    amp_dtype, use_scaler = resolve_amp_dtype(device, args.amp)

    tokenizer, tok_src = load_bert_tokenizer(args.tokenizer_path)
    vocab_size = tokenizer.vocab_size if tokenizer is not None else args.vocab_size

    cache_path = args.cache_path if os.path.isabs(args.cache_path) else os.path.join(ROOT_DIR, args.cache_path)
    all_ids = torch.load(cache_path, map_location="cpu", weights_only=True)
    # Checkpoint selection uses sentences disjoint from the reported test set.
    train_tokens, val_tokens = val_test_split(all_ids, args.val_sentences)
    del all_ids

    if device.type == "cuda" and torch.cuda.get_device_properties(device).total_memory >= int(8e9):
        train_tokens = train_tokens.to(device)

    rho_corr = 0.0 if args.channel_mode == "iid" else float(args.rho_corr)
    bch_rates = load_bch_rate_table(args.keygen_json, args.key_source)

    if is_master:
        print(
            f"[V3 Setup] Run={args.run_name} | GPUs={world_size} | AMP={amp_dtype} | Epochs={args.epochs} "
            f"| GlobalBS={args.batch_size} | KeySrc={args.key_source} | Sched={args.scheduler_mode}(w={args.fixed_w}) "
            f"| CSI={args.channel_mode}(rho={rho_corr}) | Tok={tok_src}"
        )
        print(f"[BCH Rates] {bch_rates}")

    model = SecureDSCV3(
        vocab_size=vocab_size,
        d_model=128,
        channel_dim=16,
        csi_dim=64,
        key_dim=64,
        key_hidden_dim=256,
        nhead=8,
        num_layers=4,
        scheduler_mode=args.scheduler_mode,
        target_gap=args.target_gap,
        eve_floor=args.eve_floor,
        fixed_w=args.fixed_w,
        symbol_rotation=not args.no_symbol_rotation,
    ).to(device)

    # Load frozen pre-trained keygen checkpoint
    kg_loaded = False
    if args.keygen_ckpt:
        kg_path = args.keygen_ckpt if os.path.isabs(args.keygen_ckpt) else os.path.join(ROOT_DIR, args.keygen_ckpt)
        if os.path.exists(kg_path):
            bundle = torch.load(kg_path, map_location="cpu", weights_only=True)
            kg_key = "kg_iid_64" if args.channel_mode == "iid" and "kg_iid_64" in bundle else ("kg_corr_64" if "kg_corr_64" in bundle else "kg_odd_64")
            if kg_key in bundle:
                model.csi_key_gen.load_state_dict(bundle[kg_key])
                kg_loaded = True
                if is_master:
                    print(f"[Init] Loaded keygen '{kg_key}' <- {kg_path}")

    if not kg_loaded:
        if args.key_source == "zero_comm" and not args.smoke_test:
            raise FileNotFoundError(f"key_source=zero_comm needs a trained keygen; none loaded from '{args.keygen_ckpt}'. Run Stage 1 first.")
        if is_master:
            print("[Warn] No trained keygen loaded; csi_key_gen is random (zero_comm evaluation will be meaningless).")

    for p in model.csi_key_gen.parameters():
        p.requires_grad = False

    if world_size > 1:
        for p in model.parameters():
            dist.broadcast(p.data, src=0)

    ab_params = [p for n, p in model.named_parameters() if not n.startswith("eve_") and p.requires_grad]
    phase1_params = [
        p for n, p in model.named_parameters()
        if not n.startswith(("eve_", "ch_encoder.", "ch_decoder.")) and p.requires_grad
    ]
    sem_only_params = [p for n, p in model.named_parameters() if (n.startswith("sem_encoder.") or n.startswith("sem_decoder.")) and p.requires_grad]
    eve_params = [p for n, p in model.named_parameters() if n.startswith("eve_") and p.requires_grad]

    opt_ab = optim.AdamW(ab_params, lr=args.lr, betas=(0.9, 0.98), weight_decay=0.01)
    opt_eve = optim.AdamW(eve_params, lr=args.lr, betas=(0.9, 0.98), weight_decay=0.01)
    lr_sched_ab = build_warmup_cosine_scheduler(opt_ab, args.epochs, warmup_epochs=args.warmup_epochs)
    lr_sched_eve = build_warmup_cosine_scheduler(opt_eve, args.epochs, warmup_epochs=args.warmup_epochs)
    scaler_ab = make_grad_scaler(device, enabled=use_scaler)
    scaler_eve = make_grad_scaler(device, enabled=use_scaler)

    if args.smoke_test and not args.run_name.endswith("SmokeTest"):
        args.run_name += "_SmokeTest"  # never let an 8-step run be picked up by --resume
    out_dir = args.out_dir if os.path.isabs(args.out_dir) else os.path.join(ROOT_DIR, args.out_dir)
    if is_master:
        os.makedirs(out_dir, exist_ok=True)
    if world_size > 1:
        dist.barrier()

    ckpt_path = os.path.join(out_dir, f"{args.run_name}_checkpoint_latest.pt")
    best_path = os.path.join(out_dir, f"{args.run_name}_best.pt")
    final_path = os.path.join(out_dir, f"{args.run_name}.pt")
    hist_path = os.path.join(out_dir, f"{args.run_name}_history.json")

    history = {
        "loss_bob": [],
        "loss_eve": [],
        "loss_wk": [],
        "w_adv": [],
        "tau_e": [],
        "gap": [],
        "lr": [],
        "val_epochs": [],
        "val_metrics": [],
        "epoch_seconds": [],
        "config": vars(args),
    }
    start_epoch = 1
    best_score = -1e9

    if args.resume and os.path.exists(ckpt_path):
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        opt_ab.load_state_dict(ckpt["opt_ab_state_dict"])
        opt_eve.load_state_dict(ckpt["opt_eve_state_dict"])
        if "lr_ab_state_dict" in ckpt:
            lr_sched_ab.load_state_dict(ckpt["lr_ab_state_dict"])
            lr_sched_eve.load_state_dict(ckpt["lr_eve_state_dict"])
        if "scaler_ab_state_dict" in ckpt:
            scaler_ab.load_state_dict(ckpt["scaler_ab_state_dict"])
            scaler_eve.load_state_dict(ckpt["scaler_eve_state_dict"])
        model.weight_sched.load_state_dict(ckpt["weight_sched_state"])
        history = ckpt["history"]
        best_score = ckpt.get("best_score", -1e9)
        start_epoch = ckpt["epoch"] + 1
        if is_master:
            print(f"[Resume] {args.run_name} from epoch {start_epoch} (best_score={best_score:.4f})")

    n_train = train_tokens.size(0)
    per_gpu_bs = max(1, args.batch_size // world_size)
    steps_per_epoch = n_train // (per_gpu_bs * world_size)
    if args.smoke_test:
        steps_per_epoch = min(8, steps_per_epoch)
        start_epoch = 1
        end_epoch = 1
        if is_master:
            print(f"[SMOKE TEST] Running {steps_per_epoch} global steps across {world_size} GPU(s)...")
    else:
        end_epoch = args.epochs

    if is_master:
        print(f"\n{'Ep':>4} | {'L_Bob':>7} | {'L_Wk':>7} | {'L_Eve':>7} | {'Gap':>6} | {'TauE':>5} | {'W_adv':>5} | {'LR':>8} | {'Sec':>6}")
        print("-" * 78)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    t_run = time.perf_counter()
    last_epoch = start_epoch - 1
    for epoch in range(start_epoch, end_epoch + 1):
        t_ep = time.perf_counter()
        model.train()
        ep_bob = ep_eve = ep_wk = 0.0
        n_adv = 0

        # Identical epoch shuffle on all ranks, then slice disjoint rank shard
        g_ep = torch.Generator().manual_seed(args.seed * 1000 + epoch)
        perm = torch.randperm(n_train, generator=g_ep).to(train_tokens.device)

        use_2phase = epoch > args.phase0_epochs
        for step_idx in range(steps_per_epoch):
            base = step_idx * (per_gpu_bs * world_size) + rank * per_gpu_bs
            batch = train_tokens[perm[base : base + per_gpu_bs]]
            if batch.device != device:
                batch = batch.to(device, non_blocking=True)
            src = tgt = batch
            B = src.size(0)
            mb = max(1, min(args.micro_batch, B))
            snr_db = args.train_snrs[step_idx % len(args.train_snrs)]

            ha, hb, _ = simulate_csi_torch(B, csi_dim=64, snr_db=snr_db, rho_corr=rho_corr, device=device)
            phase = (2 if (step_idx % 2 == 0) else 3) if use_2phase else (step_idx % 4)

            if phase == 0:
                opt_ab.zero_grad(set_to_none=True)
                for s0 in range(0, B, mb):
                    s1 = min(s0 + mb, B)
                    wt = (s1 - s0) / float(B)
                    sm, tm = src[s0:s1], tgt[s0:s1]
                    with make_autocast(device, amp_dtype):
                        sem_feat = model.sem_encoder(sm)
                        sem_out = model.sem_decoder(sem_feat, tm[:, :-1])
                        loss = cross_entropy_loss(sem_out, tm[:, 1:]) * wt
                    scaler_ab.scale(loss).backward()
                sync_gradients_ddp(sem_only_params, world_size)
                scaler_ab.unscale_(opt_ab)
                torch.nn.utils.clip_grad_norm_(sem_only_params, max_norm=1.0)
                scaler_ab.step(opt_ab)
                scaler_ab.update()

            elif phase == 1:
                opt_ab.zero_grad(set_to_none=True)
                for s0 in range(0, B, mb):
                    s1 = min(s0 + mb, B)
                    wt = (s1 - s0) / float(B)
                    sm, tm = src[s0:s1], tgt[s0:s1]
                    ka, kb = generate_batch_keys(model, ha[s0:s1], hb[s0:s1], snr_db, args.key_source, bch_rates, training=True)
                    with make_autocast(device, amp_dtype):
                        feat = model.sem_encoder(sm)
                        cipher = model.encryptor(feat, ka, model._key_embedding(ka))
                        dec = model.decryptor(cipher, kb, model._key_embedding(kb))
                        loss = cross_entropy_loss(model.sem_decoder(dec, tm[:, :-1]), tm[:, 1:]) * wt
                    scaler_ab.scale(loss).backward()
                sync_gradients_ddp(phase1_params, world_size)
                scaler_ab.unscale_(opt_ab)
                torch.nn.utils.clip_grad_norm_(phase1_params, max_norm=1.0)
                scaler_ab.step(opt_ab)
                scaler_ab.update()

            elif phase == 2:
                opt_ab.zero_grad(set_to_none=True)
                for ep_p in eve_params:
                    ep_p.requires_grad_(False)
                b_bob = b_eve = b_wk = 0.0
                near_p = 0.0 if args.key_source == "zero_comm" else args.wk_near_prob
                for s0 in range(0, B, mb):
                    s1 = min(s0 + mb, B)
                    wt = (s1 - s0) / float(B)
                    sm, tm = src[s0:s1], tgt[s0:s1]
                    ka, kb = generate_batch_keys(model, ha[s0:s1], hb[s0:s1], snr_db, args.key_source, bch_rates, training=True)
                    kw = sample_wrong_keys_mixed(ka, near_flip_prob=near_p)
                    with make_autocast(device, amp_dtype):
                        bob_log, eve_log, y_hat, _ = model.forward_with_keys(sm, tm[:, :-1], ka, kb, snr_db=snr_db)
                        l_bob = cross_entropy_loss(bob_log, tm[:, 1:])
                        l_eve = cross_entropy_loss(eve_log, tm[:, 1:])
                        wk_log = model.forward_bob_with_key(y_hat, kw, tm[:, :-1])
                        l_wk = per_sentence_ce(wk_log, tm[:, 1:])
                        l_joint = model.weight_sched.joint_loss(
                            l_bob.float(), l_eve.float(), loss_bob_wrong=l_wk, wk_weight=args.wk_weight, wk_tau=args.wk_tau
                        ) * wt
                    scaler_ab.scale(l_joint).backward()
                    b_bob += float(l_bob.item()) * wt
                    b_eve += float(l_eve.item()) * wt
                    b_wk += float(l_wk.mean().item()) * wt
                for ep_p in eve_params:
                    ep_p.requires_grad_(True)
                sync_gradients_ddp(ab_params, world_size)
                scaler_ab.unscale_(opt_ab)
                torch.nn.utils.clip_grad_norm_(ab_params, max_norm=1.0)
                scaler_ab.step(opt_ab)
                scaler_ab.update()
                ep_bob += b_bob
                ep_eve += b_eve
                ep_wk += b_wk
                n_adv += 1

            else:
                opt_eve.zero_grad(set_to_none=True)
                for s0 in range(0, B, mb):
                    s1 = min(s0 + mb, B)
                    mB = s1 - s0
                    wt = mB / float(B)
                    sm, tm = src[s0:s1], tgt[s0:s1]
                    ka, _ = generate_batch_keys(model, ha[s0:s1], hb[s0:s1], snr_db, args.key_source, bch_rates, training=True)
                    with torch.no_grad():
                        with make_autocast(device, amp_dtype):
                            _, y_bar = model.forward_alice_with_key(sm, ka, snr_db=snr_db)
                    rnd_k = torch.sign(torch.randn(mB, model.key_dim, device=device))
                    rnd_k = torch.where(rnd_k == 0, torch.ones_like(rnd_k), rnd_k)
                    with make_autocast(device, amp_dtype):
                        eve_log = model.forward_eve(y_bar, tm[:, :-1], rnd_k)
                        loss_e = cross_entropy_loss(eve_log, tm[:, 1:]) * wt
                    scaler_eve.scale(loss_e).backward()
                sync_gradients_ddp(eve_params, world_size)
                scaler_eve.unscale_(opt_eve)
                torch.nn.utils.clip_grad_norm_(eve_params, max_norm=1.0)
                scaler_eve.step(opt_eve)
                scaler_eve.update()

        cur_lr = float(opt_ab.param_groups[0]["lr"])
        lr_sched_ab.step()
        lr_sched_eve.step()

        avg_bob = ep_bob / max(1, n_adv)
        avg_eve = ep_eve / max(1, n_adv)
        avg_wk = ep_wk / max(1, n_adv)
        if world_size > 1:
            t_stats = torch.tensor([avg_bob, avg_eve, avg_wk], device=device, dtype=torch.float64)
            dist.all_reduce(t_stats, op=dist.ReduceOp.SUM)
            t_stats.div_(float(world_size))
            avg_bob, avg_eve, avg_wk = [float(x) for x in t_stats.tolist()]

        new_w = model.weight_sched.step(avg_bob, avg_eve)
        tau_e = model.weight_sched.get_tau_e()
        gap = avg_eve - avg_bob
        ep_sec = time.perf_counter() - t_ep

        if is_master:
            history["loss_bob"].append(round(avg_bob, 4))
            history["loss_eve"].append(round(avg_eve, 4))
            history["loss_wk"].append(round(avg_wk, 4))
            history["w_adv"].append(round(new_w, 4))
            history["tau_e"].append(round(tau_e, 4))
            history["gap"].append(round(gap, 4))
            history["lr"].append(round(cur_lr, 7))
            history["epoch_seconds"].append(round(ep_sec, 2))
            print(f"{epoch:>4} | {avg_bob:>7.4f} | {avg_wk:>7.4f} | {avg_eve:>7.4f} | {gap:>6.3f} | {tau_e:>5.2f} | {new_w:>5.2f} | {cur_lr:>8.2e} | {ep_sec:>6.1f}")

            if args.eval_every > 0 and (epoch % args.eval_every == 0 or epoch == end_epoch) and not args.smoke_test:
                val = quick_validate_v3(model, val_tokens, tokenizer, 12.0, args.key_source, rho_corr, bch_rates, device, max_sents=args.val_sentences)
                history["val_epochs"].append(epoch)
                history["val_metrics"].append(val)
                print(f"  [Val @ 12dB] {val}")
                if "val_bob_c4" in val:
                    score = val["val_bob_c4"] - 2.5 * max(0.0, val["val_wk_c4"] - 0.12) - 5.0 * max(0.0, val["val_eve_c4"] - 0.03)
                else:
                    score = -val["val_bob_ce"] - 2.0 * max(0.0, 4.0 - val["val_wk_ce"])
                if score > best_score:
                    best_score = score
                    torch.save(model.state_dict(), best_path)
                    print(f"  [Best] Saved -> {best_path} (score={best_score:.4f})")

            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "opt_ab_state_dict": opt_ab.state_dict(),
                    "opt_eve_state_dict": opt_eve.state_dict(),
                    "lr_ab_state_dict": lr_sched_ab.state_dict(),
                    "lr_eve_state_dict": lr_sched_eve.state_dict(),
                    "scaler_ab_state_dict": scaler_ab.state_dict(),
                    "scaler_eve_state_dict": scaler_eve.state_dict(),
                    "weight_sched_state": model.weight_sched.state_dict(),
                    "history": history,
                    "best_score": best_score,
                },
                ckpt_path,
            )
            if not args.smoke_test:
                with open(hist_path, "w", encoding="utf-8") as f:
                    json.dump(history, f, indent=2)

        last_epoch = epoch
        # Stop cleanly before Kaggle kills the session; --resume continues from checkpoint_latest.
        stop = torch.tensor([0.0], device=device)
        elapsed = time.perf_counter() - t_run
        if args.max_hours > 0 and elapsed + 1.1 * (time.perf_counter() - t_ep) > args.max_hours * 3600.0:
            stop.fill_(1.0)
        if world_size > 1:
            dist.broadcast(stop, src=0)
        if stop.item() > 0 and epoch < end_epoch:
            if is_master:
                print(f"[Time budget] Stopped after epoch {epoch}/{end_epoch}. Re-run with --resume to continue.")
            break

    if is_master:
        if last_epoch < end_epoch:
            pass  # incomplete run: checkpoint_latest holds the state, do not publish final weights
        elif args.smoke_test:
            if device.type == "cuda":
                peak_gb = torch.cuda.max_memory_allocated(device) / (1024.0 ** 3)
                print(f"[SMOKE TEST PASSED] Peak VRAM/GPU={peak_gb:.2f} GB | {steps_per_epoch} steps in {history['epoch_seconds'][-1]}s.")
            else:
                print(f"[SMOKE TEST PASSED] CPU check in {history['epoch_seconds'][-1]}s.")
        else:
            torch.save(model.state_dict(), final_path)
            with open(hist_path, "w", encoding="utf-8") as f:
                json.dump(history, f, indent=2)
            print(f"\n[Done] Final weights -> {final_path} | History -> {hist_path}")

    if world_size > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Train SecureDSCV3 on T4 x2 / Single GPU")
    p.add_argument("--run_name", type=str, default="V3_BCH_PI")
    p.add_argument("--key_source", choices=["ideal", "bch_lhl", "bch_2p", "zero_comm"], default="bch_lhl")
    p.add_argument("--scheduler_mode", choices=["pi", "fixed"], default="pi")
    p.add_argument("--fixed_w", type=float, default=3.0)
    p.add_argument("--channel_mode", choices=["corr_ofdm", "iid"], default="corr_ofdm")
    p.add_argument("--rho_corr", type=float, default=0.80)
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--phase0_epochs", type=int, default=4, help="Initial plaintext bootstrap epochs before 3-phase loop")
    p.add_argument("--batch_size", type=int, default=1024)
    p.add_argument("--micro_batch", type=int, default=256)
    p.add_argument("--lr", type=float, default=4.0e-4)
    p.add_argument("--warmup_epochs", type=int, default=2)
    p.add_argument("--train_snrs", type=float, nargs="+", default=[9.0, 12.0, 15.0])
    p.add_argument("--target_gap", type=float, default=3.05)
    p.add_argument("--eve_floor", type=float, default=3.45)
    p.add_argument("--wk_weight", type=float, default=0.60, help="White-box wrong-key hinge penalty weight")
    p.add_argument("--wk_tau", type=float, default=3.60, help="Target CE floor for wrong-key Bob rejection")
    p.add_argument("--wk_near_prob", type=float, default=0.50, help="Fraction of wrong keys that flip 1-8 bits of k_A")
    p.add_argument("--keygen_ckpt", type=str, default="results/v3/csi_keygen_v3.pt")
    p.add_argument("--keygen_json", type=str, default="results/v3/csi_keygen_v3_results.json")
    p.add_argument("--cache_path", type=str, default="europarl_cache_seqlen20.pt")
    p.add_argument("--tokenizer_path", type=str, default="")
    p.add_argument("--out_dir", type=str, default="results/v3")
    p.add_argument("--amp", choices=["auto", "bf16", "fp16", "none"], default="auto")
    p.add_argument("--eval_every", type=int, default=10)
    p.add_argument("--val_sentences", type=int, default=64)
    p.add_argument("--vocab_size", type=int, default=30522)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--no_symbol_rotation", action="store_true", help="Original V3 cipher: feature rotations only, wide init")
    p.add_argument("--smoke_test", action="store_true")
    p.add_argument("--max_hours", type=float, default=0.0, help="Stop cleanly before this many hours of training (0 = off)")
    train(p.parse_args())
