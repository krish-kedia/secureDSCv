"""
Step 2 Cloud/GPU Training Script: Enhanced SecureDSCV2
====================================================
Integrates:
  - Step 1: CSIKeyGeneratorV2Odd (antipodal odd symmetry, STE binarization,
            bit-level decorrelation, optional warm-start from results/csi_keygen_v2_refined.pt)
  - Step 2: DecoupledAdaptiveLambdaScheduler (one-sided hinge + deadzone PI controller,
            fixing Model D's downward Eve loss pull and target_gap=1.5 collapse)

Supports:
  - Mixed precision AMP (auto-selects bf16 on Ampere+ or fp16+GradScaler on T4/V100/P100)
  - Multi-SNR or fixed-SNR training (--train_snrs 9 12 15 or --train_snrs 12)
  - Key training modes: zero_comm (default pure CSI) or hybrid_bch (zero_comm + BCH-rate keys)
  - Optional warm-start from Model B (securedsc_model_B.pt) for fast 15-30 epoch convergence
  - Periodic test-split validation logging + best checkpoint saving + safe resume
  - Smoke-test mode (--smoke_test) for 10-second verification on any remote machine

DO NOT run full epochs on low-power CPU; run on NVIDIA GPU (Colab / Kaggle / Cloud VM).

Example cloud usage (Warm-Start ~20-30 min on T4):
    python scripts/train_securedsc_v2.py --init_checkpoint securedsc_model_B.pt --epochs 25 --eval_every 5

Example cloud usage (From Scratch ~100 epochs):
    python scripts/train_securedsc_v2.py --epochs 100 --train_snrs 9 12 15 --eval_every 5
"""

import argparse
import contextlib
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
import torch.nn as nn
import torch.optim as optim

from evaluate import bleu_n
from model import CSIKeyGenerator
from scripts.model_v2 import SecureDSCV2, cumulative_bleu4, load_bert_tokenizer
from scripts.refine_csi_keygen import CSIKeyGeneratorV2Odd


# Empirical 1-Probe BCH+Chase exact 64-bit KAR measured in Step 1 (for hybrid_bch mode)
EMPIRICAL_1P_BCH_EXACT_RATES = {
    0.0: 0.000,
    3.0: 0.000,
    6.0: 0.108,
    9.0: 0.7785,
    12.0: 0.995,
    15.0: 1.000,
}


def cross_entropy_loss(logits, targets):
    B, L, V = logits.shape
    return nn.NLLLoss(ignore_index=0)(logits.reshape(B * L, V), targets.reshape(B * L))


def make_autocast(device: torch.device, amp_dtype):
    if device.type != "cuda" or amp_dtype is None:
        return contextlib.nullcontext()
    if hasattr(torch, "amp") and hasattr(torch.amp, "autocast"):
        return torch.amp.autocast("cuda", dtype=amp_dtype, enabled=True)
    return torch.cuda.amp.autocast(dtype=amp_dtype, enabled=True)


def make_grad_scaler(device: torch.device, enabled: bool):
    if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
        return torch.amp.GradScaler("cuda", enabled=enabled)
    return torch.cuda.amp.GradScaler(enabled=enabled)


def resolve_amp_dtype(device: torch.device, amp_flag: str):
    if device.type != "cuda" or amp_flag == "none":
        return None, False
    if amp_flag == "bf16":
        return torch.bfloat16, False
    if amp_flag == "fp16":
        return torch.float16, True
    # auto
    major, _ = torch.cuda.get_device_capability(device)
    if major >= 8 and torch.cuda.is_bf16_supported():
        return torch.bfloat16, False
    return torch.float16, True


def _interpolated_1p_bch_rate(snr_db: float) -> float:
    keys = sorted(EMPIRICAL_1P_BCH_EXACT_RATES.keys())
    if snr_db <= keys[0]:
        return EMPIRICAL_1P_BCH_EXACT_RATES[keys[0]]
    if snr_db >= keys[-1]:
        return EMPIRICAL_1P_BCH_EXACT_RATES[keys[-1]]
    for k0, k1 in zip(keys[:-1], keys[1:]):
        if k0 <= snr_db <= k1:
            t = (snr_db - k0) / (k1 - k0)
            return (1.0 - t) * EMPIRICAL_1P_BCH_EXACT_RATES[k0] + t * EMPIRICAL_1P_BCH_EXACT_RATES[k1]
    return 0.995


def generate_training_keys(model, h_alice, h_bob, snr_db: float, key_mode: str, bch_mix_prob: float):
    """
    Produces (key_a, key_b, soft_a, soft_b, used_raw_kg) for Phase 1 & Phase 2.
    CSI key generator executes in FP32 to preserve numerical precision on complex tensors.
    """
    soft_a = model.csi_key_gen.forward_raw(h_alice)
    soft_b = model.csi_key_gen.forward_raw(h_bob)

    if key_mode == "zero_comm" or (key_mode == "hybrid_bch" and random.random() > bch_mix_prob):
        key_a = model.csi_key_gen(h_alice)
        key_b = model.csi_key_gen(h_bob)
        return key_a, key_b, soft_a, soft_b, True

    # Simulate exact BCH+Toeplitz key distribution: uniform {-1,+1}^64 matching with Step 1 rate
    with torch.no_grad():
        hard_a = torch.sign(soft_a.detach())
        hard_a = torch.where(hard_a == 0, torch.ones_like(hard_a), hard_a)
        p_exact = _interpolated_1p_bch_rate(snr_db)
        keep_mask = (torch.rand(hard_a.size(0), 1, device=hard_a.device) < p_exact).float()
        rand_b = torch.sign(torch.randn_like(hard_a))
        rand_b = torch.where(rand_b == 0, torch.ones_like(rand_b), rand_b)
        hard_b = keep_mask * hard_a + (1.0 - keep_mask) * rand_b
    return hard_a, hard_b, soft_a, soft_b, False


def quick_validate(model, test_tokens, tokenizer, snr_db: float, device: torch.device, max_sents: int = 100):
    """Evaluate teacher-forced Bob/Eve loss, key bit agreement, and (if tokenizer ready) greedy BLEU."""
    model.eval()
    subset = test_tokens[:max_sents].to(device)
    with torch.no_grad():
        ha, hb, _ = CSIKeyGenerator.simulate_csi(subset.size(0), csi_dim=64, snr_db=snr_db, device=device)
        bob_log, eve_log, ka, kb = model(subset, subset[:, :-1], ha, hb, snr_db=snr_db)
        val_l_bob = float(cross_entropy_loss(bob_log, subset[:, 1:]).item())
        val_l_eve = float(cross_entropy_loss(eve_log, subset[:, 1:]).item())
        bit_kar = float(((ka > 0) == (kb > 0)).float().mean().item() * 100.0)

        metrics = {
            "val_loss_bob": round(val_l_bob, 4),
            "val_loss_eve": round(val_l_eve, 4),
            "val_bit_kar_pct": round(bit_kar, 2),
        }

        if tokenizer is not None:
            sos_token = tokenizer.cls_token_id
            special = {"[PAD]", "[CLS]", "[SEP]"}
            yb_list, ye_list = [], []
            for i in range(subset.size(0)):
                yb, ye, _ = model.forward_alice(subset[i : i + 1], ha[i : i + 1], snr_db=snr_db)
                yb_list.append(yb)
                ye_list.append(ye)
            yb_all = torch.cat(yb_list, dim=0)
            ye_all = torch.cat(ye_list, dim=0)
            bob_tok = model.autoregressive_decode(yb_all, hb, max_len=subset.size(1), sos_token=sos_token)
            eve_tok = model.autoregressive_decode_eve(ye_all, max_len=subset.size(1), sos_token=sos_token)

            bob_c4, eve_c4, bob_1g, eve_1g = [], [], [], []
            for i in range(subset.size(0)):
                rw = [w for w in tokenizer.convert_ids_to_tokens(subset[i].tolist()) if w not in special]
                if not rw:
                    continue
                bw = [w for w in tokenizer.convert_ids_to_tokens(bob_tok[i].tolist()) if w not in special]
                ew = [w for w in tokenizer.convert_ids_to_tokens(eve_tok[i].tolist()) if w not in special]
                bob_1g.append(bleu_n(bw, rw, 1))
                eve_1g.append(bleu_n(ew, rw, 1))
                bob_c4.append(cumulative_bleu4(bw, rw))
                eve_c4.append(cumulative_bleu4(ew, rw))

            metrics["val_bob_1g"] = round(sum(bob_1g) / max(1, len(bob_1g)), 4)
            metrics["val_bob_c4"] = round(sum(bob_c4) / max(1, len(bob_c4)), 4)
            metrics["val_eve_1g"] = round(sum(eve_1g) / max(1, len(eve_1g)), 4)
            metrics["val_eve_c4"] = round(sum(eve_c4) / max(1, len(eve_c4)), 4)

    return metrics


def build_warmup_cosine_scheduler(optimizer, total_epochs: int, warmup_epochs: int = 2, eta_min_ratio: float = 0.1):
    warmup = min(warmup_epochs, max(0, total_epochs - 1))

    def lr_lambda(epoch_idx: int) -> float:
        if warmup > 0 and epoch_idx < warmup:
            return 0.1 + 0.9 * (epoch_idx / warmup)
        progress = (epoch_idx - warmup) / max(1, total_epochs - warmup)
        progress = min(1.0, max(0.0, progress))
        return eta_min_ratio + (1.0 - eta_min_ratio) * 0.5 * (1.0 + math.cos(math.pi * progress))

    return optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)


def train(args):
    if args.epochs is None:
        args.epochs = 30 if args.init_checkpoint else 100
    if args.lr is None:
        if args.init_checkpoint:
            args.lr = 2.0e-4 if args.batch_size >= 1024 else 1.2e-4
        else:
            args.lr = 4.0e-4 if args.batch_size >= 1024 else 2.5e-4

    torch.manual_seed(args.seed)
    random.seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        if hasattr(torch, "set_float32_matmul_precision"):
            torch.set_float32_matmul_precision("high")
    amp_dtype, use_scaler = resolve_amp_dtype(device, args.amp)
    print(f"[Setup] Device={device} | AMP={amp_dtype} | Epochs={args.epochs} | BS={args.batch_size} | PeakLR={args.lr}")

    # Load tokenizer safely (offline local bundle / HF cache / online fallback)
    tokenizer, tok_src = load_bert_tokenizer(args.tokenizer_path)
    if tokenizer is not None:
        vocab_size = tokenizer.vocab_size
        print(f"[Setup] Tokenizer loaded from {tok_src} (vocab_size={vocab_size})")
    else:
        vocab_size = args.vocab_size
        print(f"[Setup] Offline fallback without tokenizer; using vocab_size={vocab_size}")

    cache_path = args.cache_path
    if not os.path.isabs(cache_path):
        cache_path = os.path.join(ROOT_DIR, cache_path)
    print(f"[Dataset] Loading pre-tokenized cache from {cache_path}...")
    all_ids = torch.load(cache_path, map_location="cpu", weights_only=True)
    print(f"[Dataset] Loaded {len(all_ids):,} samples (seq_len={all_ids.size(1)})")

    train_size = int(0.9 * len(all_ids))
    test_size = len(all_ids) - train_size
    train_subset, test_subset = torch.utils.data.random_split(
        range(len(all_ids)), [train_size, test_size], generator=torch.Generator().manual_seed(42)
    )
    train_tokens = all_ids[train_subset.indices].contiguous()
    test_tokens = all_ids[test_subset.indices].contiguous()
    del all_ids

    # Cache entire ~295MB token tensor directly on GPU when >=8GB VRAM to eliminate DataLoader IPC overhead
    if device.type == "cuda" and torch.cuda.get_device_properties(device).total_memory >= int(8e9):
        train_tokens = train_tokens.to(device)
        print(f"[Setup] Cached {train_size:,} train tokens directly in GPU VRAM (0 worker overhead)")
    elif device.type == "cuda":
        train_tokens = train_tokens.pin_memory()
    print(f"[Setup] Train samples={train_size:,} | Test samples={test_size:,}")

    # Model
    model = SecureDSCV2(
        vocab_size=vocab_size,
        d_model=128,
        channel_dim=16,
        csi_dim=64,
        key_dim=64,
        key_hidden_dim=256,
        nhead=8,
        num_layers=4,
        target_gap=args.target_gap,
        eve_floor=args.eve_floor,
    ).to(device)

    # Optional warm-start from Model B (or Model A) weights excluding csi_key_gen
    if args.init_checkpoint:
        init_path = args.init_checkpoint if os.path.isabs(args.init_checkpoint) else os.path.join(ROOT_DIR, args.init_checkpoint)
        if os.path.exists(init_path):
            state = torch.load(init_path, map_location="cpu", weights_only=True)
            compat = {k: v for k, v in state.items() if not k.startswith("csi_key_gen.")}
            missing, unexpected = model.load_state_dict(compat, strict=False)
            print(f"[Init] Warm-started non-keygen modules from {init_path} (missing={len(missing)}, unexpected={len(unexpected)})")
        else:
            print(f"[Warning] --init_checkpoint {init_path} not found; initializing randomly.")

    # Optional Step 1 pre-trained odd-symmetric keygen load
    if args.keygen_ckpt:
        kg_path = args.keygen_ckpt if os.path.isabs(args.keygen_ckpt) else os.path.join(ROOT_DIR, args.keygen_ckpt)
        if os.path.exists(kg_path):
            kg_bundle = torch.load(kg_path, map_location="cpu", weights_only=True)
            kg_key = "kg_odd_64" if "kg_odd_64" in kg_bundle else next(iter(kg_bundle.keys()))
            model.csi_key_gen.load_state_dict(kg_bundle[kg_key])
            print(f"[Init] Loaded Step 1 keygen ({kg_key}) from {kg_path}")
        else:
            print(f"[Warning] --keygen_ckpt {kg_path} not found; training keygen from scratch.")

    if args.freeze_keygen:
        for p in model.csi_key_gen.parameters():
            p.requires_grad = False
        print("[Init] Froze CSIKeyGeneratorV2Odd to strictly preserve Step 1 NIST & entropy properties.")

    # Optimizers with differential LR on keygen
    main_ab_params = [
        p for n, p in model.named_parameters()
        if not n.startswith("eve_") and not n.startswith("csi_key_gen.") and p.requires_grad
    ]
    kg_params = [
        p for n, p in model.named_parameters()
        if n.startswith("csi_key_gen.") and p.requires_grad
    ]
    eve_params = [p for n, p in model.named_parameters() if n.startswith("eve_") and p.requires_grad]

    ab_groups = [{"params": main_ab_params, "lr": args.lr}]
    if kg_params:
        ab_groups.append({"params": kg_params, "lr": args.lr * args.keygen_lr_scale})
    all_ab_params = main_ab_params + kg_params

    opt_ab = optim.Adam(ab_groups, lr=args.lr, betas=(0.9, 0.98), eps=1e-9)
    opt_eve = optim.Adam(eve_params, lr=args.lr, betas=(0.9, 0.98), eps=1e-9)
    lr_sched_ab = build_warmup_cosine_scheduler(opt_ab, args.epochs, warmup_epochs=args.warmup_epochs)
    lr_sched_eve = build_warmup_cosine_scheduler(opt_eve, args.epochs, warmup_epochs=args.warmup_epochs)
    scaler_ab = make_grad_scaler(device, enabled=use_scaler)
    scaler_eve = make_grad_scaler(device, enabled=use_scaler)

    out_dir = args.out_dir if os.path.isabs(args.out_dir) else os.path.join(ROOT_DIR, args.out_dir)
    os.makedirs(out_dir, exist_ok=True)
    ckpt_path = os.path.join(out_dir, "checkpoint_v2_latest.pt")
    best_path = os.path.join(out_dir, "securedsc_v2_best.pt")
    final_path = os.path.join(out_dir, "securedsc_v2.pt")
    hist_path = os.path.join(out_dir, "training_history_v2.json")

    history = {
        "loss_bob": [],
        "loss_eve": [],
        "loss_key": [],
        "lambda": [],
        "tau_e": [],
        "gap": [],
        "lr": [],
        "val_epochs": [],
        "val_metrics": [],
        "epoch_seconds": [],
        "config": vars(args),
    }
    start_epoch = 1
    best_score = -1.0

    if args.resume and os.path.exists(ckpt_path):
        print(f"[Resume] Loading {ckpt_path}...")
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        opt_ab.load_state_dict(ckpt["opt_ab_state_dict"])
        opt_eve.load_state_dict(ckpt["opt_eve_state_dict"])
        if "lr_ab_state_dict" in ckpt:
            lr_sched_ab.load_state_dict(ckpt["lr_ab_state_dict"])
        if "lr_eve_state_dict" in ckpt:
            lr_sched_eve.load_state_dict(ckpt["lr_eve_state_dict"])
        if "scaler_ab_state_dict" in ckpt:
            scaler_ab.load_state_dict(ckpt["scaler_ab_state_dict"])
        if "scaler_eve_state_dict" in ckpt:
            scaler_eve.load_state_dict(ckpt["scaler_eve_state_dict"])
        model.lambda_sched.load_state_dict(ckpt["lambda_sched_state"])
        history = ckpt["history"]
        history.setdefault("lr", [args.lr] * len(history.get("loss_bob", [])))
        best_score = ckpt.get("best_score", -1.0)
        start_epoch = ckpt["epoch"] + 1
        print(f"[Resume] Starting from epoch {start_epoch} (best_score={best_score:.4f})")

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[Model] Total params={total_params:,} | Trainable={trainable_params:,}")
    print(f"[Scheduler] target_gap={args.target_gap}, eve_floor={args.eve_floor}, train_snrs={args.train_snrs}, key_mode={args.key_mode}")

    epochs_to_run = 1 if args.smoke_test else args.epochs
    if args.smoke_test:
        start_epoch = 1
        print("[SMOKE TEST] Running max 8 batches for pipeline verification...")

    print(f"\n{'Epoch':>5} | {'L_Bob':>7} | {'L_Eve':>7} | {'Gap':>6} | {'Tau_E':>6} | {'Lam':>5} | {'LR':>8} | {'Sec':>6}")
    print("-" * 74)

    n_train = train_tokens.size(0)
    for epoch in range(start_epoch, start_epoch + epochs_to_run if args.smoke_test else args.epochs + 1):
        t_ep = time.perf_counter()
        model.train()
        ep_bob = ep_eve = ep_key = 0.0
        n_adv = n_kg = 0

        perm = torch.randperm(n_train, device=train_tokens.device)
        for batch_idx, start_i in enumerate(range(0, n_train, args.batch_size)):
            if args.smoke_test and batch_idx >= 8:
                break

            idx = perm[start_i : min(start_i + args.batch_size, n_train)]
            batch = train_tokens[idx]
            if batch.device != device:
                batch = batch.to(device, non_blocking=True)
            src = tgt = batch
            B = src.size(0)
            mb = max(1, min(args.micro_batch, B))
            snr_db = args.train_snrs[batch_idx % len(args.train_snrs)]

            h_alice, h_bob, _ = CSIKeyGenerator.simulate_csi(B, csi_dim=64, snr_db=snr_db, device=device)
            phase = batch_idx % 4

            if phase == 0:
                opt_ab.zero_grad(set_to_none=True)
                for s0 in range(0, B, mb):
                    s1 = min(s0 + mb, B)
                    weight = (s1 - s0) / float(B)
                    src_m, tgt_m = src[s0:s1], tgt[s0:s1]
                    with make_autocast(device, amp_dtype):
                        sem_feat = model.sem_encoder(src_m)
                        sem_out = model.sem_decoder(sem_feat, tgt_m[:, :-1])
                        loss = cross_entropy_loss(sem_out, tgt_m[:, 1:]) * weight
                    scaler_ab.scale(loss).backward()
                scaler_ab.unscale_(opt_ab)
                torch.nn.utils.clip_grad_norm_(all_ab_params, max_norm=1.0)
                scaler_ab.step(opt_ab)
                scaler_ab.update()

            elif phase == 1:
                opt_ab.zero_grad(set_to_none=True)
                batch_l_kg = 0.0
                for s0 in range(0, B, mb):
                    s1 = min(s0 + mb, B)
                    weight = (s1 - s0) / float(B)
                    src_m, tgt_m = src[s0:s1], tgt[s0:s1]
                    ha_m, hb_m = h_alice[s0:s1], h_bob[s0:s1]
                    key_a, key_b, soft_a, soft_b, _ = generate_training_keys(
                        model, ha_m, hb_m, snr_db, args.key_mode, args.bch_mix_prob
                    )
                    with make_autocast(device, amp_dtype):
                        key_emb_a = model._key_embedding(key_a)
                        key_emb_b = model._key_embedding(key_b)
                        feat = model.sem_encoder(src_m)
                        cipher = model.encryptor(feat, key_emb_a)
                        dec_feat = model.decryptor(cipher, key_emb_b, cipher)
                        loss_ce = cross_entropy_loss(model.sem_decoder(dec_feat, tgt_m[:, :-1]), tgt_m[:, 1:])

                    if kg_params:
                        l_kg = CSIKeyGeneratorV2Odd.loss_fn(soft_a, soft_b)
                        total = (loss_ce + args.keygen_loss_weight * l_kg) * weight
                        batch_l_kg += float(l_kg.item()) * weight
                    else:
                        total = loss_ce * weight

                    scaler_ab.scale(total).backward()

                scaler_ab.unscale_(opt_ab)
                torch.nn.utils.clip_grad_norm_(all_ab_params, max_norm=1.0)
                scaler_ab.step(opt_ab)
                scaler_ab.update()
                ep_key += batch_l_kg
                n_kg += 1

            elif phase == 2:
                opt_ab.zero_grad(set_to_none=True)
                batch_l_bob = batch_l_eve = batch_l_kg = 0.0
                for s0 in range(0, B, mb):
                    s1 = min(s0 + mb, B)
                    weight = (s1 - s0) / float(B)
                    src_m, tgt_m = src[s0:s1], tgt[s0:s1]
                    ha_m, hb_m = h_alice[s0:s1], h_bob[s0:s1]
                    key_a, key_b, soft_a, soft_b, _ = generate_training_keys(
                        model, ha_m, hb_m, snr_db, args.key_mode, args.bch_mix_prob
                    )
                    with make_autocast(device, amp_dtype):
                        bob_log, eve_log = model.forward_with_keys(src_m, tgt_m[:, :-1], key_a, key_b, snr_db=snr_db)
                        l_bob = cross_entropy_loss(bob_log, tgt_m[:, 1:])
                        l_eve = cross_entropy_loss(eve_log, tgt_m[:, 1:])
                        l_joint = model.lambda_sched.joint_loss(l_bob.float(), l_eve.float())

                    if kg_params:
                        l_kg = CSIKeyGeneratorV2Odd.loss_fn(soft_a, soft_b)
                        total = (l_joint + args.keygen_loss_weight * l_kg) * weight
                        batch_l_kg += float(l_kg.item()) * weight
                    else:
                        total = l_joint * weight

                    scaler_ab.scale(total).backward()
                    batch_l_bob += float(l_bob.item()) * weight
                    batch_l_eve += float(l_eve.item()) * weight

                scaler_ab.unscale_(opt_ab)
                torch.nn.utils.clip_grad_norm_(all_ab_params, max_norm=1.0)
                scaler_ab.step(opt_ab)
                scaler_ab.update()
                ep_bob += batch_l_bob
                ep_eve += batch_l_eve
                ep_key += batch_l_kg
                n_adv += 1
                n_kg += 1

            else:
                opt_eve.zero_grad(set_to_none=True)
                for s0 in range(0, B, mb):
                    s1 = min(s0 + mb, B)
                    mB = s1 - s0
                    weight = mB / float(B)
                    src_m, tgt_m = src[s0:s1], tgt[s0:s1]
                    ha_m, hb_m = h_alice[s0:s1], h_bob[s0:s1]
                    with torch.no_grad():
                        with make_autocast(device, amp_dtype):
                            key_a, _, _, _, _ = generate_training_keys(
                                model, ha_m, hb_m, snr_db, args.key_mode, args.bch_mix_prob
                            )
                            _, y_bar = model.forward_alice_with_key(src_m, key_a, snr_db=snr_db)
                    rnd = torch.randn(mB, model.d_model, device=device).unsqueeze(1)
                    with make_autocast(device, amp_dtype):
                        eve_log = model.forward_eve(y_bar, tgt_m[:, :-1], rnd)
                        l_eve_ind = cross_entropy_loss(eve_log, tgt_m[:, 1:]) * weight
                    scaler_eve.scale(l_eve_ind).backward()
                scaler_eve.unscale_(opt_eve)
                torch.nn.utils.clip_grad_norm_(eve_params, max_norm=1.0)
                scaler_eve.step(opt_eve)
                scaler_eve.update()

        cur_lr = float(opt_ab.param_groups[0]["lr"])
        lr_sched_ab.step()
        lr_sched_eve.step()

        ep_sec = time.perf_counter() - t_ep
        avg_bob = ep_bob / max(1, n_adv)
        avg_eve = ep_eve / max(1, n_adv)
        avg_key = ep_key / max(1, n_kg)
        new_lam = model.lambda_sched.step(avg_bob, avg_eve)
        tau_e = model.lambda_sched.get_tau_e()
        gap = avg_eve - avg_bob

        history["loss_bob"].append(round(avg_bob, 4))
        history["loss_eve"].append(round(avg_eve, 4))
        history["loss_key"].append(round(avg_key, 4))
        history["lambda"].append(round(new_lam, 4))
        history["tau_e"].append(round(tau_e, 4))
        history["gap"].append(round(gap, 4))
        history["lr"].append(round(cur_lr, 7))
        history["epoch_seconds"].append(round(ep_sec, 2))

        print(f"{epoch:>5} | {avg_bob:>7.4f} | {avg_eve:>7.4f} | {gap:>6.3f} | {tau_e:>6.3f} | {new_lam:>5.2f} | {cur_lr:>8.2e} | {ep_sec:>6.1f}")

        if args.eval_every > 0 and (epoch % args.eval_every == 0 or epoch == args.epochs) and not args.smoke_test:
            val = quick_validate(model, test_tokens, tokenizer, snr_db=12.0, device=device, max_sents=args.val_sentences)
            history["val_epochs"].append(epoch)
            history["val_metrics"].append(val)
            print(f"  [Val @ 12dB] {val}")
            # Score prioritizes secure high-BLEU models
            if "val_bob_c4" in val:
                score = val["val_bob_c4"] - max(0.0, val["val_eve_c4"] - 0.03) * 5.0
            else:
                score = -val["val_loss_bob"] + min(0.0, val["val_loss_eve"] - 3.35)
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
                "lambda_sched_state": model.lambda_sched.state_dict(),
                "history": history,
                "best_score": best_score,
            },
            ckpt_path,
        )

    if not args.smoke_test:
        torch.save(model.state_dict(), final_path)
        with open(hist_path, "w", encoding="utf-8") as f:
            json.dump(history, f, indent=2)
        print(f"\n[Done] Final weights -> {final_path}")
        print(f"[Done] History -> {hist_path}")
    else:
        print("\n[SMOKE TEST PASSED] All phases, AMP scalers, scheduler step, and checkpoint save succeeded.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Step 2 SecureDSCV2 on GPU/Cloud")
    parser.add_argument("--epochs", type=int, default=None, help="Defaults to 100 from scratch, 30 with --init_checkpoint")
    parser.add_argument("--batch_size", type=int, default=1024)
    parser.add_argument("--micro_batch", type=int, default=256, help="Splits forward/backward to fit ~4GB VRAM on T4/P100")
    parser.add_argument("--lr", type=float, default=None, help="Defaults to 4e-4 @ bs>=1024 (2.5e-4 @ bs<=512; lower for warm-start)")
    parser.add_argument("--warmup_epochs", type=int, default=2)
    parser.add_argument("--train_snrs", type=float, nargs="+", default=[9.0, 12.0, 15.0])
    parser.add_argument("--key_mode", choices=["zero_comm", "hybrid_bch"], default="hybrid_bch")
    parser.add_argument("--bch_mix_prob", type=float, default=0.50)
    parser.add_argument("--target_gap", type=float, default=3.35)
    parser.add_argument("--eve_floor", type=float, default=3.60)
    parser.add_argument("--keygen_lr_scale", type=float, default=0.05)
    parser.add_argument("--keygen_loss_weight", type=float, default=1.0)
    parser.add_argument("--freeze_keygen", action="store_true")
    parser.add_argument("--init_checkpoint", type=str, default="")
    parser.add_argument("--keygen_ckpt", type=str, default="results/csi_keygen_v2_refined.pt")
    parser.add_argument("--cache_path", type=str, default="europarl_cache_seqlen20.pt")
    parser.add_argument("--tokenizer_path", type=str, default="")
    parser.add_argument("--out_dir", type=str, default="results/step2")
    parser.add_argument("--amp", choices=["auto", "bf16", "fp16", "none"], default="auto")
    parser.add_argument("--eval_every", type=int, default=5)
    parser.add_argument("--val_sentences", type=int, default=64)
    parser.add_argument("--vocab_size", type=int, default=30522)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--smoke_test", action="store_true")
    args = parser.parse_args()
    train(args)
