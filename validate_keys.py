"""
Priority 1 Validation Experiments — Run on Existing Trained Model
=================================================================
Experiment 1.1: Key Collapse / Diversity Check
Experiment 1.2: Randomness / Entropy Validation
Experiment 1.3: Attacker-Model Key Prediction Test

Run:
    python validate_keys.py --model_path securedsc_enhanced.pt
"""

import argparse
import json
import math
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from collections import Counter

from model import SecureDSC, CSIKeyGenerator


def load_model(model_path, device):
    """Load trained SecureDSC model."""
    model = SecureDSC(
        vocab_size  = 30522,
        d_model     = 128,
        channel_dim = 16,
        csi_dim     = 64,
        key_dim     = 64,
        nhead       = 8,
        num_layers  = 4
    ).to(device)
    state = torch.load(model_path, map_location=device, weights_only=False)
    model.load_state_dict(state)
    model.eval()
    print(f"[Setup] Loaded model from {model_path}")
    return model


def generate_keys(model, n_keys, csi_dim=64, snr_db=12.0, device="cpu"):
    """Generate n_keys quantized {-1, +1} keys from independent CSI realizations."""
    with torch.no_grad():
        # Generate independent channel realizations
        h_true = (torch.randn(n_keys, csi_dim)
                  + 1j * torch.randn(n_keys, csi_dim)).to(device) / math.sqrt(2)

        # Add estimation noise
        snr_linear = 10 ** (snr_db / 10)
        sigma = 1.0 / math.sqrt(2 * snr_linear)
        noise_a = sigma * (torch.randn_like(h_true.real)
                           + 1j * torch.randn_like(h_true.imag))
        noise_b = sigma * (torch.randn_like(h_true.real)
                           + 1j * torch.randn_like(h_true.imag))
        h_alice = h_true + noise_a
        h_bob   = h_true + noise_b

        # Eve sees independent channel
        h_eve = (torch.randn(n_keys, csi_dim)
                 + 1j * torch.randn(n_keys, csi_dim)).to(device) / math.sqrt(2)

        # Generate keys (model is in eval mode -> hard quantization to {-1, +1})
        keys_alice = model.csi_key_gen(h_alice)  # (N, 64) in {-1, +1}
        keys_bob   = model.csi_key_gen(h_bob)
        keys_eve   = model.csi_key_gen(h_eve)

    return keys_alice, keys_bob, keys_eve, h_alice, h_bob, h_eve


# -----------------------------------------------------------------
# EXPERIMENT 1.1 — KEY COLLAPSE / DIVERSITY CHECK
# -----------------------------------------------------------------
def experiment_1_1(model, device, n_keys=10000):
    """
    Check if keys are diverse or collapsed to a constant.
    Metrics:
      - Average pairwise Hamming distance (ideal: ~32/64 = 50%)
      - Number of unique keys
      - Per-bit variance (ideal: ~1.0 for {-1,+1})
    """
    print("\n" + "=" * 60)
    print("EXPERIMENT 1.1 — KEY COLLAPSE / DIVERSITY CHECK")
    print("=" * 60)

    keys_alice, _, _, _, _, _ = generate_keys(model, n_keys, device=device)
    keys = keys_alice.cpu().numpy()  # (N, 64) in {-1, +1}

    # Convert to binary {0, 1} for Hamming distance
    keys_binary = ((keys + 1) / 2).astype(int)  # -1->0, +1->1
    key_dim = keys_binary.shape[1]

    # 1. Average pairwise Hamming distance (sample 50,000 random pairs)
    n_pairs = min(50000, n_keys * (n_keys - 1) // 2)
    idx_a = np.random.randint(0, n_keys, n_pairs)
    idx_b = np.random.randint(0, n_keys, n_pairs)
    # Avoid self-pairs
    mask = idx_a != idx_b
    idx_a, idx_b = idx_a[mask], idx_b[mask]
    hamming_dists = np.sum(keys_binary[idx_a] != keys_binary[idx_b], axis=1)
    avg_hamming = np.mean(hamming_dists)
    avg_hamming_pct = avg_hamming / key_dim * 100

    print(f"\n  Keys generated: {n_keys}")
    print(f"  Key dimension:  {key_dim} bits")
    print(f"\n  Average Pairwise Hamming Distance:")
    print(f"    {avg_hamming:.2f} / {key_dim} bits  ({avg_hamming_pct:.1f}%)")
    print(f"    Ideal (random):  {key_dim/2:.0f} / {key_dim} bits  (50.0%)")

    # 2. Unique key count
    key_tuples = [tuple(row) for row in keys_binary]
    unique_keys = len(set(key_tuples))
    repeat_counts = Counter(key_tuples)
    most_common_count = repeat_counts.most_common(1)[0][1]

    print(f"\n  Unique Keys: {unique_keys:,} / {n_keys:,}  ({unique_keys/n_keys*100:.1f}%)")
    print(f"  Most repeated key appears: {most_common_count} times")

    # 3. Per-bit variance
    per_bit_variance = np.var(keys, axis=0)  # variance of {-1, +1} values
    avg_bit_var = np.mean(per_bit_variance)
    min_bit_var = np.min(per_bit_variance)
    max_bit_var = np.max(per_bit_variance)
    dead_bits = np.sum(per_bit_variance < 0.01)  # bits with near-zero variance

    print(f"\n  Per-Bit Variance (ideal ~1.0 for balanced {{-1,+1}}):")
    print(f"    Mean: {avg_bit_var:.4f}")
    print(f"    Min:  {min_bit_var:.4f}  |  Max: {max_bit_var:.4f}")
    print(f"    Dead bits (var < 0.01): {dead_bits} / {key_dim}")

    # 4. Per-bit bias (mean should be ~0 for balanced keys)
    per_bit_mean = np.mean(keys, axis=0)
    avg_bias = np.mean(np.abs(per_bit_mean))
    max_bias = np.max(np.abs(per_bit_mean))

    print(f"\n  Per-Bit Bias (ideal ~0.0):")
    print(f"    Mean |bias|: {avg_bias:.4f}")
    print(f"    Max  |bias|: {max_bias:.4f}")

    # Verdict
    print(f"\n  -- VERDICT --")
    if unique_keys > n_keys * 0.90 and avg_hamming_pct > 40 and dead_bits == 0:
        print(f"  [PASS] PASS — Keys are diverse, no collapse detected.")
    elif unique_keys > n_keys * 0.50 and avg_hamming_pct > 30:
        print(f"  WARN️  PARTIAL — Some diversity but not ideal. Check per-bit variance.")
    else:
        print(f"  [FAIL] FAIL — Key collapse detected! Keys are not diverse.")

    results = {
        "n_keys": n_keys,
        "key_dim": key_dim,
        "unique_keys": unique_keys,
        "unique_pct": round(unique_keys / n_keys * 100, 2),
        "avg_hamming_distance": round(float(avg_hamming), 2),
        "avg_hamming_pct": round(avg_hamming_pct, 2),
        "per_bit_variance_mean": round(float(avg_bit_var), 4),
        "per_bit_variance_min": round(float(min_bit_var), 4),
        "dead_bits": int(dead_bits),
        "per_bit_bias_mean": round(float(avg_bias), 4),
        "per_bit_bias_max": round(float(max_bias), 4),
        "most_repeated_key_count": int(most_common_count),
    }
    return results


# -----------------------------------------------------------------
# EXPERIMENT 1.2 — RANDOMNESS / ENTROPY VALIDATION
# -----------------------------------------------------------------
def experiment_1_2(model, device, n_keys=2000):
    """
    Validate key randomness using statistical tests.
    Metrics:
      - Per-bit bias (frequency test)
      - Runs test (consecutive same-bit sequences)
      - Min-entropy estimation
      - Autocorrelation test
    """
    print("\n" + "=" * 60)
    print("EXPERIMENT 1.2 — RANDOMNESS / ENTROPY VALIDATION")
    print("=" * 60)

    keys_alice, _, _, _, _, _ = generate_keys(model, n_keys, device=device)
    keys = keys_alice.cpu().numpy()  # (N, 64) in {-1, +1}
    keys_binary = ((keys + 1) / 2).astype(int)  # -> {0, 1}

    # Flatten all bits into a single stream for statistical tests
    bit_stream = keys_binary.flatten()
    total_bits = len(bit_stream)

    print(f"\n  Total bits for testing: {total_bits:,} ({n_keys} keys × 64 bits)")

    # -- Test 1: Frequency (Monobit) Test --
    # Count of 1s should be approximately 50%
    n_ones = np.sum(bit_stream)
    n_zeros = total_bits - n_ones
    proportion = n_ones / total_bits
    # NIST frequency test statistic
    s_obs = abs(n_ones - n_zeros) / math.sqrt(total_bits)
    from math import erfc
    p_value_freq = erfc(s_obs / math.sqrt(2))

    print(f"\n  -- Test 1: Frequency (Monobit) Test --")
    print(f"    Ones:  {n_ones:,} ({proportion*100:.2f}%)")
    print(f"    Zeros: {n_zeros:,} ({(1-proportion)*100:.2f}%)")
    print(f"    S_obs: {s_obs:.4f}")
    print(f"    p-value: {p_value_freq:.6f}")
    print(f"    Result: {'[PASS] PASS' if p_value_freq >= 0.01 else '[FAIL] FAIL'} (threshold: p ≥ 0.01)")

    # -- Test 2: Runs Test --
    # Counts runs of consecutive identical bits
    runs = 1
    for i in range(1, total_bits):
        if bit_stream[i] != bit_stream[i - 1]:
            runs += 1
    pi = proportion
    tau = 2.0 / math.sqrt(total_bits)

    if abs(pi - 0.5) < tau:
        denom = 2.0 * math.sqrt(2.0 * total_bits) * pi * (1.0 - pi)
        if denom > 0:
            z_runs = abs(runs - 2.0 * total_bits * pi * (1.0 - pi)) / denom
            p_value_runs = erfc(z_runs)
        else:
            z_runs = 0.0
            p_value_runs = 0.0
    else:
        z_runs = float('inf')
        p_value_runs = 0.0

    print(f"\n  -- Test 2: Runs Test --")
    print(f"    Total runs: {runs:,}")
    print(f"    z-statistic: {z_runs:.4f}")
    print(f"    p-value: {p_value_runs:.6f}")
    print(f"    Result: {'[PASS] PASS' if p_value_runs >= 0.01 else '[FAIL] FAIL'} (threshold: p ≥ 0.01)")

    # -- Test 3: Per-Bit Position Bias --
    per_bit_freq = np.mean(keys_binary, axis=0)  # proportion of 1s at each position
    biased_bits = np.sum((per_bit_freq < 0.40) | (per_bit_freq > 0.60))
    severely_biased = np.sum((per_bit_freq < 0.20) | (per_bit_freq > 0.80))

    print(f"\n  -- Test 3: Per-Bit Position Bias --")
    print(f"    Bits with >60% or <40% ones: {biased_bits} / 64")
    print(f"    Bits with >80% or <20% ones: {severely_biased} / 64")
    print(f"    Result: {'[PASS] PASS' if severely_biased == 0 else '[FAIL] FAIL'} (no severely biased bits)")

    # -- Test 4: Autocorrelation --
    # Check if bit at position i is correlated with bit at position i+1 within each key
    autocorr_values = []
    for lag in [1, 2, 4, 8]:
        if lag < 64:
            corr = np.mean(keys_binary[:, :-lag] == keys_binary[:, lag:])
            autocorr_values.append((lag, corr))

    print(f"\n  -- Test 4: Autocorrelation (within each key) --")
    print(f"    Ideal: ~0.50 (no correlation)")
    autocorr_pass = True
    for lag, corr in autocorr_values:
        status = "[PASS]" if abs(corr - 0.5) < 0.05 else "WARN️"
        if abs(corr - 0.5) >= 0.10:
            status = "[FAIL]"
            autocorr_pass = False
        print(f"    Lag {lag:>2}: {corr:.4f}  {status}")

    # -- Test 5: Min-Entropy Estimate --
    # Per-bit min-entropy: H_min = -log2(max(P(0), P(1)))
    min_entropies = []
    for i in range(64):
        p1 = per_bit_freq[i]
        p0 = 1 - p1
        p_max = max(p0, p1, 1e-10)
        h_min = -math.log2(p_max)
        min_entropies.append(h_min)

    avg_min_entropy = np.mean(min_entropies)
    total_min_entropy = np.sum(min_entropies)
    worst_bit_entropy = np.min(min_entropies)

    print(f"\n  -- Test 5: Min-Entropy Estimate --")
    print(f"    Ideal: 1.0 bit per position (64.0 total)")
    print(f"    Average per-bit min-entropy: {avg_min_entropy:.4f} bits")
    print(f"    Total min-entropy per key:   {total_min_entropy:.2f} / 64.0 bits")
    print(f"    Worst single-bit entropy:    {worst_bit_entropy:.4f} bits")

    # Overall verdict
    tests_passed = sum([
        p_value_freq >= 0.01,
        p_value_runs >= 0.01,
        severely_biased == 0,
        autocorr_pass,
        total_min_entropy >= 50.0
    ])

    print(f"\n  -- VERDICT --")
    print(f"  Tests passed: {tests_passed} / 5")
    if tests_passed >= 4:
        print(f"  [PASS] PASS — Keys exhibit good randomness properties.")
    elif tests_passed >= 3:
        print(f"  WARN️  PARTIAL — Most tests pass, minor randomness concerns.")
    else:
        print(f"  [FAIL] FAIL — Significant randomness issues detected.")

    results = {
        "total_bits_tested": int(total_bits),
        "frequency_test": {
            "ones_pct": round(float(proportion * 100), 2),
            "p_value": round(float(p_value_freq), 6),
            "pass": bool(p_value_freq >= 0.01)
        },
        "runs_test": {
            "total_runs": int(runs),
            "p_value": round(float(p_value_runs), 6),
            "pass": bool(p_value_runs >= 0.01)
        },
        "per_bit_bias": {
            "biased_bits_40_60": int(biased_bits),
            "severely_biased_20_80": int(severely_biased),
            "pass": bool(severely_biased == 0)
        },
        "autocorrelation": {
            f"lag_{lag}": round(float(corr), 4) for lag, corr in autocorr_values
        },
        "min_entropy": {
            "avg_per_bit": round(float(avg_min_entropy), 4),
            "total_per_key": round(float(total_min_entropy), 2),
            "worst_bit": round(float(worst_bit_entropy), 4)
        },
        "tests_passed": int(tests_passed),
        "total_tests": 5
    }
    return results


# -----------------------------------------------------------------
# EXPERIMENT 1.3 — ATTACKER-MODEL KEY PREDICTION TEST
# -----------------------------------------------------------------
def experiment_1_3(model, device, n_train=50000, n_test=10000, epochs=50):
    """
    Train a small MLP attacker to predict the legitimate key from Eve's CSI.
    If accuracy >> 50%, the key generator has a channel-independent bias/leak.
    """
    print("\n" + "=" * 60)
    print("EXPERIMENT 1.3 — ATTACKER KEY PREDICTION TEST")
    print("=" * 60)

    print(f"\n  Generating {n_train + n_test:,} key samples...")

    # Generate training data: Eve's CSI -> Alice's key
    with torch.no_grad():
        # Training set
        h_true_train = (torch.randn(n_train, 64)
                        + 1j * torch.randn(n_train, 64)).to(device) / math.sqrt(2)
        snr_linear = 10 ** (12.0 / 10)
        sigma = 1.0 / math.sqrt(2 * snr_linear)
        noise_a = sigma * (torch.randn_like(h_true_train.real)
                           + 1j * torch.randn_like(h_true_train.imag))
        h_alice_train = h_true_train + noise_a

        # Eve's CSI (independent)
        h_eve_train = (torch.randn(n_train, 64)
                       + 1j * torch.randn(n_train, 64)).to(device) / math.sqrt(2)

        # Target: Alice's quantized key
        target_keys_train = model.csi_key_gen(h_alice_train)  # {-1, +1}^64
        target_binary_train = ((target_keys_train + 1) / 2).float()  # -> {0, 1}

        # Eve's input features (real + imag concatenated)
        eve_input_train = torch.cat([
            torch.real(h_eve_train).float(),
            torch.imag(h_eve_train).float()
        ], dim=-1)  # (N, 128)

        # Test set
        h_true_test = (torch.randn(n_test, 64)
                       + 1j * torch.randn(n_test, 64)).to(device) / math.sqrt(2)
        noise_a_test = sigma * (torch.randn_like(h_true_test.real)
                                + 1j * torch.randn_like(h_true_test.imag))
        h_alice_test = h_true_test + noise_a_test
        h_eve_test = (torch.randn(n_test, 64)
                      + 1j * torch.randn(n_test, 64)).to(device) / math.sqrt(2)

        target_keys_test = model.csi_key_gen(h_alice_test)
        target_binary_test = ((target_keys_test + 1) / 2).float()

        eve_input_test = torch.cat([
            torch.real(h_eve_test).float(),
            torch.imag(h_eve_test).float()
        ], dim=-1)

    # -- Build attacker MLP --
    attacker = nn.Sequential(
        nn.Linear(128, 256), nn.ReLU(),
        nn.Linear(256, 256), nn.ReLU(),
        nn.Linear(256, 64), nn.Sigmoid()
    ).to(device)

    atk_optimizer = optim.Adam(attacker.parameters(), lr=1e-3)
    criterion = nn.BCELoss()

    print(f"  Training attacker MLP ({sum(p.numel() for p in attacker.parameters()):,} params) for {epochs} epochs...")

    # -- Train attacker --
    batch_size = 512
    for epoch in range(epochs):
        attacker.train()
        perm = torch.randperm(n_train, device=device)
        epoch_loss = 0
        n_batches = 0
        for i in range(0, n_train, batch_size):
            idx = perm[i:i+batch_size]
            pred = attacker(eve_input_train[idx])
            loss = criterion(pred, target_binary_train[idx])
            atk_optimizer.zero_grad()
            loss.backward()
            atk_optimizer.step()
            epoch_loss += loss.item()
            n_batches += 1

        if (epoch + 1) % 10 == 0:
            avg_loss = epoch_loss / n_batches
            print(f"    Epoch {epoch+1:>3}/{epochs}: loss = {avg_loss:.4f}")

    # -- Evaluate attacker on test set --
    attacker.eval()
    with torch.no_grad():
        pred_test = attacker(eve_input_test)
        pred_bits = (pred_test > 0.5).float()

        # Per-bit accuracy
        per_bit_acc = (pred_bits == target_binary_test).float().mean(dim=0)
        avg_bit_acc = per_bit_acc.mean().item()

        # Full-key exact match
        exact_match = (pred_bits == target_binary_test).all(dim=1).float().mean().item()

        # Hamming distance between predicted and true keys
        hamming = (pred_bits != target_binary_test).float().sum(dim=1)
        avg_hamming = hamming.mean().item()

    print(f"\n  -- Attacker Results --")
    print(f"    Chance level (random guessing): 50.0% per bit")
    print(f"    Attacker per-bit accuracy:      {avg_bit_acc*100:.2f}%")
    print(f"    Attacker exact key match:       {exact_match*100:.2f}%")
    print(f"    Avg Hamming distance (pred->true): {avg_hamming:.2f} / 64 bits")
    print(f"    Expected Hamming (random guess):   32.0 / 64 bits")

    # Per-bit accuracy breakdown
    best_bit_acc = per_bit_acc.max().item()
    worst_bit_acc = per_bit_acc.min().item()
    bits_above_55 = (per_bit_acc > 0.55).sum().item()
    bits_above_60 = (per_bit_acc > 0.60).sum().item()

    print(f"\n    Best single-bit accuracy:  {best_bit_acc*100:.2f}%")
    print(f"    Worst single-bit accuracy: {worst_bit_acc*100:.2f}%")
    print(f"    Bits with >55% accuracy:   {bits_above_55} / 64")
    print(f"    Bits with >60% accuracy:   {bits_above_60} / 64")

    # Verdict
    print(f"\n  -- VERDICT --")
    if avg_bit_acc < 0.52:
        print(f"  [PASS] PASS — Attacker accuracy ({avg_bit_acc*100:.1f}%) is near chance (50%).")
        print(f"           Eve cannot predict the key from her CSI.")
    elif avg_bit_acc < 0.55:
        print(f"  WARN️  MARGINAL — Attacker accuracy ({avg_bit_acc*100:.1f}%) slightly above chance.")
        print(f"           Minor information leakage possible.")
    else:
        print(f"  [FAIL] FAIL — Attacker accuracy ({avg_bit_acc*100:.1f}%) significantly above chance!")
        print(f"           Key generator may have channel-independent bias.")

    results = {
        "attacker_params": sum(p.numel() for p in attacker.parameters()),
        "train_samples": n_train,
        "test_samples": n_test,
        "training_epochs": epochs,
        "chance_level": 0.50,
        "attacker_per_bit_accuracy": round(avg_bit_acc, 4),
        "attacker_exact_match": round(exact_match, 4),
        "avg_hamming_pred_vs_true": round(avg_hamming, 2),
        "best_single_bit_accuracy": round(best_bit_acc, 4),
        "worst_single_bit_accuracy": round(worst_bit_acc, 4),
        "bits_above_55pct": bits_above_55,
        "bits_above_60pct": bits_above_60,
    }
    return results


# -----------------------------------------------------------------
# MAIN
# -----------------------------------------------------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Priority 1 Validation Experiments")
    parser.add_argument("--model_path", type=str, default="securedsc_enhanced.pt")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Setup] Device: {device}")

    model = load_model(args.model_path, device)

    # Run all three experiments
    r1 = experiment_1_1(model, device, n_keys=10000)
    r2 = experiment_1_2(model, device, n_keys=2000)
    r3 = experiment_1_3(model, device, n_train=50000, n_test=10000, epochs=50)

    # Save all results
    all_results = {
        "experiment_1_1_key_diversity": r1,
        "experiment_1_2_randomness": r2,
        "experiment_1_3_attacker_test": r3,
    }

    def _json_safe(obj):
        if isinstance(obj, dict):
            return {k: _json_safe(v) for k, v in obj.items()}
        if isinstance(obj, (list, tuple)):
            return [_json_safe(v) for v in obj]
        if isinstance(obj, (np.bool_,)):
            return bool(obj)
        if isinstance(obj, (np.integer,)):
            return int(obj)
        if isinstance(obj, (np.floating,)):
            return float(obj)
        return obj

    with open("validation_results.json", "w") as f:
        json.dump(_json_safe(all_results), f, indent=2)

    print("\n" + "=" * 60)
    print("ALL PRIORITY 1 EXPERIMENTS COMPLETE")
    print("=" * 60)
    print("Results saved -> validation_results.json")
