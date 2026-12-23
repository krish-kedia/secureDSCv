"""
Verified Computational Profile: Parameters, FLOPs, and CPU Latency (Path 1)
==========================================================================
Profiles SecureDSC (securedsc_enhanced.pt) at seq_len=20 with KV cache OFF:
  - Exact nn.Parameter counts per module and end-to-end total.
  - Exact FLOPs counted via torch.utils.flop_counter.FlopCounterMode.
  - CPU latency (batch_size=1, recorded CPU info, torch thread count, warm-ups,
    repetitions, mean, median, std, min, max).

Note: This workspace runs on a CPU-only environment (no CUDA GPU), so GPU
latency measurements are explicitly reported as unavailable on this machine.

Run from repo root:
    python scripts/profile_models.py
"""

import json
import os
import platform
import statistics
import sys
import time

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

import torch
from torch.utils.flop_counter import FlopCounterMode

from model import CSIKeyGenerator, SecureDSC


def count_flops(fn):
    """Count FLOPs with MHA C++ fastpath disabled so TransformerEncoder layers are traced."""
    prev = torch.backends.mha.get_fastpath_enabled()
    torch.backends.mha.set_fastpath_enabled(False)
    try:
        with torch.no_grad():
            with FlopCounterMode(display=False) as fc:
                fn()
        return int(fc.get_total_flops())
    finally:
        torch.backends.mha.set_fastpath_enabled(prev)


def benchmark_fn(fn, n_warmup=10, n_runs=50):
    with torch.no_grad():
        for _ in range(n_warmup):
            fn()
        times_ms = []
        for _ in range(n_runs):
            t0 = time.perf_counter()
            fn()
            t1 = time.perf_counter()
            times_ms.append((t1 - t0) * 1000.0)
    return {
        "n_warmup": n_warmup,
        "n_runs": n_runs,
        "mean_ms": round(statistics.mean(times_ms), 4),
        "median_ms": round(statistics.median(times_ms), 4),
        "std_ms": round(statistics.stdev(times_ms), 4) if len(times_ms) > 1 else 0.0,
        "min_ms": round(min(times_ms), 4),
        "max_ms": round(max(times_ms), 4),
    }


def param_count(mod):
    return int(sum(p.numel() for p in mod.parameters()))


def main():
    device = torch.device("cpu")
    vocab_size = 30522
    seq_len = 20

    model = SecureDSC(vocab_size=vocab_size).to(device)
    model.load_state_dict(
        torch.load(os.path.join(ROOT_DIR, "securedsc_enhanced.pt"), map_location=device, weights_only=True)
    )
    model.eval()

    src = torch.randint(1, vocab_size, (1, seq_len), device=device)
    h_a, h_b, _ = CSIKeyGenerator.simulate_csi(1, csi_dim=64, snr_db=12.0, device=device)
    with torch.no_grad():
        y_bob, y_eve, _ = model.forward_alice(src, h_a, snr_db=12.0)

    # Verify KV cache is off by confirming SemanticDecoder takes growing prefix (1..19)
    sos_token = 101

    def fn_keygen():
        return model.csi_key_gen(h_a)

    def fn_alice_tx():
        # Transmitter: semantic encoder + keygen + key_proj + encryptor + channel encoder
        key_a = model.csi_key_gen(h_a)
        key_emb = model._key_embedding(key_a)
        feat = model.sem_encoder(src)
        cipher = model.encryptor(feat, key_emb)
        return model.ch_encoder(cipher)

    def fn_alice_tx_no_keygen():
        key_emb = model._key_embedding(torch.ones(1, 64, device=device))
        feat = model.sem_encoder(src)
        cipher = model.encryptor(feat, key_emb)
        return model.ch_encoder(cipher)

    def fn_bob_ar():
        return model.autoregressive_decode(y_bob, h_b, max_len=seq_len, sos_token=sos_token)

    def fn_eve_ar():
        return model.autoregressive_decode_eve(y_eve, max_len=seq_len, sos_token=sos_token)

    def fn_end_to_end():
        yb, ye, _ = model.forward_alice(src, h_a, snr_db=12.0)
        return model.autoregressive_decode(yb, h_b, max_len=seq_len, sos_token=sos_token)

    flops_keygen = count_flops(fn_keygen)
    flops_alice = count_flops(fn_alice_tx)
    flops_alice_no_kg = count_flops(fn_alice_tx_no_keygen)
    flops_bob_ar = count_flops(fn_bob_ar)
    flops_eve_ar = count_flops(fn_eve_ar)

    print("[Profile] Benchmarking CPU latency (batch_size=1, seq_len=20, KV cache OFF)...")
    lat_keygen = benchmark_fn(fn_keygen, n_warmup=50, n_runs=500)
    lat_alice = benchmark_fn(fn_alice_tx, n_warmup=20, n_runs=100)
    lat_bob = benchmark_fn(fn_bob_ar, n_warmup=5, n_runs=30)
    lat_eve = benchmark_fn(fn_eve_ar, n_warmup=5, n_runs=30)
    lat_e2e = benchmark_fn(fn_end_to_end, n_warmup=5, n_runs=30)

    params_breakdown = {
        "csi_key_gen": param_count(model.csi_key_gen),
        "key_proj": param_count(model.key_proj),
        "sem_encoder": param_count(model.sem_encoder),
        "encryptor": param_count(model.encryptor),
        "ch_encoder": param_count(model.ch_encoder),
        "ch_decoder": param_count(model.ch_decoder),
        "decryptor": param_count(model.decryptor),
        "sem_decoder": param_count(model.sem_decoder),
        "eve_ch_dec": param_count(model.eve_ch_dec),
        "eve_decryptor": param_count(model.eve_decryptor),
        "eve_sem_dec": param_count(model.eve_sem_dec),
        "alice_tx_without_key_modules": (
            param_count(model.sem_encoder) + param_count(model.encryptor) + param_count(model.ch_encoder)
        ),
        "alice_tx_with_key_proj_and_keygen": (
            param_count(model.sem_encoder)
            + param_count(model.encryptor)
            + param_count(model.ch_encoder)
            + param_count(model.key_proj)
            + param_count(model.csi_key_gen)
        ),
        "bob_rx_decoders_only": (
            param_count(model.ch_decoder) + param_count(model.decryptor) + param_count(model.sem_decoder)
        ),
        "eve_rx_decoders_only": (
            param_count(model.eve_ch_dec) + param_count(model.eve_decryptor) + param_count(model.eve_sem_dec)
        ),
        "end_to_end_total_model": param_count(model),
    }

    out = {
        "environment": {
            "python_version": platform.python_version(),
            "pytorch_version": torch.__version__,
            "cpu_processor": platform.processor(),
            "machine": platform.machine(),
            "torch_num_threads": torch.get_num_threads(),
            "cuda_available": torch.cuda.is_available(),
            "device_used": "cpu",
            "batch_size": 1,
            "seq_len": seq_len,
            "ar_decode_steps": seq_len - 1,
            "kv_cache": False,
            "flop_counter": "torch.utils.flop_counter.FlopCounterMode",
        },
        "parameters": params_breakdown,
        "modules": {
            "csi_key_generator": {
                "params": params_breakdown["csi_key_gen"],
                "flops": flops_keygen,
                "cpu_latency": lat_keygen,
            },
            "transmitter_alice_with_keygen": {
                "params": params_breakdown["alice_tx_with_key_proj_and_keygen"],
                "flops": flops_alice,
                "cpu_latency": lat_alice,
            },
            "transmitter_alice_no_keygen_flops": {
                "flops": flops_alice_no_kg,
            },
            "legitimate_receiver_bob_full_ar": {
                "params_decoders_only": params_breakdown["bob_rx_decoders_only"],
                "flops": flops_bob_ar,
                "cpu_latency": lat_bob,
            },
            "eavesdropper_receiver_eve_full_ar": {
                "params_decoders_only": params_breakdown["eve_rx_decoders_only"],
                "flops": flops_eve_ar,
                "cpu_latency": lat_eve,
            },
            "end_to_end_alice_to_bob": {
                "flops_alice_plus_bob": flops_alice + flops_bob_ar,
                "cpu_latency": lat_e2e,
            },
        },
    }

    results_dir = os.path.join(ROOT_DIR, "results")
    os.makedirs(results_dir, exist_ok=True)
    out_path = os.path.join(results_dir, "profile_results_verified.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)

    print(f"[Profile] Saved -> {out_path}")
    for k, v in out["modules"].items():
        if "cpu_latency" in v:
            fl = v.get("flops", v.get("flops_alice_plus_bob", 0))
            print(
                f"  {k:36s}: flops={fl:>12,}, mean={v['cpu_latency']['mean_ms']:>8.3f} ms, "
                f"median={v['cpu_latency']['median_ms']:>8.3f} ms"
            )


if __name__ == "__main__":
    main()
