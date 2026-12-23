"""
Writes RESULTS.md and RESULTS.log from the files in raw/ (standard library only).

    python3 results/make_tables.py

Do not edit RESULTS.md or RESULTS.log by hand: change this script or the raw files and run it again.
"""

import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))


def load(name):
    with open(os.path.join(HERE, "raw", name + ".json"), encoding="utf-8") as f:
        return json.load(f)


def ci(d):
    return f"{d['mean']:.3f} [{d['ci95_lo']:.3f}, {d['ci95_hi']:.3f}]"


def n(x, digits=3):
    return f"{x:.{digits}f}"


final, before = load("V3_BCH_PI_eval_scramble"), load("V3_BCH_PI_eval")
old_key, old_eve = load("V3_BCH_PI_attack_keysearch"), load("V3_BCH_PI_attack_eve")
new_key, new_eve = load("V3_BCH_PI_attack_scramble_scramble"), load("V3_BCH_PI_attack_scramble_eve")
keys, hist = load("csi_keygen_v3_results"), load("V3_BCH_PI_history")
SNRS = list(final["snr_sweeps"]["ideal_key"])
MODES = [("ideal_key", "Ideal shared key"), ("3p_bch_lhl", "3-probe CSI key"), ("bch_2probe", "2-probe CSI key"),
         ("bch_1probe", "1-probe CSI key"), ("zero_comm", "CSI key, no correction")]
FINAL, BEFORE = "raw/V3_BCH_PI_eval_scramble.json", "raw/V3_BCH_PI_eval.json"
sections = []


def add(title, source, header, rows, notes=()):
    sections.append((title, source, header, [[str(c) for c in r] for r in rows], notes))


# ---- Final design -------------------------------------------------------------------------------------------------
sw = final["snr_sweeps"]
add("1. Bob's BLEU-4, final design", FINAL, ["SNR (dB)"] + [m[1] for m in MODES],
    [[s] + [ci(sw[m][s]["bob_c4"]) for m, _ in MODES] for s in SNRS],
    ["500 test sentences. Brackets: 95% bootstrap interval over sentences, not over training runs.",
     "The main system is the 3-probe CSI key."])
add("2. Other scores, final design, 3-probe CSI key", FINAL,
    ["SNR (dB)", "Bob BLEU-1", "Bob content-word F1", "Bob embedding cosine", "Eve BLEU-1", "Eve BLEU-4", "Eve content-word F1"],
    [[s] + [ci(sw["3p_bch_lhl"][s][k]) for k in ("bob_1g", "bob_cf1", "bob_ecos", "eve_1g", "eve_c4", "eve_cf1")] for s in SNRS],
    ["This Eve was trained together with the system, before the scramble existed, so she is a weak attacker here. Use table 7 for Eve.",
     "Eve's BLEU-1 of about 0.14 is what guessing frequent words gives (compare the noise-only Eves in table 7)."])
add("3. How often Alice and Bob get exactly the same key (%)", FINAL, ["SNR (dB)"] + [m[1] for m in MODES[1:]],
    [[s] + [n(sw[m][s]["exact_kar_pct"], 1) for m, _ in MODES[1:]] for s in SNRS],
    ["500 sessions per cell."])
w, w0 = final["whitebox_key_sensitivity_12db"], before["whitebox_key_sensitivity_12db"]
add("4. Bob with a wrong key, 12 dB, BLEU-4", f"{FINAL}, {BEFORE}", ["Key", "Before the scramble", "Final design"],
    [[lab, ci(w0[k]["cumul4"]), ci(w[k]["cumul4"])] for k, lab in
     (("exact_match_0flips", "right key"), ("avalanche_1bit_flip", "1 bit wrong"), ("avalanche_4bit_flip", "4 bits wrong"), ("random_wrong_key", "random key"))],
    ["200 test sentences."])

# ---- Attacks ------------------------------------------------------------------------------------------------------
kp, c1, c4 = old_key["known_plaintext"], old_key["ciphertext_only_1_message"], old_key["ciphertext_only_4_messages"]
nk, nc = new_key["known_plaintext"], new_key["ciphertext_only"]
rows = [
    ["A", "original cipher", "one known sentence, key reused", kp["n_targets"], "-", ci(kp["reused_key"]["next_message_c4"]), ci(kp["right_key_c4"])],
    ["A", "original cipher", "one known sentence, new key per message", kp["n_targets"], "-", ci(kp["per_message_key"]["next_message_c4"]), ci(kp["per_message_key"]["right_key_c4"])],
    ["A", "original cipher", "signal only, 1 message per key", c1["n_keys"], f"{c1['guesses_per_key']:,}", ci(c1["attack_c4"]), ci(c1["right_key_c4"])],
    ["A", "original cipher", "signal only, 4 messages per key", c4["n_keys"], f"{c4['guesses_per_key']:,}", ci(c4["attack_c4"]), ci(c4["right_key_c4"])],
]
for name, d in (("one known sentence", nk), ("signal only, 1 message per key", nc)):
    for k, lab in (("no_scramble_control", "original cipher (control)"), ("scramble", "with scramble")):
        rows.append(["B", lab, name, d[k]["n_keys"], f"{d[k]['guesses_per_key']:,}", ci(d[k]["attack_c4"]), ci(d[k]["right_key_c4"])])
add("5. Key-search attacks, 12 dB, BLEU-4 of what the attacker reads",
    "raw/V3_BCH_PI_attack_keysearch.json (run A), raw/V3_BCH_PI_attack_scramble_scramble.json (run B)",
    ["Run", "System", "Attacker has", "Keys attacked", "Guesses per key", "Attacker", "Right key"], rows,
    ["The attacker knows every weight and the hash, but not the key.",
     "With a known sentence, the attacker is scored on the next message under the same session key.",
     "Run B compares both systems with the same search and the same number of guesses.",
     "Run B was done before the equal-energy step was added. A small CPU repeat afterwards also gave 0 for the attacker.",
     f"In run A, {c1['sentences_c4_above_0.5_pct']:.0f}% of single messages were read with BLEU-4 above 0.5. The exact key was never found: other keys work almost as well.",
     "The 4-message attack had a quarter of the guesses, so its lower score does not mean that sending more messages is safer."])
sb = new_key["score_by_wrong_bits"]
add("6. Mismatch seen by an attacker who tests a key guess", "raw/V3_BCH_PI_attack_scramble_scramble.json", ["Wrong key bits", "Original cipher", "With scramble"],
    [[b] + [f"{sb[k][b][0]:.4f} (sd {sb[k][b][1]:.4f})" for k in ("no_scramble", "scramble")] for b in sb["scramble"]],
    ["Mean squared error against the received signal, 64 keys, known sentence, 12 dB. Lower looks more like the right key.",
     "Original cipher: a closer guess scores better, so a search can climb to a working key. With the scramble every wrong key looks the same."])
eve_rows = [[lab, sys_, n(d["test_ce"]), ci(d["bleu1"]), ci(d["cumul4"]), ci(d["content_f1"])] for lab, sys_, d in (
    ("Noise only, random start, 5 epochs", "none", old_eve["no_signal"]), ("Random start, 5 epochs", "original cipher", old_eve["scratch"]),
    ("Started from the co-trained Eve, 5 epochs", "original cipher", old_eve["cotrained_init"]), ("Started from Bob, 5 epochs", "original cipher", old_eve["bob_init"]),
    ("Noise only, started from Bob, 10 epochs", "none", new_eve["bob_init_no_signal"]), ("Started from Bob, 10 epochs", "with scramble", new_eve["bob_init"]))]
add("7. Eves trained for longer on the frozen system, 12 dB", "raw/V3_BCH_PI_attack_eve.json, raw/V3_BCH_PI_attack_scramble_eve.json",
    ["Eve", "Signal she sees", "Test loss", "BLEU-1", "BLEU-4", "Content-word F1"], eve_rows,
    ["1,000,000 training sentences, 500 test sentences.",
     "The last two rows are the fair pair for the scramble. Their small gap probably comes from sentence energy, which follows sentence length. It was closed afterwards by sending every sentence at equal energy. This Eve was not retrained after that change.",
     "The scramble is simulated as an ideal random rotation in this test."])
ce = final["correlated_eve_12db"]
add("8. Eve close to Bob, final design, 12 dB", FINAL,
    ["Channel correlation", "Distance (wavelengths)", "3-probe: exact key (%)", "3-probe: BLEU-4", "1-probe: exact key (%)", "1-probe: BLEU-4"],
    [[r, d["dist_lambda_c"], d["bch3p_lhl_eve_exact_pct"], n(d["bch3p_lhl_whitebox_c4"]), d["bch1p_eve_exact_pct"], n(d["bch1p_whitebox_c4"])] for r, d in ce.items()],
    ["150 sentences. Eve runs the public key protocol on her own channel and uses Bob's own decoder with the key she gets.",
     "The scramble cannot protect against an Eve who has the key."])

# ---- Key generation -----------------------------------------------------------------------------------------------
cb, rc = keys["corr_baselines"], keys["reconciled_corr"]
g = lambda d, s: d["snr_sweep_2000"][s]
add("9. Key bits before error correction, correlated channel (0.8)", "raw/csi_keygen_v3_results.json",
    ["Method"] + [f"Bit agreement at {s} dB (%)" for s in SNRS] + ["NIST tests passed"],
    [[lab] + [n(g(cb[k], s)["bit_pct"], 1) for s in SNRS] + [f"{cb[k]['full_nist_2m']['tests_passed']}/{cb[k]['full_nist_2m']['total_tests']}"]
     for k, lab in (("RawSign_64", "Plain sign"), ("OrthonormalKLT_64", "KLT"), ("WhitenedPCA_64", "Whitened PCA"), ("V3_Odd_64_corr", "Learned (ours)"))],
    ["2,000 sessions per cell. On independent channels the learned generator is no better than the plain sign (89.1% against 89.0% at 12 dB).",
     f"128 raw bits from one probe carry at most {keys['raw_128bit_entropy_upper_bound']['corr']} bits of entropy on this channel."])
add("10. Final 64-bit keys, correlated channel (0.8)", "raw/csi_keygen_v3_results.json",
    ["Method"] + [f"Exact agreement at {s} dB (%)" for s in SNRS] + ["NIST tests passed"],
    [[lab] + [n(g(rc[k], s)["exact_pct"], 1) for s in SNRS] + [f"{rc[k]['full_nist_2m']['tests_passed']}/{rc[k]['full_nist_2m']['total_tests']}"]
     for k, lab in (("1P_BCH", "1-probe"), ("2P_BCH", "2-probe"), ("3P_BCH_LHL", "3-probe"))],
    ["2,000 sessions per cell, a separate draw from table 3.", "Passing NIST tests shows good statistics, not that the key is secret or has 64 bits of entropy."])

# ---- Cost, training -----------------------------------------------------------------------------------------------
h, h0 = final["hardware_profile"], before["hardware_profile"]
add("11. Cost of the scramble", f"{FINAL}, {BEFORE}", ["Quantity", "Before the scramble", "Final design"],
    [[f"BLEU-4 at {s} dB, 3-probe key", ci(before["snr_sweeps"]["3p_bch_lhl"][s]["bob_c4"]), ci(sw["3p_bch_lhl"][s]["bob_c4"])] for s in SNRS]
    + [[lab, n(h0["device_latency_ms"][k]["mean_ms"], 2), n(h["device_latency_ms"][k]["mean_ms"], 2)] for k, lab in
       (("alice_tx", "Alice (ms per sentence)"), ("bob_ar_rx", "Bob (ms per sentence)"))]
    + [["Alice + Bob (ms per sentence)"] + [n(x["device_latency_ms"]["alice_plus_bob_e2e_mean_ms"], 2) for x in (h0, h)]]
    + [["Key reconciliation (ms, CPU)"] + [n(x["cpu_bch_3p_lhl_reconcile_ms"]["mean_ms"], 2) for x in (h0, h)]],
    [f"Measured on a {h['device_name']}. Alice + Bob with the key generator: {h['params']['inference_total_bch_mode']:,} parameters.",
     "The two runs use different noise, so differences below about 0.01 BLEU-4 mean little. docs/ARCHITECTURE.md has a matched-noise measurement."])
ep = [1, 2, 3, 4, 5, 10, 20, 30, 40, 50]
val = dict(zip(hist["val_epochs"], hist["val_metrics"]))
add("12. Training of the main model", "raw/V3_BCH_PI_history.json", ["Epoch", "Loss Bob", "Loss wrong key", "Loss Eve", "Adversarial weight", "Seconds", "Val. BLEU-4 Bob", "Val. BLEU-4 wrong key"],
    [[e, n(hist["loss_bob"][e - 1]), n(hist["loss_wk"][e - 1]), n(hist["loss_eve"][e - 1]), n(hist["w_adv"][e - 1], 2), n(hist["epoch_seconds"][e - 1], 0),
      n(val[e]["val_bob_c4"]) if e in val else "-", n(val[e]["val_wk_c4"]) if e in val else "-"] for e in ep],
    [f"Total training time {sum(hist['epoch_seconds']) / 3600:.1f} hours on 2 x Tesla T4. One training seed ({hist['config']['seed']}).",
     "Validation uses 64 sentences.",
     "Settings: " + ", ".join(f"{k}={hist['config'][k]}" for k in ("epochs", "phase0_epochs", "batch_size", "lr", "train_snrs", "wk_weight", "wk_tau", "eve_floor", "target_gap"))])
ms, ms0 = final["multi_seed_12db_3p_bch_lhl"], before["multi_seed_12db_3p_bch_lhl"]
add("13. Repeats with other keys and noise, 12 dB, BLEU-4", f"{FINAL}, {BEFORE}", ["Test seed", "Before the scramble", "Final design"],
    [[s, ci(ms0[s]["bob_c4"]), ci(ms[s]["bob_c4"])] for s in ms], ["Same trained model, 200 sentences. These are not training seeds."])
add("14. Example sentences, 12 dB, final design", FINAL, ["Sent", "Bob", "Bob, 1 key bit wrong", "Co-trained Eve"],
    [[r["ref"], r["bob_reconciled"], r["bob_1bit_flip_wrong_key"], r["eve_cotrained"]] for r in final["random_samples_12db"]],
    ["Five randomly drawn test sentences, cut to 20 tokens."])

INTRO = [
    "Final design = V3 with the key-derived scramble and equal energy per sentence. Before the scramble = the same trained weights without it.",
    "Test data: Europarl, 20 WordPiece tokens per sentence, sentences that also occur in training removed. AWGN channel. Greedy decoding.",
    "BLEU-4 is the cumulative 4-gram score on WordPiece tokens. It is written C4 in the raw logs.",
]
with open(os.path.join(HERE, "RESULTS.md"), "w", encoding="utf-8") as f:
    f.write("# Results\n\nGenerated by `make_tables.py` from the files in `raw/`. Do not edit by hand.\n\n" + "\n".join(f"- {x}" for x in INTRO) + "\n")
    for title, source, header, rows, notes in sections:
        esc = lambda c: c.replace("|", "\\|")
        f.write(f"\n## {title}\n\n| " + " | ".join(header) + " |\n|" + "---|" * len(header) + "\n")
        f.writelines("| " + " | ".join(map(esc, r)) + " |\n" for r in rows)
        f.write("\n" + "".join(f"- {x}\n" for x in notes) + f"- Source: {source}\n")
with open(os.path.join(HERE, "RESULTS.log"), "w", encoding="utf-8") as f:
    f.write("RESULTS, plain-text version of RESULTS.md\nGenerated by make_tables.py from raw/*.json. The original Kaggle logs are in ../logs/.\n\n" + "\n".join(INTRO) + "\n")
    for title, source, header, rows, notes in sections:
        f.write("\n" + "=" * 100 + f"\n{title}\n" + "=" * 100 + "\n")
        if title.startswith("14."):
            for r in rows:
                f.writelines(f"{a + ':':<24}{b}\n" for a, b in zip(header, r))
                f.write("\n")
        else:
            wd = [max(len(x[i]) for x in [header] + rows) for i in range(len(header))]
            for r in [header, ["-" * x for x in wd]] + rows:
                f.write("  ".join(c.ljust(x) for c, x in zip(r, wd)).rstrip() + "\n")
        f.write("".join(f"* {x}\n" for x in notes) + f"* Source: {source}\n")
print(f"Wrote RESULTS.md and RESULTS.log ({len(sections)} tables)")
