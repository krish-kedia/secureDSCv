"""
Build securedsc_v3_bundle.zip for upload as a Kaggle dataset (standard library only).

    python3 scripts/make_kaggle_bundle.py --cache /path/to/europarl_cache_seqlen20.pt --out securedsc_v3_bundle.zip
"""

import argparse
import os
import zipfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT_FILES = ["model.py", "model_A.py", "model_B.py", "model_C.py", "evaluate.py", "train.py", "requirements.txt"]
SCRIPTS = [
    "v3_common.py", "model_v3.py", "train_securedsc_v3.py", "eval_securedsc_v3.py", "attack_securedsc_v3.py", "csi_keygen_v3.py",
    "model_v2.py", "train_securedsc_v2.py", "refine_csi_keygen.py", "tune_csi_keygen.py", "profile_models.py",
]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cache", required=True)
    p.add_argument("--out", default="securedsc_v3_bundle.zip")
    a = p.parse_args()
    if os.path.basename(a.cache) != "europarl_cache_seqlen20.pt":
        raise SystemExit("The notebook looks for a file named europarl_cache_seqlen20.pt")

    entries = [(os.path.join(ROOT, f), f) for f in ROOT_FILES]
    entries += [(os.path.join(ROOT, "scripts", f), f"scripts/{f}") for f in SCRIPTS]
    entries += [(os.path.join(ROOT, "cloud", "tokenizer", f), f"tokenizer/{f}") for f in ("tokenizer.json", "tokenizer_config.json")]
    entries.append((a.cache, "europarl_cache_seqlen20.pt"))
    missing = [src for src, _ in entries if not os.path.isfile(src)]
    if missing:
        raise SystemExit("Missing files:\n  " + "\n  ".join(missing))

    with zipfile.ZipFile(a.out, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for src, name in entries:
            z.write(src, name)
    print(f"{a.out}: {len(entries)} files, {os.path.getsize(a.out) / 1e6:.0f} MB")


if __name__ == "__main__":
    main()
