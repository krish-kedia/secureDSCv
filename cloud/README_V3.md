# SecureDSCV3 — Kaggle GPU `T4 x2` Retraining & Evaluation Suite

> The run times below are estimates and have not been measured. Start with `smoke_test`. If training stops at `MAX_TRAIN_HOURS`, attach that version's output as input and run the same stage again to resume.

This package fixes all core technical gaps from the V2 review cleanly under a unified training recipe and fits comfortably inside **Kaggle `GPU T4 x2`** limits (**30 hrs/week quota, < 12h per session** via PyTorch `torchrun` 2-GPU DDP).

---

## What Changed in V3

| Issue Fixed | V3 Implementation |
| :--- | :--- |
| **1. Key-Bypass in Bob's Decoder** | `KeyConditionedEncryptorV3` + `KeyConditionedDecryptorV3` (norm-preserving 2D Givens key rotations + key-mixed `tgt_keyed`, zero unkeyed residual bypass) + Phase 2 White-Box Wrong-Key Hinge (`50%` random + `50%` 1–8 bit near-flips) |
| **2. Sign Quantizer on i.i.d. CSI** | Realistic exponentially correlated Rayleigh CSI (`R_ij = rho_corr^|i-j|, rho=0.80`) + head-to-head classical baselines (`RawSign`, `OrthonormalKLT`, `WhitenedPCA`, analytical Borell curve) + expanded-margin `3P-BCH-LHL` (`2x BCH(108,66)`, then a Toeplitz hash to 64 bits; the entropy margin under correlated CSI is unproven) + full **13-test / 2M-bit NIST SP 800-22** suite |
| **3. Confounded Ablations & Saturated PI** | Matched single-recipe 50-epoch grid across 4 controlled runs; renamed weight `w_adv` (`eve_floor=3.45`, `target_gap=3.05`, anti-windup) so controller settles without pinning at `3.00` |
| **4. Weak Adversary & Stats/Accounting** | Frozen-Alice Post-Hoc Strong Eves (`FreshEve_Scratch` + `FreshEve_WhiteBoxInit`), Content-Word F1 + Embedding Cosine Similarity, `500`-sentence 95% bootstrap CIs, multi-seed `[42,123,999]`, white-box `1/4/32`-bit avalanche checks, and clean Table IX (`Alice + Bob` strictly excluding Eve) |

---

## Kaggle Execution Order (Step-by-Step)

1. **Upload Dataset:** Upload **`cloud/securedsc_v3_bundle.zip`** via Kaggle **Datasets -> + New Dataset** (name e.g. `securedsc-v3`). *(Only ~96 MB — excludes old heavy checkpoints.)*
2. **Import Notebook:** Kaggle **Code -> + New Notebook -> File -> Import Notebook -> `cloud/SecureDSC_V3_Kaggle.ipynb`**.
3. **Configure Settings:**
   - **Add Input:** attach your `securedsc-v3` dataset.
   - **Accelerator:** select **`GPU T4 x2`** (code auto-runs `torchrun --standalone --nproc_per_node=2`).
4. **Run Stages via `RUN_STAGE` in Cell 2:**
   - **`'smoke_test'`** Runs Stage 1, 8 training steps and a small evaluation, so every script is exercised.
   - **`'stage1_csi'`**: Runs correlated CSI training, Classical PCA/Sign baselines, `3P-BCH-LHL`, and full 2M-bit NIST SP 800-22 (~4–6 min). Produces `csi_keygen_v3.pt` & `csi_keygen_v3_results.json`.
   - **`'v3_bch_pi'`** *(~4.5–5.5h on T4 x2)*: Main proposed **`SecureDSCV3`** (reconciled BCH keys + PI hinge + key-gated cipher) + full V3 & Post-Hoc Strong Eve evaluation.
   - **Matched Ablations** *(same 50-epoch recipe, ~4.5h each on T4 x2)*:
     - `'v3_bch_fixedw'` (`Fixed w_adv = 3.0`, isolates PI controller vs fixed weight)
     - `'v3_ideal_fixedw'` (`Pre-shared Ideal Key + Fixed w_adv = 3.0`, upper bound)
     - `'v3_zerocomm_pi'` (`Unreconciled Zero-Comm CSI + PI`, proves causal BCH necessity)
5. Download **`v3_outputs.zip`** from Kaggle's **Output** tab after each run (upload `csi_keygen_v3.pt` & checkpoints to resume or share Stage 1 across runs — or the notebook auto-runs Stage 1 if missing).
