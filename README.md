# SecureDSC: Physical-Layer Key Reconciliation & Adaptive Adversarial Security for Semantic Communications

Codebase, reproducible evaluation benchmarks, and Kaggle `GPU T4 x2` retraining pipelines for physical-layer CSI key generation and key-conditioned semantic encryption over wireless channels.

## Repository Overview

| Component | Description |
| :--- | :--- |
| **`model_A.py`, `train_A.py`, `evaluate_A.py`** | Reproduced baseline from Shi *et al.* (*IEEE Commun. Lett.*, Mar. 2025) with pre-shared random keys and fixed adversarial target. |
| **`model.py`, `model_B.py`, `model_C.py`** | Ablation baselines isolating raw neural CSI keying (Model B) and symmetric bang-bang target scheduling (Model C). |
| **`scripts/model_v2.py`, `train_securedsc_v2.py`, `eval_securedsc_v2.py`** | **SecureDSCV2**: odd-symmetric `CSIKeyGeneratorV2Odd`, shortened BCH(127)+Chase-2 reconciliation, Toeplitz hashing, and decoupled PI hinge controller. |
| **`scripts/csi_keygen_v3.py`** | **V3 Stage 1**: Correlated Toeplitz Rayleigh CSI (`R_ij = rho_corr^|i-j|`), classical `RawSign` / `OrthonormalKLT` / `WhitenedPCA` baselines, expanded-margin `3P-BCH-LHL` (`2x BCH(108,66) -> 64b` w/ per-session Toeplitz), and 13-test multi-stream NIST SP 800-22 suite. |
| **`scripts/model_v3.py`, `train_securedsc_v3.py`, `eval_securedsc_v3.py`** | **SecureDSCV3**: Key-conditioned 2D Givens cipher (`EncryptorV3`/`DecryptorV3` eliminating key-bypass), Phase 2 wrong-key & 1–8 bit near-key hinge training, anti-windup adaptive weighting (`w_adv`), dual-T4 `torchrun` DDP, frozen-Alice post-hoc strong Eve attacks, Content-Word F1, and clean `Alice+Bob` inference profiling. |
| **`cloud/SecureDSC_V3_Kaggle.ipynb`** | Ready-to-run Kaggle `GPU T4 x2` notebook covering smoke tests, Stage 1 CSI benchmarks, matched V3 ablations, and post-hoc evaluation (see `cloud/README_V3.md`). |
| **`results/`, `figures/`** | Verified evaluation JSONs, training logs, and camera-ready plots. |

## Final Paper Material

**`FINAL_RESEARCH_PAPER/`** holds the final V3 code, results, logs, and the list of errors and fixes for the research paper. Start with `FINAL_RESEARCH_PAPER/README.md`. V3 now includes a hash-derived scramble, because the learned cipher alone was broken by a key search.

## Large Checkpoints & Data Cache

Per GitHub file-size limits, large `.pt` checkpoints, pre-tokenized `europarl_cache_seqlen20.pt`, and `.zip` Kaggle upload bundles are excluded via `.gitignore`. To reproduce or pack the Kaggle upload bundle locally, see `cloud/README_V3.md`.
