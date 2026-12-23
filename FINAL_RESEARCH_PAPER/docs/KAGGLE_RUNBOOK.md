# Running V3 on Kaggle

Nothing here needs your Mac's GPU or CPU beyond the upload.

## 1. Upload the data (once)

1. Kaggle -> **Datasets** -> **New Dataset**, upload `securedsc_v3_bundle.zip`, name it `securedsc-v3`, keep it private.
2. Do not reuse an older bundle. It lacks `scripts/v3_common.py` and the fixes.

To rebuild it after a code change:

```
cd code
python3 scripts/make_kaggle_bundle.py --cache /path/to/europarl_cache_seqlen20.pt --out securedsc_v3_bundle.zip
```

## 2. Create the notebook

1. **Code** -> **New Notebook** -> **File** -> **Import Notebook** -> `code/cloud/SecureDSC_V3_Kaggle.ipynb`.
2. **Add Input** -> your `securedsc-v3` dataset.
3. **Settings** -> **Accelerator** -> **GPU T4 x2**. Kaggle asks for phone verification if GPUs are locked. Internet can stay off.

## 3. Smoke test

Leave `RUN_STAGE = 'smoke_test'` and choose **Run All**. It runs Stage 1, 8 training steps and a small evaluation.

Continue only if you see `SMOKE TEST PASSED: Stage 1, training and evaluation all ran.` The quality numbers will be near zero, which is normal.

## 4. Main run

1. Set `RUN_STAGE = 'v3_bch_pi'`.
2. **Save Version** -> **Save & Run All (Commit)**. You can then close the browser.
3. Expect about 410 s per epoch for epochs 1 to 4 and 530 to 560 s after that.
4. Download `v3_outputs.zip` from the **Output** tab.

### If it says "TRAINING NOT FINISHED"

Training stops cleanly after `MAX_TRAIN_HOURS = 6.5`. A full run therefore needs two sessions.

1. **Add Input** -> **Notebook Output** -> your last version. Attach only the newest one.
2. Keep the same `RUN_STAGE` and use **Save & Run All** again. It resumes from the last epoch.

## 5. Stop or continue

Watch these in the log. Validation prints every 10 epochs. The thresholds are suggestions.

| Signal | Healthy | Stop and investigate |
|---|---|---|
| `L_Bob` at epoch 10 | well below 3 and falling | about 3.5 or higher |
| `L_Wk` against `L_Bob` | clearly higher | equal: the key is ignored |
| `val_wk_c4` | far below `val_bob_c4` | close to `val_bob_c4` |
| `val_eve_c4` | below about 0.03 | rising |
| `W_adv` | leaves 3.00 late in training | stuck at 3.00: do not claim adaptivity |

## 6. All stages

| Stage | Attach | GPU time | Output |
|---|---|---|---|
| `smoke_test` | dataset | minutes | check only |
| `v3_bch_pi` | dataset, then its own output to resume | 7.3 h training + 11 min evaluation | trained model, results before the scramble |
| `attack` | dataset + finished `v3_bch_pi` output | 1.6 h | attacks on the original cipher |
| `attack_scramble` | dataset + finished `v3_bch_pi` output | about 1.6 h | attacks with the scramble |
| `eval_scramble` | dataset + finished `v3_bch_pi` output | short | **final results** |
| `v3_bch_nowk` (not run) | dataset | about 8 h | same training without the wrong-key penalty |
| `v3_bch_pi` with `SEED = 123` (not planned) | dataset | about 8 h | second training seed |

Attach only one output that contains `V3_BCH_PI_best.pt`. The attack and evaluation stages stop if they find two.

To test the original cipher, set `SYMBOL_ROTATION = False` in a **separate notebook**. It uses the same run names, so mixing outputs would resume the wrong checkpoint.

## 7. After a run

1. Download `v3_outputs.zip` and the log.
2. Copy the JSON files to `results/raw/` and the log to `logs/`.
3. Run `python3 results/make_tables.py` to update the tables.
