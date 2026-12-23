# Kaggle logs

| File | Kaggle notebook | Stage | Complete? |
|---|---|---|---|
| `01_smoke_test_end_only.log` | first session | `smoke_test` | No, only the last lines were saved |
| `02_training_epochs_1_to_44.log` | secureDSC_NoteBook_1 | `v3_bch_pi`, first session | Yes |
| `03_training_epochs_45_to_50_and_evaluation.log` | secureDSC_NoteBook_1 | `v3_bch_pi`, resumed, then evaluation | Yes |
| `04_attack_on_original_cipher.log` | secureDSC_NoteBook_2 | `attack` | Yes. Repeated lines removed |
| `05_attack_with_scramble_first_29_minutes.log` | secureDSC_NoteBook_3 | `attack_scramble` | No, the last part is missing |
| not saved | secureDSC_NoteBook_4 | `eval_scramble` | Missing |

The missing parts do not affect the results. The final numbers of every run are in `../results/raw/`.

To complete the set, open notebooks 3 and 4 on Kaggle, go to **Logs**, download each log, and save them here as `05_attack_with_scramble.log` and `06_final_evaluation.log`.
