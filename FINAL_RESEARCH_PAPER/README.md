# FINAL_RESEARCH_PAPER

Everything needed to write the SecureDSC V3 paper: code, results, logs, and the problems we solved on the way.

## Where to look

| Folder or file | What it holds |
|---|---|
| `paper/` | Put the research paper here. `paper/README.md` lists what the paper can and cannot claim |
| `results/RESULTS.md` | All results as tables |
| `results/RESULTS.log` | The same results as plain text |
| `results/raw/` | Original result files from Kaggle (JSON) |
| `ERRORS_AND_FIXES.md` | The errors we faced and how we solved them |
| `docs/ARCHITECTURE.md` | How the system works, including the scramble |
| `docs/KAGGLE_RUNBOOK.md` | How to repeat every run |
| `logs/` | Kaggle logs. `logs/README.md` says which ones are complete |
| `code/` | The code used for the final results |
| `checks/` | Small one-off test scripts from the audit |
| `weights/` | Trained models. Too large for git, see `weights/README.md` |

## The project in short

1. Bob could read V2 messages with a wrong key (BLEU-4 0.947, against 0.942 with the right key). The key was not protecting anything.
2. We fixed the pipeline and trained V3. At 12 dB the right key gave 0.960 and one wrong bit gave 0.015.
3. We then attacked V3 ourselves. An attacker who knows the model but not the key could still read messages (BLEU-4 0.94).
4. We added a scramble made from the key with a hash function. The same attacks then got 0.000, and Bob kept 0.954 at 12 dB.

## Status on 2026-12-23

- Final results: done, one training seed (42).
- V1 and V2 are not used for comparison in the paper.
- **Open decision:** train one more model without the neural cipher and add only the scramble. This would answer the question "why is the neural cipher still needed?" (about 6 to 8 GPU hours, estimate).
- Not started: writing the paper, checking whether similar work is already published.

`code/` is a copy. The working version is in `scripts/`, `cloud/` and the root of this repository. After changing the code there, copy the changed files here too.
