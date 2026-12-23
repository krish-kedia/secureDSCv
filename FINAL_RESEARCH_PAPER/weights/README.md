# Trained models

These files are not in git because `.gitignore` excludes `*.pt`. Keep a backup, for example on Kaggle or Google Drive.

| File | Size | What it is |
|---|---|---|
| `V3_BCH_PI_best.pt` | 105 MB | The model behind every result in this folder |
| `csi_keygen_v3.pt` | 2 MB | Key generators |

The same files are in `results/v3/` of the project folder and in the output of `secureDSC_NoteBook_1` on Kaggle.

SHA-256, to check a copy with `shasum -a 256 <file>`:

```
4402174a861f4ad7c91f2940b5207fe8fa2fdd9bc796a02ff9a6657f7d9db7ba  V3_BCH_PI_best.pt
8837a6799fe7ef5f7f0f57766f9c76a11ba0af162a27202988a8bdb5da06e395  csi_keygen_v3.pt
```
