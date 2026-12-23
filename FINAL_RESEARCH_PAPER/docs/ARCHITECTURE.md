# How the final system works

## Signal path

```
sentence (20 WordPiece tokens, BERT vocabulary of 30,522)
  -> SemanticEncoder      4 layers, d=128, 8 heads, FF 512
  -> Encryptor            key-dependent feature rotations, 4 encoder layers
  -> ChannelEncoder       128 -> 256 -> 16 real symbols per token
  -> symbol rotation      8 key-dependent angles, the same for all tokens
  -> equal energy         every sentence scaled to the same energy
  -> scramble             random 320 x 320 rotation of the whole sentence, from the key
  -> AWGN channel  -------> Eve
  -> inverse scramble
  -> inverse symbol rotation
  -> ChannelDecoder       16 -> 256 -> 128
  -> Decryptor            key-dependent feature rotations, 4 decoder layers
  -> SemanticDecoder      greedy decoding
```

Alice and Bob together have 15.9 million parameters.

## The scramble

`K` is the 64-bit session key, `m` a public message number that is never reused with the same key, and `x` the 320 symbols of a sentence.

1. Key for the neural cipher: `k = SHAKE-256(K || m)`, first 64 bits.
2. Random matrix: `SHAKE-256("scramble" || K || m)` gives uniform numbers, the Box-Muller method turns them into a Gaussian 320 x 320 matrix, and a QR decomposition with sign correction gives a random rotation `Q`.
3. Alice sends `Q * (R / |x|) * x`. `R` is one constant for all sentences (1.566 for the trained model).
4. Bob multiplies the received signal by `Q` transposed.

Bob loses nothing through `Q`, because a rotation does not change white Gaussian noise. Without the key, and if SHAKE-256 is treated as ideal, the signal is a random direction of fixed length plus noise, whatever the message is.

Equal energy costs Bob a little. Measured on CPU, 500 sentences, same noise with and without:

| SNR | Change in BLEU-4 | Noise seeds |
|---|---|---|
| 6 dB | -0.034 | 4 |
| 9 dB | -0.009 | 2 |
| 12 dB | -0.002 | 2 |

The scramble is used only after training. Switch it on with `model.calibrate_scramble(tokens)` or `eval_securedsc_v3.py --scramble`. In the evaluation every sentence has its own session key, so one message number is enough there. A real system must count.

## Keys from the wireless channel

| Mode | Raw bits | Kept | Error correction | Public bits | Key |
|---|---|---|---|---|---|
| no correction | 64 | 64 | none | 0 | 64 |
| 1-probe | 128 | 92, then 80 | BCH(80,66), t=2 | 14 | 64 |
| 2-probe | 256 | 144, then 108 | BCH(108,66), t=6 | 42 | 64 |
| 3-probe (main) | 384 | 288, then 216 | 2 x BCH(108,66), t=6 | 84 | 64 |

A small odd-symmetric network turns channel measurements into signed values. Unreliable bits are dropped, a Chase-2 BCH decoder corrects Bob's errors, and a random Toeplitz matrix compresses the result to 64 bits. The correlation between neighbouring channel coefficients is 0.8.

## Training

| Phase | Trained | Loss |
|---|---|---|
| 0 | semantic encoder and decoder | cross-entropy, no cipher or channel |
| 1 | Alice and Bob | cross-entropy through the cipher, no channel |
| 2 | Alice and Bob | joint loss below |
| 3 | Eve | her own cross-entropy |

The first 4 epochs cycle through all phases. After that, phases 2 and 3 alternate.

Joint loss: `L_Bob + w_adv * ReLU(tau_E - L_Eve) + 0.6 * mean(ReLU(3.6 - L_Bob_wrong_key))`, with `tau_E = max(3.45, EMA(L_Bob) + 3.05)`. Half of the wrong keys are random. The other half are the right key with 1 to 8 bits flipped.

Training uses random matching keys. The evaluation runs the full channel-key process.

## Code

| File in `code/` | Role |
|---|---|
| `scripts/csi_keygen_v3.py` | Key generation, error correction, NIST tests |
| `scripts/model_v3.py` | Model, cipher, scramble switch |
| `scripts/v3_common.py` | Scramble matrix, message keys, data split |
| `scripts/train_securedsc_v3.py` | Training |
| `scripts/eval_securedsc_v3.py` | Evaluation |
| `scripts/attack_securedsc_v3.py` | Key-search attacks and long-trained Eves |
| `scripts/make_kaggle_bundle.py` | Builds the Kaggle upload |
| `cloud/SecureDSC_V3_Kaggle.ipynb` | Runs every stage on Kaggle |

`model.py`, `evaluate.py`, `train.py` and the other scripts come from earlier versions. V3 still imports parts of them. `model_A.py`, `model_B.py` and `model_C.py` are only needed to build the bundle.
