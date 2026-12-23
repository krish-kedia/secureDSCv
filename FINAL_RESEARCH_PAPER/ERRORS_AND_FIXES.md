# Errors we faced and how we solved them

Numbers come from `results/RESULTS.md` or from the check scripts in `checks/`. "BLEU-4" is the score called C4 in the logs.

## Part 1. Security problems (most important for the paper)

### 1.1 V2 ignored its key

- **Problem:** in V2, Bob scored BLEU-4 0.947 with a wrong key and 0.942 with the right one. Secrecy came from hidden model weights, not from the key.
- **Likely cause:** training used sessions where Alice's and Bob's keys did not match, so Bob learned to decode without the key.
- **Fix:** V3 trains with matching keys only and adds a penalty when Bob can decode with a wrong key.
- **Result:** at 12 dB, right key 0.960, one wrong bit 0.015, random key 0.000.

### 1.2 The original V3 cipher blocked learning at the start

- **Problem:** encryption and decryption used separate networks with large random angles, so at the start Bob could not undo what Alice did.
- **Fix:** Alice and Bob share one key-dependent rotation of the transmitted symbols. With the same key it cancels exactly.
- **Result:** in a small test, the right key improved from about 0.37 to 0.48 token accuracy and one wrong bit dropped from about 0.33 to 0.18. Only the fixed version was trained at full size.

### 1.3 V3 passed the wrong-key test but was still broken

- **Problem:** one wrong key bit made Bob fail, which looked secure. An attacker who knows the model could still search for a working key.
- **Attack results:** 0.945 when one sentence was known and the key was reused. 0.901 with only the signal and a new key for every message.
- **Cause:** the learned cipher is smooth. A key that is closer to the right one gives a slightly better match, so the attacker can improve a guess step by step. The attacker never found the real key. Many other keys worked almost as well.
- **Lesson for the paper:** the "one wrong bit" test does not show that a learned cipher is strong.

### 1.4 A new key per message was not enough

- **First idea:** derive a new key for every message from the shared key and a message number.
- **Result:** it stopped an attacker who knows one sentence from reading the next message (0.000). It did not stop the attack that uses only the signal (0.901).

### 1.5 The fix that worked: a scramble made from the key

- **Fix:** multiply all 320 symbols of a sentence by a random rotation generated with SHAKE-256 from the key and the message number. Bob applies the inverse.
- **Why it works:** changing one key bit gives a completely different rotation. A guess with 1 wrong bit now looks as bad as one with 32 wrong bits (mismatch 0.0167 and 0.0165), so there is nothing to climb.
- **Result:** with the same search and the same number of guesses, the attacker scored 0.856 and 0.935 on the original cipher and 0.000 on both with the scramble. No retraining was needed.

### 1.6 Sentence energy still gave something away

- **Problem:** an Eve trained on the scrambled signal scored 0.0043, against 0.0003 for one trained on pure noise. Longer sentences were sent with more energy (correlation 0.79), so she could probably estimate their length.
- **Fix:** every sentence is sent with the same energy.
- **Cost for Bob, measured with matched noise:** BLEU-4 falls by 0.034 at 6 dB, 0.009 at 9 dB and 0.002 at 12 dB.

## Part 2. Bugs in the code

| # | Problem | Effect | Fix |
|---|---|---|---|
| 1 | Evaluation kept gradients switched on in its last step | Crash after the main tables, before anything was saved | Gradients off, results saved after every section |
| 2 | Eve's key went through a layer shared with Alice and Bob | They could raise Eve's loss by damaging her input | Eve has her own layer |
| 3 | The wrong-key penalty was averaged over the batch | Easy wrong keys hid the dangerous near-correct ones | Penalty per sentence, then averaged |
| 4 | Text after the end of a sentence was scored | A perfect 7-token sentence with 12 junk tokens after it scored 0.308 | Cut at the first end marker |
| 5 | The best model was chosen on sentences that are also in the test set | Results too optimistic | Separate validation sentences |
| 6 | 17 of the first 500 test sentences also occur in training | Results too optimistic | Removed from validation and test |
| 7 | The randomness tests used a new random matrix for every key | A source with no randomness at all passed 13 of 13 tests | One fixed public matrix for the tests |
| 8 | Missing key files were silently replaced or skipped | Meaningless results without a warning | Clear error or warning |
| 9 | The "random wrong key" always differed in exactly 32 bits | Not a random key | Independent random key |
| 10 | The smoke test skipped key generation and evaluation | Bug 1 could not be found early | The smoke test covers every stage |
| 11 | A session timeout lost the run, and unfinished models could be evaluated | Lost time, wrong results | Time limit, clean resume, evaluation only after training |
| 12 | The 128-bit key generator was missing from the parameter count, and one distance value was wrong (0.303 instead of 0.311 wavelengths) | Wrong table entries | Corrected |

Training on mismatched keys (1.1) and the separate rotations (1.2) were also code faults. They are listed in part 1.

## Part 3. Wrong conclusions we corrected

| What we first thought | What turned out to be true | What we changed |
|---|---|---|
| A small CPU attack broke 0 of 38 keys, so single messages might be safe | It used at most 536 guesses per key. With 97,280 guesses, 15 of 16 messages were read | Every attack now has a control on the original cipher with the same number of guesses |
| A new key per message solves the problem | It stops only one of the two attacks | Added the scramble |
| Fresh Eves in the first evaluation failed, so nothing leaks | They were not trained enough (loss 3.87 and 4.30, worse than the co-trained Eve's 3.55). With longer training, one started from Bob reached 0.062 | Longer training and a noise-only Eve for comparison |
| Equal energy costs Bob 0.016 at 6 dB | A better measurement gave 0.034 | Repeated with matched noise and more seeds |
| The adaptive adversarial weight is a contribution | It only moved from 3.00 to 2.82 | Not claimed any more |
| The learned key generator improves agreement | Only on correlated channels (92.5% against 89.0% at 12 dB). On independent channels it equals the plain sign | Claim limited to correlated channels |

## Part 4. Practical problems

| Problem | Solution |
|---|---|
| Kaggle offered only "None" as accelerator | Usual reason: phone number not verified, or no GPU hours left. Check both in Kaggle settings, then select GPU T4 x2 |
| 50 epochs do not fit in one session | Training stopped cleanly at epoch 44 after 6.5 hours. We attached that output and ran the same stage again |
| Kaggle used an old dataset version | Compare a file size in the notebook's input panel with the local file before starting |
| The import window showed yesterday's date for an updated file | It shows "Date Added". "Date Modified" in Finder is the one to check |
| Renamed notebooks were hard to tell apart | `logs/README.md` lists which notebook holds which run |
| Red warnings about frozen modules and `lr_scheduler.step()` | Harmless |
| Multi-GPU training hung on the Mac | Host name lookup in `torchrun` on macOS. We started the processes directly for local tests. Kaggle is not affected |
| The Mac became hot and slow | All training and large attacks run on Kaggle |

## Part 5. Still open

1. **Is the neural cipher still needed?** The scramble now provides the protection. A model without the neural cipher has not been trained.
2. **Eve very close to Bob.** At channel correlation 0.90 she gets the exact key in 49% of sessions, at 0.99 in all of them.
3. **Key strength.** Keys have 64 bits at most, and probably less real randomness: one probe carries at most 87.7 bits of entropy in its 128 raw bits, and error correction makes part of that public. Current guidance is at least 112 bits.
4. **Low SNR.** BLEU-4 is 0.647 at 6 dB and 0.041 at 3 dB.
5. **Probes are assumed independent.** The 2- and 3-probe modes need a channel that changes between probes.
6. **Attacks after the equal-energy step** were repeated only briefly on CPU.
7. **One training seed,** one dataset, sentences of at most 20 tokens, AWGN data channel, simulation only.
8. **Padding** is not masked in attention.
