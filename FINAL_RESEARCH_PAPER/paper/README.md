# Research paper

Put the paper files (Word, LaTeX, PDF) in this folder.

## Main message the results support

> A learned cipher for semantic communication can pass the usual wrong-key tests and still be broken by a key search. A scramble derived from the key with a hash function stops these attacks without retraining, at a loss of 0.01 BLEU-4 or less from 9 dB. Keys made from the wireless channel work as well as an ideal shared key from 6 dB.

## Which table to use

| Paper section | Tables in `results/RESULTS.md` |
|---|---|
| Quality against SNR and key type | 1, 2 |
| Key generation and agreement | 3, 9, 10 |
| Wrong-key test | 4 |
| Attacks and the fix | 5, 6, 7 |
| Eve close to Bob | 8 |
| Cost of the scramble | 11 |
| Training setup | 12 |
| Example sentences | 14 |

Table 6 would make a good figure: it shows why the original cipher breaks and the scramble does not.

## Do write

- "One training seed (42). 95% confidence intervals over the 500 test sentences."
- "The attacker knows the model, the hash function and the message number, but not the key."
- "BLEU is computed on WordPiece tokens."
- The limits in part 5 of `ERRORS_AND_FIXES.md`.

## Do not write

| Claim | Why not |
|---|---|
| "Unbreakable", "provably secure" | We only show that the attacks we tried fail |
| "The neural cipher provides the security" | It was broken. The scramble and the key provide it |
| "64-bit security" | The key has 64 bits, but its real randomness is not proven |
| "Eve learns nothing even at correlation 0.99" | At 0.99 she gets the key and reads almost everything |
| "The adaptive PI controller is a contribution" | The weight only moved from 3.00 to 2.82 |
| "The learned key generator improves agreement" without a condition | True only on correlated channels |
| V1 or V2 numbers next to V3 numbers | Different test sentences and scoring |
| "Following the base paper, we use one seed" | The base paper does not mention seeds |

The V2 finding (a wrong key works as well as the right one) can be used as motivation, not as a comparison row.

## Before submitting

1. Decide on the extra model without the neural cipher (part 5, item 1).
2. Search for earlier work. Useful terms: "secure semantic communication", "physical layer encryption", "key-based random orthogonal matrix". Known close paper: Li et al., "Secure semantic communications: From perspective of physical layer security", IEEE Communications Letters 28(10), 2024. **We have not checked whether our idea is new.**

Base paper: `Secure_Transmission_in_Wireless_Semantic_Communications_With_Adversarial_Training.pdf` in the root of this repository.
