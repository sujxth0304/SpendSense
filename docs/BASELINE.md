# Baseline — TF-IDF + logistic regression

Narration text only; no amount, channel or time features.

```bash
python -m spendsense.models.baseline --workers 3     # ~4 min on a laptop CPU
```

Trained on all 1,627,543 train rows. Alpha, epoch and variant are chosen on val. Full metrics:
[`reports/baseline.json`](../reports/baseline.json).

| variant | val macro-F1 | test macro-F1 | test accuracy | macro-F1, unseen merchants |
|---|---:|---:|---:|---:|
| word 1–2-grams | 0.885 | 0.880 | 0.871 | 0.773 |
| **char 2–4-grams** (selected) | **0.954** | **0.952** | **0.949** | **0.892** |

"Unseen merchants" is the 2,297 test rows (1.2%) whose merchant never occurs in train, excluding
private payees (friends, landlords).

## Reading the result

* Character n-grams survive the truncation, typos and glued words that break word tokens.
  The character variant is the number the DistilBERT model has to beat.
* Weakest classes (char): telecom 0.885, rent_housing 0.904, utilities 0.924.
* About 11% of test rows contain a payment-aggregator name (`PAYTM`, `BILLDESK`, …). Their error rate
  is 21.9% versus 3.0% elsewhere, and they make up 47% of all errors. Truncated aggregator names
  are not matched, so the true share is somewhat higher.
* The largest confusion is rent → transfers: rent paid to a landlord can read exactly like a
  payment to a friend.
* Many of these errors cannot be resolved from the text. Amount, channel and time may help, which
  is what the Phase 3 fusion model tests.

## Method

Digit runs are masked. Vocabulary and idf are learned on 100k random train rows; features are
cached to disk in shuffled chunks and a one-vs-rest logistic regression is fitted by averaged
minibatch SGD, so memory stays bounded.
