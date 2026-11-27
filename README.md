# Credit Card Fraud Detection

**English** | [العربية](README.ar.md)

[![tests](https://github.com/Ibrahim-Al-Jid/credit-card-fraud-detection/actions/workflows/ci.yml/badge.svg)](https://github.com/Ibrahim-Al-Jid/credit-card-fraud-detection/actions)

Fraud detection on 283,726 real European card transactions from two days in September 2013, where only 0.17% are fraud (473 cases). Two unsupervised or semi-supervised detectors (Isolation Forest, PCA reconstruction error) are compared with two supervised ones (logistic regression, LightGBM) on a **chronological split**: models train on the past and are judged on the newest 20% of transactions. Every number below comes from `results/metrics.json`, produced by `python -m frauddet.run`.

![Precision-recall curves](assets/pr_curves.png)

## Result

Test period: 56,746 transactions, 74 of them fraud (base rate 0.13%, so a model with no skill has PR-AUC about 0.001).

| Model | PR-AUC (95% CI) | ROC-AUC | Recall at 0.1% flagged | Recall at 0.5% flagged | Recall at precision >= 0.8 |
| --- | --- | --- | --- | --- | --- |
| Isolation Forest (unsupervised) | 0.039 (0.027-0.055) | 0.951 | 0.00 | 0.18 | 0.00 |
| PCA reconstruction (normal-only) | 0.154 (0.107-0.219) | 0.956 | 0.18 | 0.58 | 0.00 |
| Logistic regression | 0.757 (0.653-0.863) | 0.985 | 0.70 | 0.85 | 0.73 |
| **LightGBM** | **0.803 (0.715-0.884)** | **0.986** | **0.72** | 0.82 | **0.76** |

"Recall at 0.1% flagged" means analysts review only the 57 highest-scored transactions and we count how many of the 74 frauds are among them.

What the numbers support:

- **Labels matter a lot.** The unsupervised and normal-only detectors look fine on ROC-AUC (0.95) and are still weak where it counts: Isolation Forest reaches PR-AUC 0.039 and cannot hold precision at 0.8 at any recall. ROC-AUC hides this because 56,000 genuine transactions dominate the ranking.
- **Both supervised models work.** At the point where 80% of flagged transactions are real fraud, LightGBM still catches 76% of all fraud in the test period and logistic regression 73%.
- **LightGBM and logistic regression are not clearly different.** The PR-AUC gap is 0.047 with a paired bootstrap 95% CI of -0.013 to 0.111, which includes zero. With only 74 test frauds the data cannot rank these two.
- **The test set is small.** 74 frauds means wide intervals (LightGBM PR-AUC 0.72 to 0.88). Read the numbers as "about 0.8", not as three digits.

![Net savings](assets/net_savings.png)

## What it is worth in money

Precision and recall ignore that a EUR 2 fraud and a EUR 2,000 fraud are different. The test also puts a price on the review: it assumes one analyst review costs **5 currency units** (an assumption, not a figure from the data). Stopping a fraud saves its full amount. For each model, the flagging threshold is picked on the validation block (from a model trained on the training block only) and then applied untouched to the test block.

| Model | Flagged | Frauds caught | Net savings on test |
| --- | --- | --- | --- |
| Isolation Forest | 944 | 43 | -413 |
| PCA reconstruction | 305 | 46 | 2,183 |
| Logistic regression | 54 | 51 | 4,452 |
| **LightGBM** | 58 | 54 | **4,512** |

An oracle that flagged exactly the 74 frauds would save 7,358 (7,728 of fraud, minus 74 reviews). LightGBM captures 61% of that. The total fraud amount in this test block is small (7,728), so absolute amounts are modest; the ranking of models is the point. The logistic regression threshold landed at a probability of exactly 1.0 on validation, which makes it brittle in practice. The threshold comes from models trained on the training block and is applied to models refit on train plus validation, so score scales can shift slightly.

![Feature importance](assets/feature_importance.png)

## Why the split matters

The same tuned LightGBM scores **PR-AUC 0.876 on a random 80/20 split** and **0.803 on a chronological 80/20 split** of the same data (single run each). The random split is easier, most likely because it lets the model train on transactions from the same hours it is tested on (this project did not isolate the cause). A random split overstates what the model will do on tomorrow's transactions by about 9%, which is why every headline number here uses the chronological split.

## How the evaluation is set up

- **Data cleaning.** 1,081 exact duplicate rows are dropped, leaving 283,726 transactions and 473 frauds. A copy of a row in two splits would let a model memorise it.
- **Chronological split.** Oldest 60% train (170,235 rows, 342 frauds), next 20% validation (56,745, 57), newest 20% test (56,746, 74).
- **Features.** The 28 anonymised PCA components V1 to V28, log of the amount, and time of day as sin/cos. The raw `Time` column is excluded: it counts seconds from the first transaction and could only be used to memorise those two days.
- **Tuning on validation only** using PR-AUC (average precision). The test block is scored once, after refitting on train plus validation. Grids are in `results/tuning_validation.csv`.
- **Metrics for rare events.** PR-AUC, recall at a fixed review budget (0.1% and 0.5% of transactions), recall at a precision floor of 0.8, and net savings. Accuracy is not used: always predicting "genuine" scores 99.8%.
- **Confidence intervals** resample test transactions (500 draws). The LightGBM versus logistic gap uses a paired bootstrap on the same resamples.

## Models

| Model | Idea | Chosen on validation |
| --- | --- | --- |
| Isolation Forest | Isolates unusual points with random trees. Fitted without labels. | none (300 trees) |
| PCA reconstruction | PCA fitted on genuine transactions only. Score is the reconstruction error. | 20 components (grid 3, 5, 10, 20) |
| Logistic regression | Standardised features, balanced class weights. | C = 1.0 (grid 0.001 to 1) |
| LightGBM | Gradient-boosted trees, 400 estimators. | 31 leaves, learning rate 0.03, no extra positive weighting (grid: 7/15/31 leaves, 0.03/0.1, scale_pos_weight 1/10) |

## Limits

- Two days of one card issuer's data from 2013. Fraud patterns change, so treat these scores as what is achievable on this data, not as a production estimate.
- Features are anonymised PCA outputs. Nothing can be said about which real-world signal (merchant, country) drives the model, and the feature-importance plot only names components.
- 74 test frauds. Differences of a few points between the supervised models are noise.
- The review cost (5 units) is an assumption. With a different cost the best threshold and the savings change.
- No drift monitoring, calibration or concept-drift handling. A real system would retrain on a schedule.

## Run it

```bash
pip install -r requirements.txt
pytest -q                                   # 7 tests
PYTHONPATH=src python -m frauddet.run       # downloads the data (150 MB), about 3-5 minutes, writes results/ and assets/
```

```
src/frauddet/   data.py (download, features, split)  models.py  metrics.py  run.py  plots.py
tests/          test_frauddet.py
results/        metrics.json  tuning_validation.csv
assets/         figures and social preview
```

## Data

Credit card fraud dataset by the Machine Learning Group of ULB (Universite Libre de Bruxelles) with Worldline: Dal Pozzolo, Caelen, Johnson and Bontempi, *Calibrating Probability with Undersampling for Unbalanced Classification*, IEEE CIDM 2015. Released under the Database Contents License (DbCL) v1.0. The CSV is downloaded at run time from a public TensorFlow mirror (`storage.googleapis.com/download.tensorflow.org/data/creditcard.csv`) and is not stored in this repository.

## License

Code released under the [MIT License](LICENSE).

By [Ibrahim Hamdy](https://github.com/Ibrahim-Al-Jid).
