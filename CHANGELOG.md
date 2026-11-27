# Changelog

**English** | [العربية](CHANGELOG.ar.md)

## 1.0.0 - 2026-11-27

First release.

- Chronological split (oldest 60% train, next 20% validation, newest 20% test) on the ULB credit card fraud data, with exact duplicate rows removed.
- Detectors: Isolation Forest, PCA reconstruction error (fitted on genuine transactions), logistic regression and LightGBM.
- Metrics for rare events: PR-AUC, recall at a fixed review budget, recall at a precision floor, and net savings with a validation-chosen threshold. Bootstrap confidence intervals and a paired bootstrap for the LightGBM versus logistic gap.
- Comparison of a random split against the chronological split for the same model.
- 7 unit tests, GitHub Actions workflow, saved results and figures.
- English and Arabic documentation.
