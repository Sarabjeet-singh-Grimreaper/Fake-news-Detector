# Machine Learning Model Evaluation & Calibration Report

## 1. Methodology & Leakage Prevention

- **Strict Deduplication**: Removed 5951 duplicate articles across text and title before splitting.
- **Split Discipline**: Stratified 80/20 train/test split completed **prior** to any vectorizer or scaler fitting.
- **Features**: Unified TF-IDF (4000 n-grams) + 12 stylometric & linguistic integrity indicators (Groups B-F).
- **Calibration**: Calibrated probabilities verified with Brier score loss.

## 2. Production Models Fair Benchmark (Test Set)

| Model Name | Accuracy | Precision | Recall | F1-Score | ROC-AUC | PR-AUC | Brier Loss |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **LogReg** | 97.08% | 96.54% | 98.17% | 97.35% | 99.6% | 99.67% | 0.0287 |
| **Random Forest** | 94.33% | 92.22% | 97.86% | 94.96% | 98.89% | 99.03% | 0.0825 |
| **SVM** | 97.88% | 98.09% | 98.01% | 98.05% | 99.76% | 99.8% | 0.0169 |
| **Voting Ensemble** | 97.92% | 97.73% | 98.47% | 98.1% | 99.71% | 99.76% | 0.0222 |

## 3. Headline-Only vs. Full-Article Performance

- **Full Article Accuracy**: 97.92%
- **Short Headline Accuracy**: 82.17%
- **Insight**: Short headlines lack document-level stylometric depth and context, which motivates claim extraction and real-time live-wire corroboration.
