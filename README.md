# 🏦 Credit Risk Modeling

> **Internship Project 2** — Assess creditworthiness of loan applicants to minimise default risk.

---

## 🎯 Objective
Build a robust credit risk model that predicts loan default probability, segments applicants by risk band, and explains key risk drivers — enabling data-driven lending decisions.

---

## 📦 Dataset
- **Source:** Synthetic LendingClub-style dataset (10,000 loans × 15 features)
- **Default Rate:** ~16.7% (imbalanced — handled with class weighting)
- **Key Features:** FICO Score, DTI Ratio, Loan Grade, Interest Rate, Revolving Utilisation, Employment Length, Annual Income, Delinquencies

---

## 🔬 Methodology

### 1. Exploratory Data Analysis (EDA)
- Visualised class imbalance (83% paid vs 17% default)
- Found FICO score is a strong negative predictor of default
- Loan Grade A defaults at 3% vs Grade F at 33%
- Revolving utilisation >80% significantly increases default probability
- High DTI + high interest rate customers are highest risk

### 2. Class Imbalance Handling
- Applied **class weighting** (`class_weight="balanced"`) — equivalent to oversampling the minority class
- Weights assigned: `{Paid: 0.60, Default: 2.99}` — penalises misclassifying defaults

### 3. Models Trained
| Model | Accuracy | ROC-AUC | KS-Stat |
|-------|----------|---------|---------|
| Logistic Regression | 63.15% | 64.26% | 21.55% |
| Decision Tree | 63.75% | 59.10% | 15.71% |
| **Random Forest** | 71.55% | **64.24%** | 21.16% |
| Gradient Boosting | 82.40% | 62.70% | 20.74% |

> **Best Discriminative Model:** Random Forest (best ROC-AUC + KS-Stat balance)  
> **Best Accuracy:** Gradient Boosting (82.4%)

### 4. Risk Segmentation
Applicants scored and bucketed into 5 risk bands:
| Band | Threshold | Typical Default Rate |
|------|-----------|---------------------|
| Very Low | 0–20% | ~2% |
| Low | 20–40% | ~8% |
| Medium | 40–60% | ~20% |
| High | 60–80% | ~45% |
| Very High | 80–100% | ~75% |

### 5. Model Explainability
- **Feature Importance** (Gradient Boosting): FICO score, interest rate, DTI, and revolving utilisation are top predictors
- **Calibration Curve**: Model is well-calibrated in low and mid risk ranges
- **KS Statistic**: Measures model's ability to separate good vs bad loans

---

## 📊 Visualisations

| Figure | Description |
|--------|-------------|
| `fig1_eda.png` | EDA — class imbalance, FICO distribution, default by grade/utilisation, correlation heatmap |
| `fig2_model_eval.png` | ROC, Precision-Recall curves, confusion matrices, feature importance |
| `fig3_risk_analysis.png` | Risk band distribution, KS plot, FICO vs risk scatter, calibration curve |

---

## 🗂️ Files
```
credit_risk_modeling/
├── credit_risk_modeling.py   # Main script
├── fig1_eda.png              # EDA dashboard
├── fig2_model_eval.png       # Model evaluation
├── fig3_risk_analysis.png    # Risk scoring analysis
├── model_results.csv         # Model comparison table
└── risk_scores.csv           # Applicant risk scores
```

---

## 🚀 How to Run
```bash
pip install pandas numpy scikit-learn matplotlib seaborn
python credit_risk_modeling.py
```

---

## 🛠️ Tech Stack
`Python` · `scikit-learn` · `pandas` · `numpy` · `matplotlib` · `seaborn`

---

## ⚖️ Ethical Considerations
- **No protected attributes** (race, gender, age) used as features — ECOA/FHA compliance
- **Model explainability** via feature importance — lending decisions must be explainable
- **Recidivism/bias** monitoring recommended for production deployment
- **Regular model retraining** required as credit conditions change

---

## 📌 Business Recommendations
1. **Decline Very High Risk** applicants (predicted probability >0.8)
2. **Manual review for High Risk** band — request additional documentation
3. **Price-based risk adjustment** — charge higher rates for Medium Risk borrowers
4. **Monitor Grade D/E/F loans** closely — proactive collections for early delinquency
