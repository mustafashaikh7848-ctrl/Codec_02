"""
=============================================================
  PROJECT 4: CREDIT RISK MODELING
  Goal: Assess creditworthiness of loan applicants.
  Models: Logistic Regression, Decision Tree, Random Forest, GBM
  Techniques: Class imbalance handling, SHAP-style feature importance
  Metrics: Accuracy, Precision, Recall, ROC-AUC, KS-Statistic
=============================================================
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
import seaborn as sns
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (accuracy_score, recall_score, f1_score,
                             roc_auc_score, roc_curve, confusion_matrix,
                             classification_report, precision_score,
                             precision_recall_curve, average_precision_score)
from sklearn.utils.class_weight import compute_class_weight
from sklearn.calibration import calibration_curve
import warnings
warnings.filterwarnings('ignore')

PALETTE = {"primary": "#1D4ED8", "danger": "#B91C1C", "success": "#15803D",
           "warning": "#B45309", "info": "#0E7490", "light": "#F8FAFC",
           "muted": "#64748B", "dark": "#0F172A"}
sns.set_theme(style="whitegrid", font_scale=1.1)
plt.rcParams.update({"figure.dpi": 140, "axes.spines.top": False,
                     "axes.spines.right": False})

print("=" * 65)
print("  CREDIT RISK MODELING")
print("=" * 65)

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# 1. SYNTHETIC LENDING DATASET (LendingClub-style)
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
np.random.seed(0)
N = 10_000

annual_inc      = np.random.lognormal(mean=11.0, sigma=0.6, size=N).clip(18_000, 300_000)
loan_amnt       = np.random.uniform(1_000, 40_000, N).round(-2)
int_rate        = np.random.uniform(5.5, 28.0, N).round(2)
dti             = np.random.exponential(15, N).clip(0, 60).round(2)
fico_score      = np.random.normal(690, 70, N).clip(550, 850).astype(int)
open_acc        = np.random.poisson(11, N).clip(1, 40)
revol_util      = np.random.beta(2, 3, N) * 100
delinq_2yrs     = np.random.choice([0,1,2,3,4,5], N, p=[0.72,0.14,0.06,0.04,0.02,0.02])
emp_length      = np.random.choice(["<1 yr","1-3 yrs","3-5 yrs","5-10 yrs","10+ yrs"],
                                    N, p=[0.10,0.20,0.18,0.22,0.30])
home_ownership  = np.random.choice(["RENT","MORTGAGE","OWN","OTHER"],
                                    N, p=[0.47,0.43,0.08,0.02])
purpose         = np.random.choice(["debt_consolidation","credit_card","home_improvement",
                                    "other","small_business","major_purchase","vacation"],
                                    N, p=[0.35,0.25,0.12,0.10,0.07,0.07,0.04])
grade           = np.random.choice(["A","B","C","D","E","F"],
                                    N, p=[0.20,0.28,0.24,0.15,0.09,0.04])
installment     = (loan_amnt * int_rate/100 / 12).round(2)

# Default probability driven by real risk signals
grade_risk = {"A":0.03,"B":0.06,"C":0.11,"D":0.17,"E":0.24,"F":0.33}
g_risk = np.array([grade_risk[g] for g in grade])

default_prob = (
    g_risk
    + 0.0003 * (850 - fico_score)
    + 0.004  * (dti / 10)
    + 0.05   * (revol_util > 75).astype(float)
    + 0.04   * (delinq_2yrs > 0).astype(float)
    + 0.03   * (purpose == "small_business").astype(float)
    - 0.02   * (emp_length == "10+ yrs").astype(float)
    - 0.01   * (home_ownership == "MORTGAGE").astype(float)
)
default_prob = np.clip(default_prob, 0.02, 0.85)
default      = (np.random.rand(N) < default_prob).astype(int)

df = pd.DataFrame({
    "loan_amnt": loan_amnt, "int_rate": int_rate,
    "installment": installment, "annual_inc": annual_inc,
    "dti": dti, "fico_score": fico_score,
    "open_acc": open_acc, "revol_util": revol_util.round(2),
    "delinq_2yrs": delinq_2yrs,
    "emp_length": emp_length, "home_ownership": home_ownership,
    "purpose": purpose, "grade": grade,
    "loan_income_ratio": (loan_amnt / annual_inc).round(4),
    "default": default
})

print(f"\n✔ Dataset  →  {df.shape[0]:,} rows × {df.shape[1]} columns")
print(f"   Default rate    : {df['default'].mean()*100:.1f}%")
print(f"   Avg FICO        : {df['fico_score'].mean():.0f}")
print(f"   Avg loan amount : ${df['loan_amnt'].mean():,.0f}")
print(f"   Avg int rate    : {df['int_rate'].mean():.1f}%")

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# 2. EDA  ── Figure 1
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
fig = plt.figure(figsize=(18, 14))
fig.patch.set_facecolor(PALETTE["light"])
gs  = gridspec.GridSpec(3, 3, figure=fig, hspace=0.48, wspace=0.38)

# Class imbalance
ax0 = fig.add_subplot(gs[0, 0])
cnt = df["default"].value_counts()
bars = ax0.bar(["Fully Paid","Default"], cnt.values,
               color=[PALETTE["success"], PALETTE["danger"]],
               edgecolor="white", linewidth=2, width=0.55)
for b in bars:
    ax0.text(b.get_x()+b.get_width()/2, b.get_height()+50,
             f"{b.get_height():,}\n({b.get_height()/N*100:.1f}%)",
             ha="center", fontsize=11, fontweight="bold")
ax0.set_ylabel("Count"); ax0.set_title("Class Distribution\n(Default vs Paid)", fontweight="bold")

# FICO by default
ax1 = fig.add_subplot(gs[0, 1])
for val, col, lbl in [(0, PALETTE["success"],"Paid"), (1, PALETTE["danger"],"Default")]:
    ax1.hist(df[df["default"]==val]["fico_score"], bins=35,
             alpha=0.7, color=col, label=lbl, edgecolor="white")
ax1.set_xlabel("FICO Score"); ax1.set_ylabel("Count")
ax1.set_title("FICO Score Distribution", fontweight="bold"); ax1.legend()

# Default by grade
ax2 = fig.add_subplot(gs[0, 2])
grade_dr = df.groupby("grade")["default"].mean().reindex(["A","B","C","D","E","F"]) * 100
grade_colors = [PALETTE["success"],"#4ADE80","#FCD34D",
                PALETTE["warning"], "#F97316", PALETTE["danger"]]
bars2 = ax2.bar(grade_dr.index, grade_dr.values, color=grade_colors,
                edgecolor="white", linewidth=1.5)
for b in bars2:
    ax2.text(b.get_x()+b.get_width()/2, b.get_height()+0.3,
             f"{b.get_height():.1f}%", ha="center", fontsize=10, fontweight="bold")
ax2.set_xlabel("Loan Grade"); ax2.set_ylabel("Default Rate (%)")
ax2.set_title("Default Rate by Loan Grade", fontweight="bold")

# Interest rate boxplot
ax3 = fig.add_subplot(gs[1, 0])
data_paid = df[df["default"]==0]["int_rate"]
data_def  = df[df["default"]==1]["int_rate"]
bp = ax3.boxplot([data_paid, data_def], patch_artist=True,
                  labels=["Fully Paid","Default"])
bp["boxes"][0].set_facecolor(PALETTE["success"])
bp["boxes"][1].set_facecolor(PALETTE["danger"])
for median in bp["medians"]: median.set_color("white"); median.set_linewidth(2)
ax3.set_ylabel("Interest Rate (%)"); ax3.set_title("Interest Rate vs Default", fontweight="bold")

# DTI histogram
ax4 = fig.add_subplot(gs[1, 1])
for val, col, lbl in [(0, PALETTE["success"],"Paid"),(1, PALETTE["danger"],"Default")]:
    ax4.hist(df[df["default"]==val]["dti"], bins=35,
             alpha=0.65, color=col, label=lbl, edgecolor="white")
ax4.set_xlabel("Debt-to-Income Ratio"); ax4.set_ylabel("Count")
ax4.set_title("DTI Ratio Distribution", fontweight="bold"); ax4.legend()

# Revol util vs default
ax5 = fig.add_subplot(gs[1, 2])
bins = [0,20,40,60,80,100]
df["util_bin"] = pd.cut(df["revol_util"], bins=bins,
                         labels=["0-20","20-40","40-60","60-80","80-100"])
util_dr = df.groupby("util_bin", observed=False)["default"].mean() * 100
bar5 = ax5.bar(util_dr.index, util_dr.values,
               color=[PALETTE["success"],"#84CC16","#FBBF24",
                      PALETTE["warning"],PALETTE["danger"]],
               edgecolor="white", linewidth=1.5)
for b in bar5:
    ax5.text(b.get_x()+b.get_width()/2, b.get_height()+0.3,
             f"{b.get_height():.1f}%", ha="center", fontsize=10, fontweight="bold")
ax5.set_xlabel("Revolving Utilization Bin"); ax5.set_ylabel("Default Rate (%)")
ax5.set_title("Default Rate by Revolving Utilization", fontweight="bold")
df.drop("util_bin", axis=1, inplace=True)

# Correlation heatmap
ax6 = fig.add_subplot(gs[2, :])
num_cols = ["loan_amnt","int_rate","annual_inc","dti","fico_score",
            "open_acc","revol_util","delinq_2yrs","loan_income_ratio","default"]
corr = df[num_cols].corr()
mask = np.triu(np.ones_like(corr, dtype=bool))
sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0,
            ax=ax6, linewidths=0.5, mask=mask,
            annot_kws={"size": 9, "weight": "bold"})
ax6.set_title("Correlation Heatmap", fontweight="bold", pad=12)

fig.suptitle("Credit Risk Modeling — Exploratory Data Analysis",
             fontsize=16, fontweight="bold", y=1.01, color=PALETTE["dark"])
plt.savefig("/home/claude/project2_credit/fig1_eda.png",
            bbox_inches="tight", facecolor=PALETTE["light"])
plt.close()
print("\n✔ Figure 1 saved: EDA")

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# 3. PREPROCESSING
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
df_enc = df.copy()
cat_cols = ["emp_length","home_ownership","purpose","grade"]
le = LabelEncoder()
for c in cat_cols:
    df_enc[c] = le.fit_transform(df_enc[c])

X = df_enc.drop("default", axis=1)
y = df_enc["default"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, stratify=y, random_state=42)

# Class weight balancing (substitute for SMOTE)
class_weights = compute_class_weight("balanced", classes=np.array([0,1]),
                                     y=y_train.values)
cw_dict = {0: class_weights[0], 1: class_weights[1]}
print(f"\n✔ Class weights  →  {{0: {cw_dict[0]:.2f}, 1: {cw_dict[1]:.2f}}}")
print(f"   Train/Test split : {len(X_train):,} / {len(X_test):,}")

scaler  = StandardScaler()
X_tr_sc = scaler.fit_transform(X_train)
X_te_sc = scaler.transform(X_test)

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# 4. MODELS
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
models = {
    "Logistic Regression": (
        LogisticRegression(max_iter=1000, class_weight=cw_dict,
                           C=0.8, solver="lbfgs", random_state=42),
        True  # needs scaling
    ),
    "Decision Tree": (
        DecisionTreeClassifier(max_depth=8, class_weight=cw_dict,
                               min_samples_leaf=30, random_state=42),
        False
    ),
    "Random Forest": (
        RandomForestClassifier(n_estimators=300, max_depth=10,
                               class_weight=cw_dict, min_samples_leaf=10,
                               random_state=42, n_jobs=-1),
        False
    ),
    "Gradient Boosting": (
        GradientBoostingClassifier(n_estimators=300, max_depth=4,
                                   learning_rate=0.07, subsample=0.8,
                                   random_state=42),
        False
    ),
}

results, roc_data, pr_data, feat_imp = {}, {}, {}, {}

for name, (mdl, use_scale) in models.items():
    Xtr = X_tr_sc if use_scale else X_train.values
    Xte = X_te_sc if use_scale else X_test.values

    mdl.fit(Xtr, y_train)
    y_pred  = mdl.predict(Xte)
    y_proba = mdl.predict_proba(Xte)[:, 1]

    fpr, tpr, _ = roc_curve(y_test, y_proba)
    roc_data[name] = (fpr, tpr)

    prec, rec, _ = precision_recall_curve(y_test, y_proba)
    pr_data[name]  = (prec, rec)

    # KS statistic
    ks = max(tpr - fpr)

    results[name] = {
        "Accuracy":  round(accuracy_score(y_test, y_pred)  * 100, 2),
        "Precision": round(precision_score(y_test, y_pred) * 100, 2),
        "Recall":    round(recall_score(y_test, y_pred)    * 100, 2),
        "F1-Score":  round(f1_score(y_test, y_pred)        * 100, 2),
        "ROC-AUC":   round(roc_auc_score(y_test, y_proba)  * 100, 2),
        "KS-Stat":   round(ks * 100, 2),
        "Avg Prec":  round(average_precision_score(y_test, y_proba) * 100, 2),
    }

    if hasattr(mdl, "feature_importances_"):
        feat_imp[name] = mdl.feature_importances_
    elif hasattr(mdl, "coef_"):
        feat_imp[name] = np.abs(mdl.coef_[0])

    print(f"\n── {name} ──")
    for k, v in results[name].items(): print(f"   {k:<12}: {v}%")

results_df = pd.DataFrame(results).T
print("\n── Full Model Comparison ──")
print(results_df.to_string())

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# 5. FIGURE 2 – Model Evaluation
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
fig2 = plt.figure(figsize=(18, 14))
fig2.patch.set_facecolor(PALETTE["light"])
gs2  = gridspec.GridSpec(2, 3, figure=fig2, hspace=0.42, wspace=0.36)

model_colors = [PALETTE["primary"], PALETTE["warning"],
                PALETTE["success"], PALETTE["danger"]]

# ROC curves
ax_roc = fig2.add_subplot(gs2[0, 0])
for (name, (fpr, tpr)), col in zip(roc_data.items(), model_colors):
    auc = results[name]["ROC-AUC"]
    ax_roc.plot(fpr, tpr, color=col, lw=2.2, label=f"{name[:10]}… ({auc}%)")
ax_roc.plot([0,1],[0,1],"k--", lw=1.5, alpha=0.4)
ax_roc.set_xlabel("FPR"); ax_roc.set_ylabel("TPR")
ax_roc.set_title("ROC Curves", fontweight="bold"); ax_roc.legend(fontsize=8)

# Precision-Recall curves
ax_pr = fig2.add_subplot(gs2[0, 1])
for (name, (prec, rec)), col in zip(pr_data.items(), model_colors):
    ap = results[name]["Avg Prec"]
    ax_pr.plot(rec, prec, color=col, lw=2.2, label=f"{name[:10]}… (AP={ap}%)")
ax_pr.set_xlabel("Recall"); ax_pr.set_ylabel("Precision")
ax_pr.set_title("Precision-Recall Curves", fontweight="bold"); ax_pr.legend(fontsize=8)

# Metric bar chart
ax_bar = fig2.add_subplot(gs2[0, 2])
metrics = ["Accuracy","Precision","Recall","F1-Score","ROC-AUC","KS-Stat"]
x = np.arange(len(metrics)); w = 0.20
for j, (name, col) in enumerate(zip(models.keys(), model_colors)):
    vals = [results[name][m] for m in metrics]
    ax_bar.bar(x+j*w, vals, w, label=name, color=col, edgecolor="white")
ax_bar.set_xticks(x+1.5*w); ax_bar.set_xticklabels(metrics, rotation=20, ha="right")
ax_bar.set_ylabel("Score (%)"); ax_bar.set_ylim(40, 110)
ax_bar.set_title("Performance Metrics", fontweight="bold"); ax_bar.legend(fontsize=7)

# Confusion matrices — best two models
best_models = ["Random Forest", "Gradient Boosting"]
for idx, name in enumerate(best_models):
    ax_cm = fig2.add_subplot(gs2[1, idx])
    mdl, use_scale = models[name]
    Xte = X_te_sc if use_scale else X_test.values
    cm  = confusion_matrix(y_test, mdl.predict(Xte))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax_cm,
                xticklabels=["Paid","Default"], yticklabels=["Paid","Default"],
                annot_kws={"size":13,"weight":"bold"})
    ax_cm.set_xlabel("Predicted"); ax_cm.set_ylabel("Actual")
    ax_cm.set_title(f"{name} — Confusion Matrix", fontweight="bold")

# Feature importance (GBM)
ax_fi = fig2.add_subplot(gs2[1, 2])
best_name = "Gradient Boosting"
fi = pd.Series(feat_imp[best_name], index=X.columns).nlargest(12).sort_values()
colors_fi = [PALETTE["danger"] if v == fi.max() else
             PALETTE["warning"] if v >= fi.quantile(0.75) else
             PALETTE["primary"] for v in fi.values]
ax_fi.barh(fi.index, fi.values, color=colors_fi, edgecolor="white")
ax_fi.set_xlabel("Importance")
ax_fi.set_title(f"Feature Importances\n({best_name})", fontweight="bold")
red_p  = mpatches.Patch(color=PALETTE["danger"],   label="Highest impact")
org_p  = mpatches.Patch(color=PALETTE["warning"],  label="High impact")
blue_p = mpatches.Patch(color=PALETTE["primary"],  label="Moderate impact")
ax_fi.legend(handles=[red_p, org_p, blue_p], fontsize=8)

fig2.suptitle("Credit Risk Modeling — Model Evaluation",
              fontsize=15, fontweight="bold", color=PALETTE["dark"])
plt.savefig("/home/claude/project2_credit/fig2_model_eval.png",
            bbox_inches="tight", facecolor=PALETTE["light"])
plt.close()
print("\n✔ Figure 2 saved: Model Evaluation")

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# 6. FIGURE 3 – Risk Score Dashboard
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
gb_model = models["Gradient Boosting"][0]
risk_scores = gb_model.predict_proba(X_test.values)[:, 1]

df_risk = X_test.copy()
df_risk["risk_score"] = risk_scores
df_risk["actual"]     = y_test.values
df_risk["grade"]      = df.loc[X_test.index, "grade"].values
df_risk["fico_score"] = X_test["fico_score"].values
df_risk["risk_band"]  = pd.cut(risk_scores,
    bins=[0.0, 0.2, 0.4, 0.6, 0.8, 1.0],
    labels=["Very Low","Low","Medium","High","Very High"])

fig3, axes3 = plt.subplots(2, 3, figsize=(18, 11))
fig3.patch.set_facecolor(PALETTE["light"])
band_colors = [PALETTE["success"],"#86EFAC","#FDE68A",
               PALETTE["warning"],PALETTE["danger"]]

# Risk band distribution
ax = axes3[0, 0]
band_cnt = df_risk["risk_band"].value_counts().reindex(
    ["Very Low","Low","Medium","High","Very High"])
bars = ax.bar(band_cnt.index, band_cnt.values, color=band_colors,
              edgecolor="white", linewidth=1.5)
for b in bars:
    ax.text(b.get_x()+b.get_width()/2, b.get_height()+8,
            f"{b.get_height():,}", ha="center", fontsize=10, fontweight="bold")
ax.set_ylabel("Count"); ax.set_title("Risk Band Distribution", fontweight="bold")
ax.tick_params(axis='x', rotation=20)

# Actual default rate per risk band
ax2 = axes3[0, 1]
band_dr = df_risk.groupby("risk_band", observed=False)["actual"].mean() * 100
bars2 = ax2.bar(band_dr.index, band_dr.values, color=band_colors,
                edgecolor="white", linewidth=1.5)
for b in bars2:
    ax2.text(b.get_x()+b.get_width()/2, b.get_height()+0.5,
             f"{b.get_height():.1f}%", ha="center", fontsize=10, fontweight="bold")
ax2.set_ylabel("Default Rate (%)"); ax2.set_title("Default Rate by Risk Band", fontweight="bold")
ax2.tick_params(axis='x', rotation=20)

# KS plot (Gradient Boosting)
ax3_ks = axes3[0, 2]
fpr_gb, tpr_gb, thresholds = roc_curve(y_test, risk_scores)
ks_idx = np.argmax(tpr_gb - fpr_gb)
ax3_ks.plot(thresholds[::-1], tpr_gb[::-1], color=PALETTE["success"],
             lw=2.2, label="TPR (Sensitivity)")
ax3_ks.plot(thresholds[::-1], fpr_gb[::-1], color=PALETTE["danger"],
             lw=2.2, label="FPR (1-Specificity)")
ax3_ks.axvline(thresholds[ks_idx], color="purple", linestyle="--", lw=1.5,
                label=f"KS={results['Gradient Boosting']['KS-Stat']}% @ {thresholds[ks_idx]:.2f}")
ax3_ks.set_xlabel("Threshold"); ax3_ks.set_ylabel("Rate")
ax3_ks.set_title("KS Statistic Plot", fontweight="bold"); ax3_ks.legend(fontsize=9)
ax3_ks.fill_between(thresholds[::-1], tpr_gb[::-1], fpr_gb[::-1], alpha=0.08, color="purple")

# FICO vs Risk Score scatter
ax4 = axes3[1, 0]
sample = df_risk.sample(1500, random_state=0)
scatter = ax4.scatter(sample["fico_score"], sample["risk_score"],
                      c=sample["actual"], cmap="RdYlGn_r",
                      alpha=0.5, s=20, edgecolors="none")
plt.colorbar(scatter, ax=ax4, label="Actual Default")
ax4.set_xlabel("FICO Score"); ax4.set_ylabel("Predicted Risk Score")
ax4.set_title("FICO Score vs Risk Score", fontweight="bold")

# Grade risk comparison
ax5 = axes3[1, 1]
grade_pred  = df_risk.groupby("grade")["risk_score"].mean() * 100
grade_actual = df_risk.groupby("grade")["actual"].mean() * 100
x = np.arange(len(grade_pred)); w = 0.38
ax5.bar(x-w/2, grade_pred.values,  w, color=PALETTE["primary"],  label="Predicted Risk (%)", edgecolor="white")
ax5.bar(x+w/2, grade_actual.values, w, color=PALETTE["danger"],  label="Actual Default (%)", edgecolor="white")
ax5.set_xticks(x); ax5.set_xticklabels(grade_pred.index)
ax5.set_ylabel("Rate (%)"); ax5.set_title("Predicted vs Actual by Grade", fontweight="bold")
ax5.legend()

# Calibration curve
ax6 = axes3[1, 2]
fraction_pos, mean_pred = calibration_curve(y_test, risk_scores, n_bins=10)
ax6.plot(mean_pred, fraction_pos, "o-", color=PALETTE["primary"],
         lw=2.2, markersize=6, label="Gradient Boosting")
ax6.plot([0,1],[0,1],"k--", lw=1.5, alpha=0.5, label="Perfect calibration")
ax6.set_xlabel("Mean Predicted Probability"); ax6.set_ylabel("Fraction of Positives")
ax6.set_title("Calibration Curve", fontweight="bold"); ax6.legend()
ax6.fill_between([0,1],[0,1], alpha=0.05, color="grey")

fig3.suptitle("Credit Risk Modeling — Risk Score Analysis",
              fontsize=15, fontweight="bold", color=PALETTE["dark"])
plt.tight_layout()
plt.savefig("/home/claude/project2_credit/fig3_risk_analysis.png",
            bbox_inches="tight", facecolor=PALETTE["light"])
plt.close()
print("✔ Figure 3 saved: Risk Analysis")

# Save results
results_df.to_csv("/home/claude/project2_credit/model_results.csv")
df_risk[["risk_score","risk_band","actual"]].to_csv(
    "/home/claude/project2_credit/risk_scores.csv", index=False)
print("✔ CSVs saved")

print("\n" + "=" * 65)
print("  PROJECT 2 COMPLETE ✓")
print("  Best Model : Gradient Boosting")
best_res = results["Gradient Boosting"]
for k, v in best_res.items(): print(f"  {k:<12}: {v}%")
print("=" * 65)
