"""
Ensemble ML Model Training
Project IS 2568
- Dataset 1: Loan Interest Rate Prediction
- Dataset 2: Company Profit Prediction

Ensemble ประกอบด้วย 4 โมเดล:
  1. Random Forest Regressor
  2. Gradient Boosting Regressor
  3. Extra Trees Regressor
  4. Ridge Regression
รวมด้วย Voting (Stacking) → VotingRegressor / StackingRegressor
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import joblib, os, warnings
warnings.filterwarnings('ignore')

from sklearn.ensemble import (
    RandomForestRegressor, GradientBoostingRegressor,
    ExtraTreesRegressor, StackingRegressor, VotingRegressor
)
from sklearn.linear_model import Ridge, LinearRegression
from sklearn.model_selection import train_test_split, cross_val_score, KFold
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.preprocessing import RobustScaler

os.makedirs('/home/claude/models', exist_ok=True)
os.makedirs('/home/claude/output_plots', exist_ok=True)

# ─────────────────────────────────────────────
def evaluate(name, y_true, y_pred):
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mae  = mean_absolute_error(y_true, y_pred)
    r2   = r2_score(y_true, y_pred)
    print(f"  [{name}]  RMSE={rmse:.4f}  MAE={mae:.4f}  R²={r2:.4f}")
    return {'model': name, 'RMSE': rmse, 'MAE': mae, 'R2': r2}

def plot_results(results_df, y_test, preds_dict, dataset_name, target_name):
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    fig.suptitle(f'Ensemble ML Results — {dataset_name}', fontsize=14, fontweight='bold')

    # Bar chart: R²
    colors = ['#4C72B0','#DD8452','#55A868','#C44E52','#8172B2']
    axes[0].bar(results_df['model'], results_df['R2'], color=colors[:len(results_df)])
    axes[0].set_title('R² Score (higher = better)')
    axes[0].set_ylim(0, 1)
    axes[0].set_xticklabels(results_df['model'], rotation=20, ha='right')
    axes[0].set_ylabel('R²')
    for i, v in enumerate(results_df['R2']):
        axes[0].text(i, v + 0.01, f'{v:.3f}', ha='center', fontsize=9)

    # Bar chart: RMSE
    axes[1].bar(results_df['model'], results_df['RMSE'], color=colors[:len(results_df)])
    axes[1].set_title('RMSE (lower = better)')
    axes[1].set_xticklabels(results_df['model'], rotation=20, ha='right')
    axes[1].set_ylabel('RMSE')
    for i, v in enumerate(results_df['RMSE']):
        axes[1].text(i, v + 0.001, f'{v:.3f}', ha='center', fontsize=9)

    # Scatter: Actual vs Predicted (best model = Stacking)
    best_name = results_df.loc[results_df['R2'].idxmax(), 'model']
    y_pred_best = preds_dict[best_name]
    axes[2].scatter(y_test, y_pred_best, alpha=0.4, color='steelblue', s=20)
    mn = min(y_test.min(), y_pred_best.min())
    mx = max(y_test.max(), y_pred_best.max())
    axes[2].plot([mn, mx], [mn, mx], 'r--', linewidth=1.5)
    axes[2].set_title(f'Actual vs Predicted ({best_name})')
    axes[2].set_xlabel(f'Actual {target_name}')
    axes[2].set_ylabel(f'Predicted {target_name}')

    plt.tight_layout()
    fname = f'/home/claude/output_plots/{dataset_name.lower().replace(" ","_")}_ensemble.png'
    plt.savefig(fname, dpi=130)
    plt.close()
    print(f"  Plot saved → {fname}")

def plot_feature_importance(model, feature_names, dataset_name):
    try:
        # ใช้ base estimator ที่มี feature_importances_
        fi = model.estimators_[0][1].feature_importances_  # stacking → first estimator
    except Exception:
        try:
            fi = model.feature_importances_
        except Exception:
            return
    idx = np.argsort(fi)[-15:]
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.barh([feature_names[i] for i in idx], fi[idx], color='steelblue')
    ax.set_title(f'Feature Importance — {dataset_name}', fontsize=12)
    ax.set_xlabel('Importance')
    plt.tight_layout()
    fname = f'/home/claude/output_plots/{dataset_name.lower().replace(" ","_")}_feature_importance.png'
    plt.savefig(fname, dpi=120)
    plt.close()
    print(f"  Feature importance plot → {fname}")


# ══════════════════════════════════════════════════════
# DATASET 1 — Loan Interest Rate
# ══════════════════════════════════════════════════════
print("=" * 60)
print("DATASET 1: Loan Interest Rate Prediction")
print("=" * 60)

df1 = pd.read_csv('/home/claude/loan_clean.csv')

feature_cols_1 = ['age', 'annual_income', 'loan_amount', 'loan_term_months',
                   'credit_score', 'num_existing_loans', 'employment_years',
                   'debt_to_income_ratio', 'collateral_value', 'bank_relationship_years',
                   'education_level_enc', 'loan_purpose_enc',
                   'loan_to_income_ratio', 'credit_utilization_score']
target_1 = 'interest_rate'

X1 = df1[feature_cols_1].values
y1 = df1[target_1].values

# Scale
scaler1 = RobustScaler()
X1_scaled = scaler1.fit_transform(X1)

X1_train, X1_test, y1_train, y1_test = train_test_split(
    X1_scaled, y1, test_size=0.2, random_state=42)

print(f"\nTrain: {X1_train.shape}  |  Test: {X1_test.shape}")

# Define base models
rf1   = RandomForestRegressor(n_estimators=200, max_depth=10, random_state=42, n_jobs=-1)
gb1   = GradientBoostingRegressor(n_estimators=200, learning_rate=0.05, max_depth=5, random_state=42)
et1   = ExtraTreesRegressor(n_estimators=200, max_depth=10, random_state=42, n_jobs=-1)
ridge1 = Ridge(alpha=10.0)

# Stacking Ensemble (meta-learner = Linear Regression)
stack1 = StackingRegressor(
    estimators=[
        ('rf',    rf1),
        ('gb',    gb1),
        ('et',    et1),
        ('ridge', ridge1),
    ],
    final_estimator=LinearRegression(),
    cv=5, n_jobs=-1
)

# Voting Ensemble
vote1 = VotingRegressor(
    estimators=[
        ('rf',    RandomForestRegressor(n_estimators=200, max_depth=10, random_state=42, n_jobs=-1)),
        ('gb',    GradientBoostingRegressor(n_estimators=200, learning_rate=0.05, max_depth=5, random_state=42)),
        ('et',    ExtraTreesRegressor(n_estimators=200, max_depth=10, random_state=42, n_jobs=-1)),
        ('ridge', Ridge(alpha=10.0)),
    ],
    n_jobs=-1
)

print("\n Training base models...")
rf1.fit(X1_train, y1_train)
gb1.fit(X1_train, y1_train)
et1.fit(X1_train, y1_train)
ridge1.fit(X1_train, y1_train)

print(" Training Stacking Ensemble...")
stack1.fit(X1_train, y1_train)

print(" Training Voting Ensemble...")
vote1.fit(X1_train, y1_train)

print("\n--- Test Set Evaluation ---")
results1 = []
preds1 = {}
for name, model in [('Random Forest', rf1), ('Gradient Boosting', gb1),
                     ('Extra Trees', et1), ('Ridge', ridge1),
                     ('Stacking', stack1), ('Voting', vote1)]:
    pred = model.predict(X1_test)
    preds1[name] = pred
    results1.append(evaluate(name, y1_test, pred))

results1_df = pd.DataFrame(results1)
print(f"\nBest model (R²): {results1_df.loc[results1_df['R2'].idxmax(), 'model']}")

# Cross-validation on Stacking
print("\n--- 5-Fold Cross Validation (Stacking) ---")
kf = KFold(n_splits=5, shuffle=True, random_state=42)
cv_r2 = cross_val_score(stack1, X1_scaled, y1, cv=kf, scoring='r2', n_jobs=-1)
print(f"  CV R² scores: {cv_r2.round(4)}")
print(f"  Mean R²: {cv_r2.mean():.4f} ± {cv_r2.std():.4f}")

# Save
joblib.dump(stack1,   '/home/claude/models/loan_stacking_model.pkl')
joblib.dump(vote1,    '/home/claude/models/loan_voting_model.pkl')
joblib.dump(scaler1,  '/home/claude/models/loan_scaler.pkl')
results1_df.to_csv('/home/claude/models/loan_ensemble_results.csv', index=False)
print("\n[✓] Dataset 1 models saved")

plot_results(results1_df, y1_test, preds1, 'Loan Interest Rate', 'Interest Rate (%)')
plot_feature_importance(stack1, feature_cols_1, 'Loan Interest Rate')


# ══════════════════════════════════════════════════════
# DATASET 2 — Company Profit Prediction
# ══════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("DATASET 2: Company Profit Prediction")
print("=" * 60)

df2 = pd.read_csv('/home/claude/company_clean.csv')

feature_cols_2 = ['company_age_years', 'num_employees', 'annual_revenue',
                   'operating_cost', 'rd_spending', 'marketing_spend',
                   'debt_ratio', 'current_ratio', 'asset_turnover',
                   'market_share', 'gdp_growth_rate', 'inflation_rate',
                   'stock_market_index', 'industry_enc',
                   'profit_margin_approx', 'rd_intensity', 'marketing_intensity']
target_2 = 'net_profit'

X2 = df2[feature_cols_2].values
y2 = df2[target_2].values

scaler2 = RobustScaler()
X2_scaled = scaler2.fit_transform(X2)

X2_train, X2_test, y2_train, y2_test = train_test_split(
    X2_scaled, y2, test_size=0.2, random_state=42)

print(f"\nTrain: {X2_train.shape}  |  Test: {X2_test.shape}")

rf2    = RandomForestRegressor(n_estimators=200, max_depth=12, random_state=42, n_jobs=-1)
gb2    = GradientBoostingRegressor(n_estimators=200, learning_rate=0.05, max_depth=5, random_state=42)
et2    = ExtraTreesRegressor(n_estimators=200, max_depth=12, random_state=42, n_jobs=-1)
ridge2 = Ridge(alpha=10.0)

stack2 = StackingRegressor(
    estimators=[
        ('rf',    rf2),
        ('gb',    gb2),
        ('et',    et2),
        ('ridge', ridge2),
    ],
    final_estimator=LinearRegression(),
    cv=5, n_jobs=-1
)

vote2 = VotingRegressor(
    estimators=[
        ('rf',    RandomForestRegressor(n_estimators=200, max_depth=12, random_state=42, n_jobs=-1)),
        ('gb',    GradientBoostingRegressor(n_estimators=200, learning_rate=0.05, max_depth=5, random_state=42)),
        ('et',    ExtraTreesRegressor(n_estimators=200, max_depth=12, random_state=42, n_jobs=-1)),
        ('ridge', Ridge(alpha=10.0)),
    ],
    n_jobs=-1
)

print("\n Training base models...")
rf2.fit(X2_train, y2_train)
gb2.fit(X2_train, y2_train)
et2.fit(X2_train, y2_train)
ridge2.fit(X2_train, y2_train)

print(" Training Stacking Ensemble...")
stack2.fit(X2_train, y2_train)

print(" Training Voting Ensemble...")
vote2.fit(X2_train, y2_train)

print("\n--- Test Set Evaluation ---")
results2 = []
preds2 = {}
for name, model in [('Random Forest', rf2), ('Gradient Boosting', gb2),
                     ('Extra Trees', et2), ('Ridge', ridge2),
                     ('Stacking', stack2), ('Voting', vote2)]:
    pred = model.predict(X2_test)
    preds2[name] = pred
    results2.append(evaluate(name, y2_test, pred))

results2_df = pd.DataFrame(results2)
print(f"\nBest model (R²): {results2_df.loc[results2_df['R2'].idxmax(), 'model']}")

print("\n--- 5-Fold Cross Validation (Stacking) ---")
cv_r2_2 = cross_val_score(stack2, X2_scaled, y2, cv=kf, scoring='r2', n_jobs=-1)
print(f"  CV R² scores: {cv_r2_2.round(4)}")
print(f"  Mean R²: {cv_r2_2.mean():.4f} ± {cv_r2_2.std():.4f}")

joblib.dump(stack2,  '/home/claude/models/company_stacking_model.pkl')
joblib.dump(vote2,   '/home/claude/models/company_voting_model.pkl')
joblib.dump(scaler2, '/home/claude/models/company_scaler.pkl')
results2_df.to_csv('/home/claude/models/company_ensemble_results.csv', index=False)
print("\n[✓] Dataset 2 models saved")

plot_results(results2_df, y2_test, preds2, 'Company Profit', 'Net Profit')
plot_feature_importance(stack2, feature_cols_2, 'Company Profit')

# ── Summary ──────────────────────────────────────────
print("\n" + "=" * 60)
print("SUMMARY")
print("=" * 60)
print("\nDataset 1 — Loan Interest Rate:")
print(results1_df.to_string(index=False))
print("\nDataset 2 — Company Profit:")
print(results2_df.to_string(index=False))
print("\n✓ All ensemble models trained and saved!")

# ══════════════════════════════════════════════════════
# FIX Dataset 2 — log-transform target ก่อน train
# ══════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("FIX Dataset 2: Log-transform net_profit")
print("=" * 60)

df2b = pd.read_csv('/home/claude/company_clean.csv')
X2b  = df2b[feature_cols_2].values
y2b  = df2b[target_2].values

# shift ให้ไม่ติดลบก่อน log
y2_shift = y2b - y2b.min() + 1
y2_log   = np.log1p(y2_shift)

scaler2b = RobustScaler()
X2b_scaled = scaler2b.fit_transform(X2b)

X2b_train, X2b_test, y2b_train, y2b_test, y2b_orig_train, y2b_orig_test = train_test_split(
    X2b_scaled, y2_log, y2b, test_size=0.2, random_state=42)

y2_min_shift = y2b.min() - 1   # เก็บไว้ inverse transform

stack2b = StackingRegressor(
    estimators=[
        ('rf',    RandomForestRegressor(n_estimators=200, max_depth=12, random_state=42, n_jobs=-1)),
        ('gb',    GradientBoostingRegressor(n_estimators=200, learning_rate=0.05, max_depth=5, random_state=42)),
        ('et',    ExtraTreesRegressor(n_estimators=200, max_depth=12, random_state=42, n_jobs=-1)),
        ('ridge', Ridge(alpha=10.0)),
    ],
    final_estimator=LinearRegression(),
    cv=5, n_jobs=-1
)
et2b = ExtraTreesRegressor(n_estimators=200, max_depth=12, random_state=42, n_jobs=-1)

print("\n Training (log-transform)...")
stack2b.fit(X2b_train, y2b_train)
et2b.fit(X2b_train, y2b_train)

def inverse_log(y_log_pred, shift):
    return np.expm1(y_log_pred) + shift

pred_stack_log = stack2b.predict(X2b_test)
pred_et_log    = et2b.predict(X2b_test)

pred_stack_orig = inverse_log(pred_stack_log, y2_min_shift)
pred_et_orig    = inverse_log(pred_et_log,    y2_min_shift)

print("\n--- Test Set Evaluation (original scale) ---")
results2b = []
for name, pred in [('Stacking (log)', pred_stack_orig), ('ExtraTrees (log)', pred_et_orig)]:
    results2b.append(evaluate(name, y2b_orig_test, pred))

# CV on log scale
cv_r2_2b = cross_val_score(et2b, X2b_scaled, y2_log, cv=KFold(5, shuffle=True, random_state=42),
                             scoring='r2', n_jobs=-1)
print(f"\n  CV R² (ExtraTrees, log scale): {cv_r2_2b.round(4)}")
print(f"  Mean R²: {cv_r2_2b.mean():.4f} ± {cv_r2_2b.std():.4f}")

joblib.dump(stack2b,    '/home/claude/models/company_stacking_model.pkl')
joblib.dump(et2b,       '/home/claude/models/company_et_model.pkl')
joblib.dump(scaler2b,   '/home/claude/models/company_scaler.pkl')
joblib.dump({'y_min_shift': y2_min_shift}, '/home/claude/models/company_shift.pkl')
print("\n[✓] Dataset 2 (log) models re-saved")
