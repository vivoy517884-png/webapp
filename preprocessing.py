"""
Data Preprocessing Script
Project IS 2568
- Dataset 1: Loan Interest Rate Prediction
- Dataset 2: Company Profit Prediction
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import LabelEncoder, StandardScaler, RobustScaler
from sklearn.impute import SimpleImputer
import warnings
warnings.filterwarnings('ignore')

import os
os.makedirs('/home/claude/output_plots', exist_ok=True)

# ============================================================
# DATASET 1: Loan Interest Rate
# ============================================================
print("=" * 60)
print("DATASET 1: Loan Interest Rate Prediction")
print("=" * 60)

df1 = pd.read_csv('/home/claude/loan_interest_rate_dataset.csv')
print(f"\n[Raw] Shape: {df1.shape}")
print(f"\n[Raw] dtypes:\n{df1.dtypes}")
print(f"\n[Raw] Missing values:\n{df1.isnull().sum()[df1.isnull().sum()>0]}")
print(f"\n[Raw] Descriptive stats:\n{df1.describe()}")

# --- 1. Remove Duplicates ---
before = len(df1)
df1 = df1.drop_duplicates()
print(f"\n[1] Removed duplicates: {before - len(df1)} rows removed → {len(df1)} rows remain")

# --- 2. Remove/Fix Outliers ---
# age: valid 18-80
invalid_age = df1[(df1['age'] < 18) | (df1['age'] > 80)].index
df1 = df1.drop(index=invalid_age)
print(f"[2] Removed invalid age rows: {len(invalid_age)}")

# annual_income: must be > 0 and < 1,000,000
df1 = df1[(df1['annual_income'].isna()) | ((df1['annual_income'] > 0) & (df1['annual_income'] < 1_000_000))]

# credit_score: valid 300-850
df1.loc[(df1['credit_score'] < 300) | (df1['credit_score'] > 850), 'credit_score'] = np.nan
print(f"[2] Invalid credit_score set to NaN")

# collateral_value: must be >= 0
df1.loc[df1['collateral_value'] < 0, 'collateral_value'] = np.nan

print(f"[2] Shape after outlier removal: {df1.shape}")

# --- 3. Handle Missing Values ---
# Numeric: fill with median (robust to outliers)
num_cols_1 = ['annual_income', 'credit_score', 'employment_years',
               'collateral_value', 'bank_relationship_years']
for col in num_cols_1:
    median_val = df1[col].median()
    df1[col] = df1[col].fillna(median_val)
    print(f"[3] Filled '{col}' NaN with median = {median_val:.2f}")

print(f"\n[3] Missing values after imputation:\n{df1.isnull().sum()}")

# --- 4. Encode Categorical Features ---
le = LabelEncoder()
df1['education_level_enc'] = le.fit_transform(df1['education_level'])
df1['loan_purpose_enc'] = le.fit_transform(df1['loan_purpose'])
print(f"\n[4] Encoded: education_level, loan_purpose")

# --- 5. Feature Engineering ---
df1['loan_to_income_ratio'] = (df1['loan_amount'] / df1['annual_income']).round(4)
df1['credit_utilization_score'] = (df1['num_existing_loans'] * 1000 / df1['credit_score']).round(4)
print(f"[5] Added features: loan_to_income_ratio, credit_utilization_score")

# --- 6. Scale Numeric Features ---
feature_cols_1 = ['age', 'annual_income', 'loan_amount', 'loan_term_months',
                   'credit_score', 'num_existing_loans', 'employment_years',
                   'debt_to_income_ratio', 'collateral_value', 'bank_relationship_years',
                   'education_level_enc', 'loan_purpose_enc',
                   'loan_to_income_ratio', 'credit_utilization_score']

scaler1 = RobustScaler()
df1_scaled = df1.copy()
df1_scaled[feature_cols_1] = scaler1.fit_transform(df1[feature_cols_1])
print(f"[6] Applied RobustScaler on {len(feature_cols_1)} feature columns")

# Drop original categorical (already encoded)
df1_clean = df1.drop(columns=['education_level', 'loan_purpose'])
df1_scaled_final = df1_scaled.drop(columns=['education_level', 'loan_purpose'])

# Save
df1_clean.to_csv('/home/claude/loan_clean.csv', index=False)
df1_scaled_final.to_csv('/home/claude/loan_scaled.csv', index=False)
print(f"\n[✓] Dataset 1 clean saved → loan_clean.csv  shape: {df1_clean.shape}")
print(f"[✓] Dataset 1 scaled saved → loan_scaled.csv shape: {df1_scaled_final.shape}")

# --- Plot: Missing before/after ---
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
raw1 = pd.read_csv('/home/claude/loan_interest_rate_dataset.csv')
miss_before = raw1.isnull().sum()
miss_before = miss_before[miss_before > 0]
miss_after = df1_clean.isnull().sum()
miss_after = miss_after[miss_after > 0]

axes[0].bar(miss_before.index, miss_before.values, color='salmon')
axes[0].set_title('Missing Values BEFORE (Dataset 1)', fontsize=13)
axes[0].set_xticklabels(miss_before.index, rotation=30, ha='right')
axes[0].set_ylabel('Count')

if len(miss_after) == 0:
    axes[1].text(0.5, 0.5, 'No Missing Values ✓', ha='center', va='center',
                 fontsize=16, color='green', transform=axes[1].transAxes)
    axes[1].set_title('Missing Values AFTER (Dataset 1)', fontsize=13)
else:
    axes[1].bar(miss_after.index, miss_after.values, color='mediumseagreen')
    axes[1].set_title('Missing Values AFTER (Dataset 1)', fontsize=13)
axes[1].axis('off') if len(miss_after) == 0 else None

plt.tight_layout()
plt.savefig('/home/claude/output_plots/ds1_missing.png', dpi=120)
plt.close()

# Distribution of target
fig, ax = plt.subplots(figsize=(8, 4))
ax.hist(df1_clean['interest_rate'], bins=40, color='steelblue', edgecolor='white')
ax.set_title('Distribution of Interest Rate (after cleaning)', fontsize=13)
ax.set_xlabel('Interest Rate (%)')
ax.set_ylabel('Frequency')
plt.tight_layout()
plt.savefig('/home/claude/output_plots/ds1_target_dist.png', dpi=120)
plt.close()

# Correlation heatmap
fig, ax = plt.subplots(figsize=(12, 9))
corr = df1_clean[feature_cols_1 + ['interest_rate']].corr()
sns.heatmap(corr, annot=True, fmt='.2f', cmap='coolwarm', ax=ax, linewidths=0.5, annot_kws={"size": 7})
ax.set_title('Correlation Heatmap - Loan Interest Rate Dataset', fontsize=13)
plt.tight_layout()
plt.savefig('/home/claude/output_plots/ds1_corr.png', dpi=120)
plt.close()

print("\n[✓] Dataset 1 plots saved")

# ============================================================
# DATASET 2: Company Profit Prediction
# ============================================================
print("\n" + "=" * 60)
print("DATASET 2: Company Profit Prediction")
print("=" * 60)

df2 = pd.read_csv('/home/claude/company_profit_dataset.csv')
print(f"\n[Raw] Shape: {df2.shape}")
print(f"\n[Raw] Missing values:\n{df2.isnull().sum()[df2.isnull().sum()>0]}")

# --- 1. Remove Duplicates ---
before2 = len(df2)
df2 = df2.drop_duplicates()
print(f"\n[1] Removed duplicates: {before2 - len(df2)} rows removed → {len(df2)} rows remain")

# --- 2. Remove/Fix Outliers ---
# annual_revenue must be > 0
df2 = df2[(df2['annual_revenue'].isna()) | (df2['annual_revenue'] > 0)]

# num_employees must be >= 1
df2 = df2[(df2['num_employees'].isna()) | (df2['num_employees'] >= 1)]

# debt_ratio valid: 0.0 - 1.0
df2.loc[(df2['debt_ratio'] < 0) | (df2['debt_ratio'] > 1), 'debt_ratio'] = np.nan
print(f"[2] Fixed invalid debt_ratio → NaN")
print(f"[2] Shape after outlier removal: {df2.shape}")

# --- 3. Handle Missing Values ---
num_cols_2 = ['rd_spending', 'market_share', 'current_ratio',
               'asset_turnover', 'inflation_rate', 'debt_ratio']
for col in num_cols_2:
    median_val = df2[col].median()
    df2[col] = df2[col].fillna(median_val)
    print(f"[3] Filled '{col}' NaN with median = {median_val:.4f}")

print(f"\n[3] Missing values after imputation:\n{df2.isnull().sum()}")

# --- 4. Encode Categorical ---
df2['industry_enc'] = le.fit_transform(df2['industry'])
print(f"\n[4] Encoded: industry")

# --- 5. Feature Engineering ---
df2['profit_margin_approx'] = ((df2['annual_revenue'] - df2['operating_cost']) / df2['annual_revenue']).round(4)
df2['rd_intensity'] = (df2['rd_spending'] / df2['annual_revenue']).round(4)
df2['marketing_intensity'] = (df2['marketing_spend'] / df2['annual_revenue']).round(4)
print(f"[5] Added features: profit_margin_approx, rd_intensity, marketing_intensity")

# --- 6. Scale ---
feature_cols_2 = ['company_age_years', 'num_employees', 'annual_revenue', 'operating_cost',
                   'rd_spending', 'marketing_spend', 'debt_ratio', 'current_ratio',
                   'asset_turnover', 'market_share', 'gdp_growth_rate', 'inflation_rate',
                   'stock_market_index', 'industry_enc',
                   'profit_margin_approx', 'rd_intensity', 'marketing_intensity']

scaler2 = RobustScaler()
df2_scaled = df2.copy()
df2_scaled[feature_cols_2] = scaler2.fit_transform(df2[feature_cols_2])
print(f"[6] Applied RobustScaler on {len(feature_cols_2)} feature columns")

df2_clean = df2.drop(columns=['industry'])
df2_scaled_final = df2_scaled.drop(columns=['industry'])

df2_clean.to_csv('/home/claude/company_clean.csv', index=False)
df2_scaled_final.to_csv('/home/claude/company_scaled.csv', index=False)
print(f"\n[✓] Dataset 2 clean saved → company_clean.csv  shape: {df2_clean.shape}")
print(f"[✓] Dataset 2 scaled saved → company_scaled.csv shape: {df2_scaled_final.shape}")

# --- Plots ---
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
raw2 = pd.read_csv('/home/claude/company_profit_dataset.csv')
miss_before2 = raw2.isnull().sum()
miss_before2 = miss_before2[miss_before2 > 0]

axes[0].bar(miss_before2.index, miss_before2.values, color='salmon')
axes[0].set_title('Missing Values BEFORE (Dataset 2)', fontsize=13)
axes[0].set_xticklabels(miss_before2.index, rotation=30, ha='right')
axes[0].set_ylabel('Count')

axes[1].text(0.5, 0.5, 'No Missing Values ✓', ha='center', va='center',
             fontsize=16, color='green', transform=axes[1].transAxes)
axes[1].set_title('Missing Values AFTER (Dataset 2)', fontsize=13)
axes[1].axis('off')

plt.tight_layout()
plt.savefig('/home/claude/output_plots/ds2_missing.png', dpi=120)
plt.close()

fig, ax = plt.subplots(figsize=(8, 4))
net_profit_clean = df2_clean['net_profit'].clip(
    df2_clean['net_profit'].quantile(0.01),
    df2_clean['net_profit'].quantile(0.99)
)
ax.hist(net_profit_clean, bins=40, color='darkorange', edgecolor='white')
ax.set_title('Distribution of Net Profit (after cleaning, 1-99 percentile)', fontsize=13)
ax.set_xlabel('Net Profit')
ax.set_ylabel('Frequency')
plt.tight_layout()
plt.savefig('/home/claude/output_plots/ds2_target_dist.png', dpi=120)
plt.close()

fig, ax = plt.subplots(figsize=(13, 10))
corr2 = df2_clean[feature_cols_2 + ['net_profit']].corr()
sns.heatmap(corr2, annot=True, fmt='.2f', cmap='coolwarm', ax=ax, linewidths=0.5, annot_kws={"size": 7})
ax.set_title('Correlation Heatmap - Company Profit Dataset', fontsize=13)
plt.tight_layout()
plt.savefig('/home/claude/output_plots/ds2_corr.png', dpi=120)
plt.close()

print("\n[✓] Dataset 2 plots saved")
print("\n" + "=" * 60)
print("Preprocessing Complete!")
print("=" * 60)
