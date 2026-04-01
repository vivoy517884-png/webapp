"""
Neural Network Model Training — Final Version
Project IS 2568
Dataset 1: Loan Interest Rate  →  MLP Deep (256-128-64-32), ReLU, Adam
Dataset 2: Company Profit      →  MLP Shallow (64-32), ReLU, Adam + StandardScaler on X & y
"""

import pandas as pd
import numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
import joblib, os, warnings
warnings.filterwarnings('ignore')

from sklearn.neural_network import MLPRegressor
from sklearn.model_selection import train_test_split, cross_val_score, KFold
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.preprocessing import RobustScaler, StandardScaler

os.makedirs('models', exist_ok=True)
os.makedirs('output_plots', exist_ok=True)

kf = KFold(n_splits=5, shuffle=True, random_state=42)

# ══ Dataset 1 ══════════════════════════════════════════
feature_cols_1 = ['age','annual_income','loan_amount','loan_term_months',
                   'credit_score','num_existing_loans','employment_years',
                   'debt_to_income_ratio','collateral_value','bank_relationship_years',
                   'education_level_enc','loan_purpose_enc',
                   'loan_to_income_ratio','credit_utilization_score']

df1 = pd.read_csv('loan_clean.csv')
X1 = df1[feature_cols_1].values; y1 = df1['interest_rate'].values
scaler1 = RobustScaler()
X1s = scaler1.fit_transform(X1)
X1_tr, X1_te, y1_tr, y1_te = train_test_split(X1s, y1, test_size=0.2, random_state=42)

mlp1 = MLPRegressor(hidden_layer_sizes=(256,128,64,32), activation='relu', solver='adam',
                    alpha=0.001, learning_rate='adaptive', learning_rate_init=0.001,
                    max_iter=500, early_stopping=True, validation_fraction=0.1,
                    n_iter_no_change=20, random_state=42)
mlp1.fit(X1_tr, y1_tr)
pred1 = mlp1.predict(X1_te)
r2_1  = r2_score(y1_te, pred1)
print(f"[DS1] R2={r2_1:.4f}  RMSE={np.sqrt(mean_squared_error(y1_te,pred1)):.4f}")
cv1 = cross_val_score(mlp1, X1s, y1, cv=kf, scoring='r2')
print(f"[DS1] CV R2 mean={cv1.mean():.4f} ± {cv1.std():.4f}")

joblib.dump(mlp1,   'models/loan_nn_model.pkl')
joblib.dump(scaler1,'models/loan_nn_scaler.pkl')

# ══ Dataset 2 ══════════════════════════════════════════
feature_cols_2 = ['company_age_years','num_employees','annual_revenue','operating_cost',
                   'rd_spending','marketing_spend','debt_ratio','current_ratio',
                   'asset_turnover','market_share','gdp_growth_rate','inflation_rate',
                   'stock_market_index','industry_enc',
                   'profit_margin_approx','rd_intensity','marketing_intensity']

df2 = pd.read_csv('company_clean.csv')
X2 = df2[feature_cols_2].values; y2 = df2['net_profit'].values
scaler_X2 = StandardScaler(); scaler_y2 = StandardScaler()
X2s  = scaler_X2.fit_transform(X2)
y2s  = scaler_y2.fit_transform(y2.reshape(-1,1)).ravel()
X2_tr, X2_te, y2_tr, y2_te, y2_raw_tr, y2_raw_te = train_test_split(
    X2s, y2s, y2, test_size=0.2, random_state=42)

mlp2 = MLPRegressor(hidden_layer_sizes=(64,32), activation='relu', solver='adam',
                    alpha=0.001, learning_rate='adaptive', learning_rate_init=0.001,
                    max_iter=1000, early_stopping=True, validation_fraction=0.1,
                    n_iter_no_change=30, random_state=42)
mlp2.fit(X2_tr, y2_tr)
pred2_raw = scaler_y2.inverse_transform(mlp2.predict(X2_te).reshape(-1,1)).ravel()
r2_2 = r2_score(y2_raw_te, pred2_raw)
print(f"[DS2] R2={r2_2:.4f}  RMSE={np.sqrt(mean_squared_error(y2_raw_te,pred2_raw)):.2f}")
cv2 = cross_val_score(mlp2, X2s, y2s, cv=kf, scoring='r2')
print(f"[DS2] CV R2 mean={cv2.mean():.4f} ± {cv2.std():.4f}")

joblib.dump(mlp2,    'models/company_nn_model.pkl')
joblib.dump(scaler_X2,'models/company_nn_scaler_X.pkl')
joblib.dump(scaler_y2,'models/company_nn_scaler_y.pkl')
print("Done!")
