import streamlit as st
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

def show():
    st.markdown("""
    <h1 style='font-family:"Space Mono",monospace;'>
        🤖 Machine Learning — Ensemble Model
    </h1>
    <p style='color:#64748b;'>
        อธิบายแนวทางการพัฒนาตั้งแต่การเตรียมข้อมูล ทฤษฎีอัลกอริทึม และขั้นตอนการพัฒนา
    </p>
    <hr style='border-color:#1e2d45;'>
    """, unsafe_allow_html=True)

    tab1, tab2, tab3, tab4 = st.tabs([
        "📦 เตรียมข้อมูล",
        "📐 ทฤษฎีอัลกอริทึม",
        "🔧 ขั้นตอนพัฒนา",
        "📊 ผลลัพธ์",
    ])

    # ── Tab 1: Data Prep ──────────────────────────────────
    with tab1:
        st.markdown("<div class='section-header'><h3 style='margin:0'>การเตรียมข้อมูล (Data Preprocessing)</h3></div>", unsafe_allow_html=True)

        steps_data = [
            ("1. ลบข้อมูลซ้ำ (Remove Duplicates)",
             "ใช้ <code>drop_duplicates()</code> เพื่อลบแถวที่ซ้ำกัน<br>"
             "Dataset 1: ลบออก 15 แถว → เหลือ 1,000 แถว<br>"
             "Dataset 2: ลบออก 12 แถว → เหลือ 800 แถว"),
            ("2. จัดการ Outliers",
             "ตรวจสอบค่าที่ผิดปกติด้วย domain knowledge<br>"
             "• age ต้องอยู่ระหว่าง 18–80 ปี (ลบแถวที่ผิดปกติ)<br>"
             "• credit_score ต้องอยู่ระหว่าง 300–850 (set เป็น NaN แล้ว impute)<br>"
             "• annual_revenue และ num_employees ต้องมากกว่า 0"),
            ("3. จัดการค่าขาดหาย (Missing Values)",
             "ใช้ <b>Median Imputation</b> สำหรับทุก numeric column<br>"
             "เหตุผล: Median ทนทานต่อ outliers ได้ดีกว่า Mean<br>"
             "Dataset 1: impute 5 columns | Dataset 2: impute 6 columns"),
            ("4. Encode Categorical Features",
             "ใช้ <b>LabelEncoder</b> แปลงข้อมูล categorical เป็นตัวเลข<br>"
             "• education_level (High School/Bachelor/Master/PhD/Vocational) → 0-4<br>"
             "• loan_purpose (Home/Car/Business/Education/Personal) → 0-4<br>"
             "• industry (Technology/Finance/Healthcare/...) → 0-5"),
            ("5. Feature Engineering",
             "สร้าง features ใหม่จาก features เดิม<br>"
             "Dataset 1: <code>loan_to_income_ratio</code> = loan_amount / annual_income<br>"
             "Dataset 1: <code>credit_utilization_score</code> = num_existing_loans × 1000 / credit_score<br>"
             "Dataset 2: <code>profit_margin_approx</code>, <code>rd_intensity</code>, <code>marketing_intensity</code>"),
            ("6. Feature Scaling",
             "ใช้ <b>RobustScaler</b> (ทนทานต่อ outliers ดีกว่า StandardScaler)<br>"
             "RobustScaler: <code>X' = (X - median) / IQR</code><br>"
             "ปรับ scale ทุก numeric feature ก่อนส่งเข้าโมเดล"),
        ]

        for title, desc in steps_data:
            st.markdown(f"""
            <div class="info-box" style='margin:.6rem 0;'>
                <div style='font-weight:600; color:#00d4aa; margin-bottom:.4rem;'>{title}</div>
                <div style='color:#94a3b8; font-size:.9rem; line-height:1.7;'>{desc}</div>
            </div>
            """, unsafe_allow_html=True)

        st.markdown("<div class='section-header'><h3 style='margin:0'>สรุปข้อมูลหลัง Preprocessing</h3></div>", unsafe_allow_html=True)
        col1, col2 = st.columns(2)
        with col1:
            st.markdown("**Dataset 1 — Loan Interest Rate**")
            df_sum1 = pd.DataFrame({
                'รายการ': ['แถวดิบ', 'หลัง Preprocessing', 'Feature (ก่อน)', 'Feature (หลัง)'],
                'ค่า': ['1,015', '980', '12', '14 (+ 2 engineered)']
            })
            st.dataframe(df_sum1, hide_index=True, use_container_width=True)
        with col2:
            st.markdown("**Dataset 2 — Company Profit**")
            df_sum2 = pd.DataFrame({
                'รายการ': ['แถวดิบ', 'หลัง Preprocessing', 'Feature (ก่อน)', 'Feature (หลัง)'],
                'ค่า': ['812', '787', '14', '17 (+ 3 engineered)']
            })
            st.dataframe(df_sum2, hide_index=True, use_container_width=True)

    # ── Tab 2: Theory ─────────────────────────────────────
    with tab2:
        st.markdown("<div class='section-header'><h3 style='margin:0'>ทฤษฎีอัลกอริทึม Ensemble Learning</h3></div>", unsafe_allow_html=True)

        st.markdown("""
        <div class="info-box">
            <b style='color:#00d4aa; font-size:1.1rem;'>Ensemble Learning คืออะไร?</b><br><br>
            Ensemble Learning คือการรวมโมเดลหลายตัวเข้าด้วยกัน เพื่อให้ได้ผลลัพธ์ที่ดีกว่าการใช้โมเดลเดี่ยว
            โดยอาศัยหลักการ <b>"ปัญญารวมหมู่" (Wisdom of Crowds)</b> ที่ว่าการตัดสินใจจากหลายแหล่งรวมกัน
            มักให้ผลที่แม่นยำและเสถียรกว่าการตัดสินใจจากแหล่งเดียว
        </div>
        """, unsafe_allow_html=True)

        models = [
            ("🌲 Random Forest", "Bagging (Bootstrap Aggregating)",
             "สร้าง Decision Tree หลายต้นจากข้อมูลที่สุ่มมา (Bootstrap) แล้วเฉลี่ยผล ลด Variance",
             "n_estimators=200, max_depth=10"),
            ("📈 Gradient Boosting", "Boosting",
             "สร้าง Tree ต้นใหม่เพื่อแก้ข้อผิดพลาดของ Tree ก่อนหน้า (Residual) เพิ่ม accuracy ทีละน้อย",
             "n_estimators=200, learning_rate=0.05, max_depth=5"),
            ("🌳 Extra Trees", "Extremely Randomized Trees",
             "คล้าย Random Forest แต่สุ่ม threshold ในการแบ่งโหนด ทำให้ลด Variance มากขึ้น เร็วกว่า",
             "n_estimators=200, max_depth=10"),
            ("📏 Ridge Regression", "Regularized Linear Model",
             "Linear Regression ที่มี L2 Regularization (penalty = α||w||²) ป้องกัน overfitting",
             "alpha=10.0"),
        ]

        for icon_name, method, theory, params in models:
            st.markdown(f"""
            <div class="info-box" style='margin:.6rem 0;'>
                <div style='display:flex; justify-content:space-between; align-items:center;'>
                    <b style='color:#e2e8f0; font-size:1rem;'>{icon_name}</b>
                    <span class="tag">{method}</span>
                </div>
                <div style='color:#94a3b8; font-size:.9rem; margin:.5rem 0;'>{theory}</div>
                <div style='color:#64748b; font-size:.8rem;'>⚙️ Parameters: <code style='color:#f59e0b;'>{params}</code></div>
            </div>
            """, unsafe_allow_html=True)

        st.markdown("""
        <div class="section-header"><h3 style='margin:0'>Stacking Ensemble</h3></div>
        <div class="info-box">
            <b style='color:#00d4aa;'>วิธีการทำงาน (2-Level Stacking):</b><br><br>
            <b>Level 0 (Base Models):</b> Random Forest + Gradient Boosting + Extra Trees + Ridge<br>
            → แต่ละโมเดลทำนายค่าออกมา (Out-of-Fold Predictions)<br><br>
            <b>Level 1 (Meta-Learner):</b> Linear Regression<br>
            → รับ predictions จาก Level 0 เป็น input แล้วเรียนรู้วิธีรวมผลที่ดีที่สุด<br><br>
            <b>ทำไม Stacking ดีกว่า Voting?</b><br>
            Stacking เรียนรู้ <i>น้ำหนักที่เหมาะสม</i> ให้แต่ละโมเดลแบบอัตโนมัติ
            ขณะที่ Voting ใช้น้ำหนักเท่ากันทุกโมเดล
        </div>
        """, unsafe_allow_html=True)

    # ── Tab 3: Process ────────────────────────────────────
    with tab3:
        st.markdown("<div class='section-header'><h3 style='margin:0'>ขั้นตอนการพัฒนาโมเดล</h3></div>", unsafe_allow_html=True)

        code_train = '''from sklearn.ensemble import (
    RandomForestRegressor, GradientBoostingRegressor,
    ExtraTreesRegressor, StackingRegressor
)
from sklearn.linear_model import Ridge, LinearRegression
from sklearn.model_selection import train_test_split, cross_val_score

# แบ่งข้อมูล 80:20
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42)

# กำหนด Base Models
base_models = [
    ('rf',    RandomForestRegressor(n_estimators=200, max_depth=10)),
    ('gb',    GradientBoostingRegressor(n_estimators=200, learning_rate=0.05)),
    ('et',    ExtraTreesRegressor(n_estimators=200, max_depth=10)),
    ('ridge', Ridge(alpha=10.0)),
]

# สร้าง Stacking Ensemble
stacking = StackingRegressor(
    estimators=base_models,
    final_estimator=LinearRegression(),
    cv=5  # 5-Fold Cross Validation
)

stacking.fit(X_train, y_train)

# ประเมิน
cv_scores = cross_val_score(stacking, X_scaled, y, cv=5, scoring='r2')
print(f"CV R² = {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")'''
        st.code(code_train, language='python')

        st.markdown("""
        <div class="section-header"><h3 style='margin:0'>การประเมินโมเดล (Evaluation Metrics)</h3></div>
        """, unsafe_allow_html=True)

        metrics = [
            ("R² (R-squared)", "วัดว่าโมเดลอธิบาย variance ของข้อมูลได้กี่ %", "R² = 1 − (SS_res / SS_tot)", "ยิ่งใกล้ 1 ยิ่งดี"),
            ("RMSE", "Root Mean Squared Error — ค่าเฉลี่ยของ error ยกกำลังสอง", "√(Σ(yᵢ − ŷᵢ)² / n)", "ยิ่งต่ำยิ่งดี"),
            ("MAE", "Mean Absolute Error — ค่าเฉลี่ยของ error สัมบูรณ์", "Σ|yᵢ − ŷᵢ| / n", "ยิ่งต่ำยิ่งดี"),
        ]
        for name, desc, formula, note in metrics:
            col_a, col_b = st.columns([2, 1])
            with col_a:
                st.markdown(f"""
                <div class="info-box">
                    <b style='color:#00d4aa;'>{name}</b><br>
                    <span style='color:#94a3b8; font-size:.9rem;'>{desc}</span><br>
                    <code style='color:#f59e0b; font-size:.85rem;'>{formula}</code>
                </div>
                """, unsafe_allow_html=True)
            with col_b:
                st.markdown(f"""
                <div class="metric-card" style='margin-top:.5rem;'>
                    <div class="label">เกณฑ์</div>
                    <div class="value" style='font-size:1rem; color:#3b82f6;'>{note}</div>
                </div>
                """, unsafe_allow_html=True)

    # ── Tab 4: Results ────────────────────────────────────
    with tab4:
        st.markdown("<div class='section-header'><h3 style='margin:0'>ผลลัพธ์การพัฒนาโมเดล</h3></div>", unsafe_allow_html=True)

        col_ds1, col_ds2 = st.columns(2)

        with col_ds1:
            st.markdown("**Dataset 1 — Loan Interest Rate**")
            df_r1 = pd.DataFrame({
                'โมเดล': ['Random Forest','Gradient Boosting','Extra Trees','Ridge','Stacking ⭐','Voting'],
                'R²':    [0.870, 0.885, 0.877, 0.907, 0.908, 0.896],
                'RMSE':  [0.870, 0.819, 0.848, 0.736, 0.733, 0.781],
                'MAE':   [0.645, 0.597, 0.634, 0.515, 0.516, 0.557],
            })
            st.dataframe(df_r1.style.highlight_max(subset=['R²'], color='#1a3a2a')
                                   .highlight_min(subset=['RMSE','MAE'], color='#1a3a2a'),
                         hide_index=True, use_container_width=True)
            st.markdown("""
            <div class="metric-card" style='margin-top:.5rem;'>
                <div class="label">CV R² (Stacking)</div>
                <div class="value">0.917 ± 0.014</div>
            </div>
            """, unsafe_allow_html=True)

        with col_ds2:
            st.markdown("**Dataset 2 — Company Profit**")
            df_r2 = pd.DataFrame({
                'โมเดล': ['Random Forest','Gradient Boosting','Extra Trees ⭐','Ridge','Stacking','Voting'],
                'R²':    [0.744, 0.705, 0.811, 0.714, 0.745, 0.770],
                'RMSE (M)': ['2.60','2.79','2.24','2.75','2.60','2.47'],
            })
            st.dataframe(df_r2.style.highlight_max(subset=['R²'], color='#1a3a2a'),
                         hide_index=True, use_container_width=True)
            st.markdown("""
            <div class="metric-card" style='margin-top:.5rem;'>
                <div class="label">CV R² (Stacking, log)</div>
                <div class="value">0.818 ± 0.050</div>
            </div>
            """, unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown("""
        <div class="info-box">
            <b style='color:#00d4aa;'>📚 แหล่งอ้างอิง</b><br><br>
            • Breiman, L. (2001). <i>Random Forests.</i> Machine Learning, 45(1), 5–32.<br>
            • Friedman, J. (2001). <i>Greedy function approximation: A gradient boosting machine.</i> Annals of Statistics.<br>
            • Geurts, P. et al. (2006). <i>Extremely randomized trees.</i> Machine Learning, 63(1), 3–42.<br>
            • Wolpert, D. (1992). <i>Stacked generalization.</i> Neural Networks, 5(2), 241–259.<br>
            • Scikit-learn Documentation: <a href='https://scikit-learn.org' style='color:#3b82f6;'>scikit-learn.org</a>
        </div>
        """, unsafe_allow_html=True)
