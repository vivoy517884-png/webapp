import streamlit as st
import numpy as np
import joblib
import os

BASE = os.path.dirname(os.path.dirname(__file__))

@st.cache_resource
def load_models():
    loan_model  = joblib.load(f"{BASE}/models/loan_stacking_model.pkl")
    loan_scaler = joblib.load(f"{BASE}/models/loan_scaler.pkl")
    comp_model  = joblib.load(f"{BASE}/models/company_stacking_model.pkl")
    comp_scaler = joblib.load(f"{BASE}/models/company_scaler.pkl")
    return loan_model, loan_scaler, comp_model, comp_scaler

def show():
    st.markdown("""
    <h1 style='font-family:"Space Mono",monospace;'>
        🔮 ML Ensemble — ทดสอบโมเดล
    </h1>
    <p style='color:#64748b;'>ป้อนข้อมูลแล้วกด Predict เพื่อดูผลทำนายจาก Stacking Ensemble</p>
    <hr style='border-color:#1e2d45;'>
    """, unsafe_allow_html=True)

    try:
        loan_model, loan_scaler, comp_model, comp_scaler = load_models()
    except Exception as e:
        st.error(f"ไม่สามารถโหลดโมเดลได้: {e}")
        return

    tab1, tab2 = st.tabs(["📋 Dataset 1: Loan Interest Rate", "📈 Dataset 2: Company Profit"])

    # ── Dataset 1 ─────────────────────────────────────────
    with tab1:
        st.markdown("""
        <div class="info-box">
            <b style='color:#00d4aa;'>📋 Loan Interest Rate Prediction</b><br>
            <span style='color:#94a3b8; font-size:.9rem;'>
            กรอกข้อมูลผู้กู้เพื่อทำนายอัตราดอกเบี้ยที่เหมาะสม (%) — ใช้ Stacking Ensemble (RF + GB + ET + Ridge)
            </span>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)

        col1, col2, col3 = st.columns(3)

        with col1:
            st.markdown("**👤 ข้อมูลส่วนตัว**")
            age = st.number_input("อายุ (ปี)", 18, 80, 35, key="ml_age")
            education = st.selectbox("ระดับการศึกษา",
                ["High School","Bachelor","Master","PhD","Vocational"], key="ml_edu")
            employment_years = st.slider("ประสบการณ์ทำงาน (ปี)", 0.0, 30.0, 5.0, 0.5, key="ml_emp")

        with col2:
            st.markdown("**💰 ข้อมูลการเงิน**")
            annual_income = st.number_input("รายได้ต่อปี (บาท)", 10000, 1000000, 50000, 1000, key="ml_inc")
            credit_score = st.slider("Credit Score", 300, 850, 650, key="ml_cs")
            num_existing_loans = st.number_input("จำนวนสินเชื่อที่มีอยู่", 0, 10, 1, key="ml_loans")
            debt_to_income = st.slider("Debt-to-Income Ratio", 0.0, 0.8, 0.2, 0.01, key="ml_dti")

        with col3:
            st.markdown("**🏦 ข้อมูลสินเชื่อ**")
            loan_amount = st.number_input("จำนวนเงินกู้ (บาท)", 10000, 600000, 150000, 5000, key="ml_la")
            loan_term = st.selectbox("ระยะเวลา (เดือน)", [12,24,36,48,60,84,120], index=2, key="ml_lt")
            loan_purpose = st.selectbox("วัตถุประสงค์",
                ["Home","Car","Business","Education","Personal"], key="ml_lp")
            collateral_value = st.number_input("มูลค่าหลักประกัน (บาท)", 0, 800000, 200000, 5000, key="ml_col")
            bank_rel_years = st.slider("ความสัมพันธ์กับธนาคาร (ปี)", 0.0, 20.0, 5.0, 0.5, key="ml_brk")

        st.markdown("<br>", unsafe_allow_html=True)
        col_btn = st.columns([1, 2, 1])
        with col_btn[1]:
            predict_btn = st.button("🔮 ทำนายอัตราดอกเบี้ย", use_container_width=True, key="ml_pred1")

        if predict_btn:
            edu_map = {"High School":0,"Bachelor":1,"Master":2,"PhD":3,"Vocational":4}
            pur_map = {"Business":0,"Car":1,"Education":2,"Home":3,"Personal":4}
            edu_enc = edu_map[education]
            pur_enc = pur_map[loan_purpose]
            loan_to_income = loan_amount / annual_income
            credit_util    = num_existing_loans * 1000 / credit_score

            features = np.array([[age, annual_income, loan_amount, loan_term,
                                   credit_score, num_existing_loans, employment_years,
                                   debt_to_income, collateral_value, bank_rel_years,
                                   edu_enc, pur_enc, loan_to_income, credit_util]])
            features_scaled = loan_scaler.transform(features)
            pred = loan_model.predict(features_scaled)[0]
            pred = np.clip(pred, 1.5, 20.0)

            # Risk level
            if pred < 6:
                level, level_color, advice = "ต่ำ (Low Risk)", "#00d4aa", "ลูกค้าความเสี่ยงต่ำ เครดิตดี สมควรได้รับดอกเบี้ยพิเศษ"
            elif pred < 10:
                level, level_color, advice = "ปานกลาง (Medium Risk)", "#f59e0b", "ลูกค้าความเสี่ยงปานกลาง อัตราดอกเบี้ยมาตรฐาน"
            else:
                level, level_color, advice = "สูง (High Risk)", "#ef4444", "ลูกค้าความเสี่ยงสูง ควรพิจารณาหลักประกันเพิ่มเติม"

            st.markdown(f"""
            <div class="result-box" style='margin-top:1.5rem;'>
                <div style='color:#94a3b8; font-size:.9rem; margin-bottom:.5rem;'>
                    ผลทำนายจาก Stacking Ensemble (RF + GB + ET + Ridge)
                </div>
                <div class="result-value">{pred:.2f}%</div>
                <div style='font-size:1rem; margin-top:.5rem;'>อัตราดอกเบี้ยต่อปี</div>
                <div style='margin-top:1rem; padding:.6rem 1.2rem;
                            background:rgba(0,0,0,.3); border-radius:8px;
                            display:inline-block;'>
                    <span style='color:{level_color}; font-weight:600;'>ระดับความเสี่ยง: {level}</span>
                </div>
                <div style='color:#94a3b8; font-size:.85rem; margin-top:.8rem;'>{advice}</div>
            </div>
            """, unsafe_allow_html=True)

    # ── Dataset 2 ─────────────────────────────────────────
    with tab2:
        st.markdown("""
        <div class="info-box">
            <b style='color:#00d4aa;'>📈 Company Profit Prediction</b><br>
            <span style='color:#94a3b8; font-size:.9rem;'>
            กรอกข้อมูลบริษัทเพื่อทำนายกำไรสุทธิ — ใช้ Stacking Ensemble
            </span>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)

        col1, col2, col3 = st.columns(3)

        with col1:
            st.markdown("**🏢 ข้อมูลบริษัท**")
            industry = st.selectbox("อุตสาหกรรม",
                ["Technology","Finance","Healthcare","Retail","Manufacturing","Energy"], key="ml_ind")
            company_age = st.number_input("อายุบริษัท (ปี)", 1, 100, 10, key="ml_cage")
            num_emp = st.number_input("จำนวนพนักงาน", 1, 100000, 500, 10, key="ml_emp2")

        with col2:
            st.markdown("**💵 ข้อมูลการเงิน**")
            revenue = st.number_input("รายได้ต่อปี (M บาท)", 1.0, 100000.0, 500.0, 10.0, key="ml_rev") * 1e6
            op_cost = st.number_input("ค่าใช้จ่ายดำเนินงาน (M บาท)", 1.0, 100000.0, 350.0, 10.0, key="ml_opc") * 1e6
            rd_spend = st.number_input("ค่าใช้จ่าย R&D (M บาท)", 0.0, 10000.0, 50.0, 1.0, key="ml_rd") * 1e6
            mkt_spend = st.number_input("ค่าการตลาด (M บาท)", 0.0, 10000.0, 30.0, 1.0, key="ml_mkt") * 1e6

        with col3:
            st.markdown("**📊 ตัวชี้วัด**")
            debt_ratio = st.slider("Debt Ratio", 0.0, 1.0, 0.3, 0.01, key="ml_dr2")
            current_ratio = st.slider("Current Ratio", 0.5, 5.0, 2.0, 0.1, key="ml_cr")
            asset_turnover = st.slider("Asset Turnover", 0.1, 4.0, 1.5, 0.1, key="ml_at")
            market_share = st.slider("Market Share", 0.001, 0.5, 0.05, 0.001, key="ml_ms")
            gdp_growth = st.slider("GDP Growth Rate (%)", -3.0, 8.0, 2.5, 0.1, key="ml_gdp")
            inflation = st.slider("Inflation Rate (%)", 0.5, 10.0, 3.0, 0.1, key="ml_inf")
            stock_idx = st.number_input("Stock Market Index", 1000.0, 10000.0, 4500.0, 100.0, key="ml_si")

        st.markdown("<br>", unsafe_allow_html=True)
        col_btn2 = st.columns([1, 2, 1])
        with col_btn2[1]:
            predict_btn2 = st.button("🔮 ทำนายกำไรสุทธิ", use_container_width=True, key="ml_pred2")

        if predict_btn2:
            ind_map = {"Energy":0,"Finance":1,"Healthcare":2,"Manufacturing":3,"Retail":4,"Technology":5}
            ind_enc = ind_map[industry]
            profit_margin = (revenue - op_cost) / revenue if revenue > 0 else 0
            rd_intensity  = rd_spend / revenue if revenue > 0 else 0
            mkt_intensity = mkt_spend / revenue if revenue > 0 else 0

            features2 = np.array([[company_age, num_emp, revenue, op_cost,
                                    rd_spend, mkt_spend, debt_ratio, current_ratio,
                                    asset_turnover, market_share, gdp_growth, inflation,
                                    stock_idx, ind_enc,
                                    profit_margin, rd_intensity, mkt_intensity]])
            features2_scaled = comp_scaler.transform(features2)
            pred2 = comp_model.predict(features2_scaled)[0]

            pred2_m = pred2 / 1e6
            color = "#00d4aa" if pred2 > 0 else "#ef4444"

            st.markdown(f"""
            <div class="result-box" style='margin-top:1.5rem;'>
                <div style='color:#94a3b8; font-size:.9rem; margin-bottom:.5rem;'>
                    ผลทำนายจาก Stacking Ensemble
                </div>
                <div class="result-value" style='color:{color};'>
                    {pred2_m:+,.2f} M
                </div>
                <div style='font-size:1rem; margin-top:.5rem;'>กำไรสุทธิ (ล้านบาท)</div>
                <div style='color:#94a3b8; font-size:.85rem; margin-top:.8rem;'>
                    Profit Margin ≈ {(pred2/revenue*100):.1f}%
                </div>
            </div>
            """, unsafe_allow_html=True)
