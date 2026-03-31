import streamlit as st

def show():
    st.markdown("""
    <div style='text-align:center; padding:3rem 0 2rem;'>
        <div style='font-size:4rem; margin-bottom:1rem;'>💹</div>
        <h1 style='font-family:"Space Mono",monospace; font-size:2.8rem;
                   background:linear-gradient(135deg,#00d4aa,#3b82f6);
                   -webkit-background-clip:text; -webkit-text-fill-color:transparent;
                   margin:0;'>FinanceAI Platform</h1>
        <p style='color:#64748b; font-size:1.1rem; margin-top:.8rem;'>
            ระบบทำนายทางการเงินด้วย Machine Learning & Neural Network
        </p>
    </div>
    """, unsafe_allow_html=True)

    # Stats row
    c1, c2, c3, c4 = st.columns(4)
    stats = [
        ("Dataset", "2 ชุด", "💾"),
        ("โมเดล ML", "Ensemble (4+1)", "🤖"),
        ("โมเดล NN", "MLP 4 architectures", "🧠"),
        ("R² สูงสุด", "0.917", "🎯"),
    ]
    for col, (label, val, icon) in zip([c1,c2,c3,c4], stats):
        col.markdown(f"""
        <div class="metric-card">
            <div style='font-size:1.8rem'>{icon}</div>
            <div class="label">{label}</div>
            <div class="value" style='font-size:1.3rem'>{val}</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    col_l, col_r = st.columns(2)

    with col_l:
        st.markdown("""
        <div class="section-header"><h3 style='margin:0'>📋 Dataset 1: Loan Interest Rate</h3></div>
        <div class="info-box">
            <b>เป้าหมาย:</b> ทำนายอัตราดอกเบี้ยเงินกู้ที่เหมาะสม (%)<br><br>
            <b>Features หลัก:</b><br>
            <span class="tag">credit_score</span>
            <span class="tag">annual_income</span>
            <span class="tag">loan_amount</span>
            <span class="tag">debt_to_income_ratio</span>
            <span class="tag">employment_years</span>
            <span class="tag">collateral_value</span>
            <br><br>
            <b>ขนาดข้อมูล:</b> 980 rows · 14 features<br>
            <b>Task:</b> Regression
        </div>
        """, unsafe_allow_html=True)

    with col_r:
        st.markdown("""
        <div class="section-header"><h3 style='margin:0'>📈 Dataset 2: Company Profit</h3></div>
        <div class="info-box">
            <b>เป้าหมาย:</b> ทำนายกำไรสุทธิของบริษัท (Net Profit)<br><br>
            <b>Features หลัก:</b><br>
            <span class="tag">annual_revenue</span>
            <span class="tag">operating_cost</span>
            <span class="tag">market_share</span>
            <span class="tag">rd_spending</span>
            <span class="tag">gdp_growth_rate</span>
            <span class="tag">industry</span>
            <br><br>
            <b>ขนาดข้อมูล:</b> 787 rows · 17 features<br>
            <b>Task:</b> Regression
        </div>
        """, unsafe_allow_html=True)

    st.markdown("""
    <div class="section-header"><h3 style='margin:0'>🗺️ ขั้นตอนการพัฒนา</h3></div>
    """, unsafe_allow_html=True)

    steps = [
        ("01", "เตรียมข้อมูล (Preprocessing)", "ลบ duplicates, จัดการ missing values ด้วย median imputation, แก้ outliers, encode categorical features, feature engineering, scaling ด้วย RobustScaler"),
        ("02", "Ensemble ML Model", "ฝึก Random Forest, Gradient Boosting, Extra Trees, Ridge แล้วรวมด้วย Stacking (meta-learner = Linear Regression) และ Voting Regressor"),
        ("03", "Neural Network (MLP)", "ออกแบบ 4 architecture ตั้งแต่ Shallow ถึง Wide-Deep เลือก best จาก R² พร้อม early stopping และ L2 regularization"),
        ("04", "Web Application", "พัฒนาด้วย Streamlit มี 4 หน้า: อธิบายโมเดล 2 หน้า + ทดสอบโมเดล 2 หน้า"),
    ]

    for num, title, desc in steps:
        st.markdown(f"""
        <div class="info-box" style='display:flex; gap:1.2rem; align-items:flex-start;'>
            <div style='font-family:"Space Mono",monospace; font-size:2rem; color:#00d4aa;
                        font-weight:700; min-width:3rem;'>{num}</div>
            <div>
                <div style='font-weight:600; color:#e2e8f0; margin-bottom:.3rem;'>{title}</div>
                <div style='color:#94a3b8; font-size:.9rem;'>{desc}</div>
            </div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("""
    <br>
    <div style='text-align:center; color:#475569; font-size:.85rem;'>
        Dataset สร้างโดย Claude AI · โมเดลพัฒนาด้วย Scikit-learn · IS Project 2568
    </div>
    """, unsafe_allow_html=True)
