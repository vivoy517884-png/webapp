import streamlit as st

st.set_page_config(
    page_title="FinanceAI — IS Project 2568",
    page_icon="💹",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Global CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Mono:wght@400;700&family=DM+Sans:wght@300;400;500;600&display=swap');

:root {
    --bg:        #0a0e17;
    --surface:   #111827;
    --surface2:  #1a2235;
    --border:    #1e2d45;
    --accent:    #00d4aa;
    --accent2:   #3b82f6;
    --accent3:   #f59e0b;
    --text:      #e2e8f0;
    --muted:     #64748b;
    --danger:    #ef4444;
}

html, body, [data-testid="stAppViewContainer"] {
    background: var(--bg) !important;
    color: var(--text) !important;
    font-family: 'DM Sans', sans-serif !important;
}

[data-testid="stSidebar"] {
    background: var(--surface) !important;
    border-right: 1px solid var(--border) !important;
}

[data-testid="stSidebar"] * { color: var(--text) !important; }

h1, h2, h3 { font-family: 'Space Mono', monospace !important; }

.stButton > button {
    background: linear-gradient(135deg, var(--accent), var(--accent2)) !important;
    color: #000 !important;
    font-family: 'Space Mono', monospace !important;
    font-weight: 700 !important;
    border: none !important;
    border-radius: 8px !important;
    padding: 0.6rem 1.8rem !important;
    transition: all .25s ease !important;
    letter-spacing: .05em !important;
}
.stButton > button:hover {
    transform: translateY(-2px) !important;
    box-shadow: 0 8px 25px rgba(0,212,170,.35) !important;
}

.metric-card {
    background: var(--surface2);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 1.2rem 1.5rem;
    text-align: center;
    transition: transform .2s;
}
.metric-card:hover { transform: translateY(-3px); }
.metric-card .label { color: var(--muted); font-size: .8rem; letter-spacing:.1em; text-transform:uppercase; }
.metric-card .value { color: var(--accent); font-family: 'Space Mono', monospace; font-size: 1.8rem; font-weight:700; margin-top:.3rem; }

.section-header {
    border-left: 4px solid var(--accent);
    padding-left: 1rem;
    margin: 2rem 0 1rem;
}

.info-box {
    background: var(--surface2);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 1.2rem 1.5rem;
    margin: .8rem 0;
}

.tag {
    display: inline-block;
    background: rgba(0,212,170,.15);
    border: 1px solid rgba(0,212,170,.4);
    color: var(--accent);
    border-radius: 20px;
    padding: .2rem .8rem;
    font-size: .8rem;
    font-family: 'Space Mono', monospace;
    margin: .2rem;
}

.result-box {
    background: linear-gradient(135deg, rgba(0,212,170,.1), rgba(59,130,246,.1));
    border: 1px solid var(--accent);
    border-radius: 12px;
    padding: 1.5rem;
    text-align: center;
}
.result-value {
    font-family: 'Space Mono', monospace;
    font-size: 2.5rem;
    font-weight: 700;
    color: var(--accent);
}

/* inputs */
[data-testid="stNumberInput"] input,
[data-testid="stTextInput"] input,
[data-testid="stSelectbox"] select,
div[data-baseweb="select"] {
    background: var(--surface2) !important;
    border-color: var(--border) !important;
    color: var(--text) !important;
    border-radius: 8px !important;
}

/* slider */
[data-testid="stSlider"] .st-emotion-cache-1dp5vir { background: var(--accent) !important; }

/* tabs */
[data-testid="stTabs"] button {
    color: var(--muted) !important;
    font-family: 'Space Mono', monospace !important;
}
[data-testid="stTabs"] button[aria-selected="true"] {
    color: var(--accent) !important;
    border-bottom-color: var(--accent) !important;
}

/* hide streamlit brand */
#MainMenu, footer, header { visibility: hidden; }
</style>
""", unsafe_allow_html=True)

# ── Sidebar Navigation ────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div style='text-align:center; padding:1.5rem 0 1rem;'>
        <div style='font-family:"Space Mono",monospace; font-size:1.4rem; color:#00d4aa; font-weight:700;'>
            💹 FinanceAI
        </div>
        <div style='color:#64748b; font-size:.8rem; margin-top:.3rem;'>IS Project 2568</div>
    </div>
    <hr style='border-color:#1e2d45; margin:.5rem 0 1.2rem;'>
    """, unsafe_allow_html=True)

    page = st.radio(
        "เลือกหน้า",
        [
            "🏠  หน้าหลัก",
            "🤖  ML — อธิบายโมเดล",
            "🧠  NN — อธิบายโมเดล",
            "🔮  ML — ทดสอบโมเดล",
            "⚡  NN — ทดสอบโมเดล",
        ],
        label_visibility="collapsed"
    )

    st.markdown("""
    <hr style='border-color:#1e2d45; margin:1.2rem 0 .8rem;'>
    <div style='color:#64748b; font-size:.75rem; line-height:1.6; padding:0 .5rem;'>
        <b style='color:#94a3b8;'>Dataset ที่ใช้</b><br>
        📋 Loan Interest Rate<br>
        📈 Company Profit<br><br>
        <b style='color:#94a3b8;'>เทคโนโลยี</b><br>
        Python · Scikit-learn<br>
        Streamlit · Pandas
    </div>
    """, unsafe_allow_html=True)

# ── Route ─────────────────────────────────────────────────────────────────────
if page == "🏠  หน้าหลัก":
    from pages import home
    home.show()
elif page == "🤖  ML — อธิบายโมเดล":
    from pages import ml_explain
    ml_explain.show()
elif page == "🧠  NN — อธิบายโมเดล":
    from pages import nn_explain
    nn_explain.show()
elif page == "🔮  ML — ทดสอบโมเดล":
    from pages import ml_predict
    ml_predict.show()
elif page == "⚡  NN — ทดสอบโมเดล":
    from pages import nn_predict
    nn_predict.show()
