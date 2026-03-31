import streamlit as st
import pandas as pd

def show():
    st.markdown("""
    <h1 style='font-family:"Space Mono",monospace;'>
        🧠 Neural Network — MLP Model
    </h1>
    <p style='color:#64748b;'>
        อธิบายทฤษฎี Multi-Layer Perceptron โครงสร้างโมเดล และผลการพัฒนา
    </p>
    <hr style='border-color:#1e2d45;'>
    """, unsafe_allow_html=True)

    tab1, tab2, tab3, tab4 = st.tabs([
        "📦 เตรียมข้อมูล",
        "📐 ทฤษฎี MLP",
        "🏗️ โครงสร้างโมเดล",
        "📊 ผลลัพธ์",
    ])

    # ── Tab 1 ─────────────────────────────────────────────
    with tab1:
        st.markdown("<div class='section-header'><h3 style='margin:0'>การเตรียมข้อมูลสำหรับ Neural Network</h3></div>", unsafe_allow_html=True)

        st.markdown("""
        <div class="info-box">
            <b style='color:#00d4aa;'>ทำไม Neural Network ต้องการการ preprocessing ที่แตกต่าง?</b><br><br>
            Neural Network มีความไวต่อ scale ของข้อมูลมากกว่า tree-based models เพราะ
            gradient descent ที่ใช้ใน backpropagation จะ converge ช้าหรือ diverge
            ถ้า features มี scale ต่างกันมาก
        </div>
        """, unsafe_allow_html=True)

        col_a, col_b = st.columns(2)
        with col_a:
            st.markdown("""
            **Dataset 1 — Loan Interest Rate**
            """)
            st.markdown("""
            <div class="info-box">
                <b style='color:#3b82f6;'>Scaler: RobustScaler</b><br>
                <div style='color:#94a3b8; font-size:.9rem; margin-top:.5rem;'>
                    เหมาะกับข้อมูลที่ยังมี outlier บ้าง<br>
                    <code>X' = (X - Q2) / (Q3 - Q1)</code><br><br>
                    Target (interest_rate): ไม่ต้อง transform เพราะอยู่ใน range 1.5–20% แล้ว
                </div>
            </div>
            """, unsafe_allow_html=True)

        with col_b:
            st.markdown("""
            **Dataset 2 — Company Profit**
            """)
            st.markdown("""
            <div class="info-box">
                <b style='color:#3b82f6;'>Scaler: StandardScaler (X และ y)</b><br>
                <div style='color:#94a3b8; font-size:.9rem; margin-top:.5rem;'>
                    Target (net_profit) มีค่าสูงมาก (ล้าน–พันล้าน)<br>
                    ต้อง normalize y ด้วย StandardScaler<br>
                    <code>y' = (y - μ) / σ</code><br>
                    แล้ว inverse transform ตอน predict กลับ
                </div>
            </div>
            """, unsafe_allow_html=True)

        st.markdown("<div class='section-header'><h3 style='margin:0'>ขั้นตอน Preprocessing เพิ่มเติม</h3></div>", unsafe_allow_html=True)
        for step in [
            ("Early Stopping", "แบ่งข้อมูล train ออก 10% เป็น validation set เพื่อหยุด train เมื่อ validation loss ไม่ดีขึ้นใน 20-30 รอบ ป้องกัน overfitting"),
            ("Train/Test Split", "แบ่ง 80% train, 20% test ด้วย random_state=42 เพื่อ reproducibility"),
            ("Feature Engineering", "ใช้ features เดิมจาก preprocessing ขั้นตอนที่ 1 เหมือนกัน"),
        ]:
            st.markdown(f"""
            <div class="info-box">
                <b style='color:#f59e0b;'>⚡ {step[0]}</b><br>
                <span style='color:#94a3b8; font-size:.9rem;'>{step[1]}</span>
            </div>
            """, unsafe_allow_html=True)

    # ── Tab 2: Theory ─────────────────────────────────────
    with tab2:
        st.markdown("<div class='section-header'><h3 style='margin:0'>ทฤษฎี Multi-Layer Perceptron (MLP)</h3></div>", unsafe_allow_html=True)

        st.markdown("""
        <div class="info-box">
            <b style='color:#00d4aa; font-size:1.05rem;'>MLP คืออะไร?</b><br><br>
            Multi-Layer Perceptron (MLP) คือ Neural Network แบบ Feedforward ที่ประกอบด้วย
            <b>Input Layer → Hidden Layers → Output Layer</b><br><br>
            แต่ละ neuron รับ input, คูณด้วย weight, บวก bias, แล้วส่งผ่าน activation function:
            <br><br>
            <code style='color:#f59e0b;'>z = W·x + b</code><br>
            <code style='color:#f59e0b;'>a = f(z)  ← activation function</code>
        </div>
        """, unsafe_allow_html=True)

        components = [
            ("Activation Function: ReLU",
             "ReLU (Rectified Linear Unit): <code>f(x) = max(0, x)</code><br>"
             "• ลด Vanishing Gradient ได้ดี<br>"
             "• คำนวณเร็ว<br>"
             "• เหมาะกับ regression task"),
            ("Optimizer: Adam",
             "Adaptive Moment Estimation: รวม Momentum + RMSProp<br>"
             "<code>m_t = β₁m_{t-1} + (1-β₁)g_t</code>  (1st moment)<br>"
             "<code>v_t = β₂v_{t-1} + (1-β₂)g_t²</code>  (2nd moment)<br>"
             "• ปรับ learning rate อัตโนมัติตาม gradient ที่ผ่านมา"),
            ("L2 Regularization (alpha=0.001)",
             "เพิ่ม penalty term เข้า loss function:<br>"
             "<code>Loss = MSE + α·Σ||w||²</code><br>"
             "• ป้องกัน weights มีค่าสูงเกินไป<br>"
             "• ช่วยลด overfitting"),
            ("Backpropagation",
             "คำนวณ gradient ของ loss function ย้อนกลับจาก output → input<br>"
             "ใช้ Chain Rule: <code>∂L/∂w = (∂L/∂a)(∂a/∂z)(∂z/∂w)</code><br>"
             "อัปเดต weights: <code>w ← w - lr × ∂L/∂w</code>"),
        ]

        for title, content in components:
            st.markdown(f"""
            <div class="info-box">
                <b style='color:#00d4aa;'>🔹 {title}</b><br>
                <div style='color:#94a3b8; font-size:.9rem; margin-top:.4rem; line-height:1.7;'>{content}</div>
            </div>
            """, unsafe_allow_html=True)

    # ── Tab 3: Architecture ───────────────────────────────
    with tab3:
        st.markdown("<div class='section-header'><h3 style='margin:0'>โครงสร้างโมเดลที่ออกแบบ</h3></div>", unsafe_allow_html=True)

        st.markdown("""
        <div class="info-box">
            ทำการทดสอบ <b>4 architectures</b> เพื่อหาโครงสร้างที่เหมาะสมที่สุดกับแต่ละ dataset
            โดยใช้ R² เป็นเกณฑ์การเลือก
        </div>
        """, unsafe_allow_html=True)

        archs = [
            ("Shallow", "(64 → 32)", "2 layers", "เรียนรู้ pattern พื้นฐาน"),
            ("Medium",  "(128 → 64 → 32)", "3 layers", "สมดุลระหว่าง complexity และ accuracy"),
            ("Deep",    "(256 → 128 → 64 → 32)", "4 layers", "เรียนรู้ pattern ซับซ้อน"),
            ("Wide-Deep","(512 → 256 → 128 → 64)", "4 layers (กว้าง)", "จับ feature interactions ได้มาก"),
        ]

        for name, layers, depth, desc in archs:
            st.markdown(f"""
            <div class="info-box" style='display:flex; gap:1rem; align-items:center;'>
                <div style='min-width:90px; text-align:center;'>
                    <div style='font-family:"Space Mono",monospace; color:#00d4aa; font-weight:700;'>{name}</div>
                    <div style='color:#64748b; font-size:.75rem;'>{depth}</div>
                </div>
                <div>
                    <code style='color:#f59e0b; font-size:.95rem;'>Input → {layers} → Output(1)</code><br>
                    <span style='color:#94a3b8; font-size:.85rem;'>{desc}</span>
                </div>
            </div>
            """, unsafe_allow_html=True)

        st.markdown("<div class='section-header'><h3 style='margin:0'>Best Architecture ที่เลือก</h3></div>", unsafe_allow_html=True)

        col1, col2 = st.columns(2)
        with col1:
            st.markdown("""
            <div class="result-box">
                <div style='color:#94a3b8; font-size:.8rem; margin-bottom:.5rem;'>Dataset 1 — Loan</div>
                <div style='font-family:"Space Mono",monospace; color:#00d4aa; font-size:1rem;'>
                    Input(14) → 256 → 128 → 64 → 32 → Output(1)
                </div>
                <div style='color:#64748b; font-size:.85rem; margin-top:.5rem;'>
                    Deep Architecture · ReLU · Adam · L2 α=0.001
                </div>
                <div class="result-value" style='font-size:1.5rem; margin-top:.5rem;'>R² = 0.894</div>
            </div>
            """, unsafe_allow_html=True)

        with col2:
            st.markdown("""
            <div class="result-box">
                <div style='color:#94a3b8; font-size:.8rem; margin-bottom:.5rem;'>Dataset 2 — Company</div>
                <div style='font-family:"Space Mono",monospace; color:#00d4aa; font-size:1rem;'>
                    Input(17) → 64 → 32 → Output(1)
                </div>
                <div style='color:#64748b; font-size:.85rem; margin-top:.5rem;'>
                    Shallow Architecture · ReLU · Adam · StandardScaler(y)
                </div>
                <div class="result-value" style='font-size:1.5rem; margin-top:.5rem;'>R² = 0.764</div>
            </div>
            """, unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)
        st.code("""MLPRegressor(
    hidden_layer_sizes = (256, 128, 64, 32),  # Deep architecture
    activation         = 'relu',
    solver             = 'adam',
    alpha              = 0.001,               # L2 regularization
    learning_rate      = 'adaptive',          # ลด lr เมื่อ loss ไม่ดีขึ้น
    learning_rate_init = 0.001,
    max_iter           = 500,
    early_stopping     = True,
    validation_fraction= 0.1,
    n_iter_no_change   = 20,                  # patience
    random_state       = 42
)""", language='python')

    # ── Tab 4: Results ────────────────────────────────────
    with tab4:
        st.markdown("<div class='section-header'><h3 style='margin:0'>ผลลัพธ์การพัฒนา Neural Network</h3></div>", unsafe_allow_html=True)

        col1, col2 = st.columns(2)
        with col1:
            st.markdown("**Dataset 1 — Loan Interest Rate**")
            df1 = pd.DataFrame({
                'Architecture': ['Shallow (64-32)','Medium (128-64-32)','Deep (256-128-64-32) ⭐','Wide-Deep (512-256-128-64)'],
                'R²':   [0.876, 0.885, 0.894, 0.894],
                'RMSE': [0.850, 0.818, 0.786, 0.786],
                'MAE':  [0.623, 0.607, 0.570, 0.589],
            })
            st.dataframe(df1.style.highlight_max(subset=['R²'], color='#1a3a2a'), hide_index=True, use_container_width=True)
            st.markdown("""
            <div class="metric-card" style='margin-top:.5rem;'>
                <div class="label">CV R² (Best MLP)</div>
                <div class="value">0.892 ± 0.008</div>
            </div>
            """, unsafe_allow_html=True)

        with col2:
            st.markdown("**Dataset 2 — Company Profit**")
            df2 = pd.DataFrame({
                'Architecture': ['Shallow (64-32) ⭐','Medium (128-64-32)','Deep (256-128-64-32)','Wide-Deep (512-256-128-64)'],
                'R²':   [0.764, 0.545, 0.750, 0.399],
                'RMSE (M)': ['2.50','3.47','2.57','3.99'],
            })
            st.dataframe(df2.style.highlight_max(subset=['R²'], color='#1a3a2a'), hide_index=True, use_container_width=True)
            st.markdown("""
            <div class="metric-card" style='margin-top:.5rem;'>
                <div class="label">CV R² (Best MLP)</div>
                <div class="value">0.450 ± 0.517</div>
            </div>
            """, unsafe_allow_html=True)

        st.markdown("""
        <div class="info-box" style='margin-top:1rem;'>
            <b style='color:#f59e0b;'>⚠️ หมายเหตุ Dataset 2</b><br>
            <span style='color:#94a3b8; font-size:.9rem;'>
            net_profit มี variance สูงมาก (กำไรบริษัทต่างขนาดกันมาก) ทำให้ MLP เรียนรู้ได้ยาก
            CV score จึงไม่เสถียร แต่ test R² = 0.764 ยังถือว่าดีสำหรับ regression บน synthetic data
            </span>
        </div>
        <div class="info-box" style='margin-top:.8rem;'>
            <b style='color:#00d4aa;'>📚 แหล่งอ้างอิง</b><br><br>
            • Rumelhart, D. et al. (1986). <i>Learning representations by back-propagating errors.</i> Nature, 323, 533–536.<br>
            • Kingma, D. & Ba, J. (2015). <i>Adam: A Method for Stochastic Optimization.</i> ICLR 2015.<br>
            • Nair, V. & Hinton, G. (2010). <i>Rectified Linear Units Improve RBMs.</i> ICML 2010.<br>
            • Scikit-learn MLPRegressor: <a href='https://scikit-learn.org/stable/modules/generated/sklearn.neural_network.MLPRegressor.html' style='color:#3b82f6;'>scikit-learn.org</a>
        </div>
        """, unsafe_allow_html=True)
