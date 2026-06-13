import sys
import os
import time
import pandas as pd
import numpy as np
import joblib
import nltk
import streamlit as st

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

nltk.download('stopwords', quiet=True)
nltk.download('wordnet', quiet=True)
nltk.download('omw-1.4', quiet=True)

st.set_page_config(
    page_title="Fraud Detector",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
/* ── Global resets ── */
html, body, [data-testid="stAppViewContainer"] {
    background-color: #F7F6F2;
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
}

/* ── Hide default Streamlit chrome ── */
#MainMenu, footer, header { visibility: hidden; }
[data-testid="stDeployButton"] { display: none; }
.block-container { padding: 0 !important; max-width: 100% !important; }

/* ── Sidebar ── */
[data-testid="stSidebar"] {
    background-color: #EFEDE6 !important;
    border-right: 1px solid #E0DDD6;
    padding: 0;
}
[data-testid="stSidebar"] > div:first-child {
    padding: 1.5rem 1.25rem;
}
[data-testid="stSidebar"] .stMarkdown p {
    font-size: 13px;
    color: #6B6860;
    margin: 0;
}

/* ── Sidebar section labels ── */
.sidebar-section-label {
    font-size: 10px;
    font-weight: 600;
    letter-spacing: 0.08em;
    color: #9C9A94;
    text-transform: uppercase;
    margin: 1.25rem 0 0.5rem 0;
}

/* ── Sidebar nav buttons ── */
[data-testid="stSidebar"] .stButton > button {
    width: 100%;
    text-align: left;
    background: transparent;
    border: none;
    border-radius: 8px;
    padding: 8px 12px;
    font-size: 14px;
    color: #3D3C38;
    cursor: pointer;
    display: flex;
    align-items: center;
    gap: 8px;
    margin-bottom: 2px;
    font-weight: 400;
}
[data-testid="stSidebar"] .stButton > button:hover {
    background: #E5E2D9;
}

/* Active nav button */
.nav-active > div > button {
    background: #FFFFFF !important;
    font-weight: 500 !important;
    box-shadow: 0 1px 3px rgba(0,0,0,0.08);
}

/* ── Sidebar stat rows ── */
.stat-row {
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding: 4px 0;
    font-size: 13px;
    color: #5C5B57;
}
.stat-val {
    font-weight: 600;
    color: #2C2C2A;
}
.stat-badge {
    background: #D4EDDA;
    color: #1A6630;
    font-size: 11px;
    font-weight: 600;
    padding: 2px 8px;
    border-radius: 20px;
}

/* ── Main content area ── */
.main-wrapper {
    background: #F7F6F2;
    min-height: 100vh;
    padding: 0;
}

/* ── Top bar ── */
.topbar {
    background: #F7F6F2;
    padding: 1.25rem 1.75rem 1rem;
    border-bottom: 1px solid #E0DDD6;
    display: flex;
    align-items: flex-start;
    justify-content: space-between;
}
.topbar-title {
    font-size: 18px;
    font-weight: 600;
    color: #1C1C1A;
    margin: 0;
}
.topbar-sub {
    font-size: 13px;
    color: #9C9A94;
    margin: 2px 0 0;
}

/* ── Content padding ── */
.content-area {
    padding: 1.25rem 1.75rem;
}

/* ── Input card ── */
.input-card {
    background: #FFFFFF;
    border: 1px solid #E0DDD6;
    border-radius: 12px;
    padding: 1.25rem;
    margin-bottom: 1rem;
}
.input-card-label {
    font-size: 13px;
    font-weight: 500;
    color: #5C5B57;
    margin-bottom: 8px;
}

/* ── Textarea ── */
[data-testid="stTextArea"] textarea {
    background: #FAFAF8 !important;
    border: 1px solid #E0DDD6 !important;
    border-radius: 8px !important;
    font-size: 14px !important;
    color: #2C2C2A !important;
    resize: none !important;
}
[data-testid="stTextArea"] textarea:focus {
    border-color: #B8B5AD !important;
    box-shadow: none !important;
}
[data-testid="stTextArea"] textarea::placeholder {
    color: #B8B5AD !important;
}

/* ── Selectboxes ── */
[data-testid="stSelectbox"] > div > div {
    background: #FAFAF8 !important;
    border: 1px solid #E0DDD6 !important;
    border-radius: 8px !important;
    font-size: 13px !important;
    color: #2C2C2A !important;
}

/* ── Metric widget ── */
[data-testid="stMetric"] {
    background: #FAFAF8;
    border: 1px solid #E0DDD6;
    border-radius: 8px;
    padding: 8px 12px;
}
[data-testid="stMetricLabel"] p {
    font-size: 11px !important;
    color: #9C9A94 !important;
}
[data-testid="stMetricValue"] {
    font-size: 15px !important;
    color: #2C2C2A !important;
}

/* ── Analyse button ── */
.main-area .stButton > button,
[data-testid="stMainBlockContainer"] .stButton > button {
    width: 100%;
    background: #FFFFFF;
    border: 1px solid #D4D2CC;
    border-radius: 8px;
    padding: 10px 20px;
    font-size: 14px;
    font-weight: 500;
    color: #2C2C2A;
    cursor: pointer;
    transition: background 0.15s;
}
[data-testid="stMainBlockContainer"] .stButton > button:hover {
    background: #F0EDE6;
}

/* ── Result cards ── */
.result-fraud {
    background: #FFF5F5;
    border: 1px solid #FCA5A5;
    border-radius: 12px;
    padding: 1.25rem;
    margin-top: 0.75rem;
}
.result-genuine {
    background: #F0FDF4;
    border: 1px solid #86EFAC;
    border-radius: 12px;
    padding: 1.25rem;
    margin-top: 0.75rem;
}

/* ── Progress bar ── */
[data-testid="stProgress"] > div > div {
    border-radius: 4px;
}

/* ── Expander ── */
[data-testid="stExpander"] {
    background: #FAFAF8;
    border: 1px solid #E0DDD6 !important;
    border-radius: 8px !important;
}

/* ── Dataframe ── */
[data-testid="stDataFrame"] {
    border: 1px solid #E0DDD6;
    border-radius: 8px;
    overflow: hidden;
}

/* ── File uploader ── */
[data-testid="stFileUploader"] {
    background: #FAFAF8;
    border: 1.5px dashed #D4D2CC;
    border-radius: 12px;
    padding: 1rem;
}

/* ── Column meta labels ── */
.meta-label {
    font-size: 11px;
    color: #9C9A94;
    margin-bottom: 4px;
    font-weight: 500;
    text-transform: uppercase;
    letter-spacing: 0.04em;
}
</style>
""", unsafe_allow_html=True)


# ── Session state ──────────────────────────────────────────
if 'tab' not in st.session_state:
    st.session_state['tab'] = 'single'
if 'result' not in st.session_state:
    st.session_state['result'] = None


# ── Model loading ──────────────────────────────────────────
@st.cache_resource
def load_models():
    base = os.path.dirname(os.path.abspath(__file__))
    model_dir = os.path.join(base, '..', 'models')
    try:
        fusion    = joblib.load(os.path.join(model_dir, 'fusion_model_best.pkl'))
        nlp_model = joblib.load(os.path.join(model_dir, 'logistic_regression.pkl'))
        tfidf     = joblib.load(os.path.join(model_dir, 'tfidf_vectoriser.pkl'))
        scaler    = joblib.load(os.path.join(model_dir, 'tabular_scaler.pkl'))
        return fusion, nlp_model, tfidf, scaler
    except FileNotFoundError as e:
        return None, None, None, None

fusion_model, nlp_model, tfidf_vectoriser, tabular_scaler = load_models()

if fusion_model is None:
    st.error("Model files not found. Run notebooks 01 → 04 first to generate models/ directory.")
    st.stop()


# ── Sidebar ────────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div style="display:flex;align-items:center;gap:10px;margin-bottom:1.5rem">
        <span style="font-size:20px">🔍</span>
        <span style="font-size:16px;font-weight:600;color:#1C1C1A">Fraud Detector</span>
    </div>
    """, unsafe_allow_html=True)

    st.markdown('<div class="sidebar-section-label">Navigation</div>', unsafe_allow_html=True)

    single_active = 'nav-active' if st.session_state['tab'] == 'single' else ''
    batch_active  = 'nav-active' if st.session_state['tab'] == 'batch'  else ''

    st.markdown(f'<div class="{single_active}">', unsafe_allow_html=True)
    if st.button("📄  Single review", key="nav_single"):
        st.session_state['tab'] = 'single'
        st.session_state['result'] = None
        st.rerun()
    st.markdown('</div>', unsafe_allow_html=True)

    st.markdown(f'<div class="{batch_active}">', unsafe_allow_html=True)
    if st.button("📂  Batch analysis", key="nav_batch"):
        st.session_state['tab'] = 'batch'
        st.session_state['result'] = None
        st.rerun()
    st.markdown('</div>', unsafe_allow_html=True)

    st.markdown('<div class="sidebar-section-label">Model info</div>', unsafe_allow_html=True)
    st.markdown("""
    <div class="stat-row"><span>NLP model</span><span class="stat-val">LogReg</span></div>
    <div class="stat-row"><span>Tabular</span><span class="stat-val">XGBoost</span></div>
    <div class="stat-row"><span>Fusion</span><span class="stat-val">0.6 / 0.4</span></div>
    <div class="stat-row"><span>F1 score</span><span class="stat-badge">1.000</span></div>
    <div class="stat-row"><span>AUC-ROC</span><span class="stat-badge">1.000</span></div>
    """, unsafe_allow_html=True)

    st.markdown('<div class="sidebar-section-label">Tech stack</div>', unsafe_allow_html=True)
    st.markdown("""
    <p>Python, Scikit-learn</p>
    <p>XGBoost, NLTK</p>
    <p>Streamlit, Pandas</p>
    """, unsafe_allow_html=True)


# ── Top bar ────────────────────────────────────────────────
if st.session_state['tab'] == 'single':
    title = "Single review analysis"
    subtitle = "Paste a review and get an instant fraud prediction"
else:
    title = "Batch analysis"
    subtitle = "Upload a CSV to run predictions on multiple reviews"

st.markdown(f"""
<div class="topbar">
    <div>
        <p class="topbar-title">{title}</p>
        <p class="topbar-sub">{subtitle}</p>
    </div>
    <span style="font-size:20px;color:#B8B5AD">⚙️</span>
</div>
""", unsafe_allow_html=True)

st.markdown('<div class="content-area">', unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════
# TAB: Single Review
# ══════════════════════════════════════════════════════════
if st.session_state['tab'] == 'single':

    st.markdown('<div class="input-card">', unsafe_allow_html=True)
    st.markdown('<div class="input-card-label">Review text</div>', unsafe_allow_html=True)

    review_text = st.text_area(
        label="review_text",
        label_visibility="collapsed",
        height=130,
        placeholder="Paste a product review here, e.g. This product is absolutely amazing!! Best purchase ever!!"
    )

    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown('<div class="meta-label">Rating</div>', unsafe_allow_html=True)
        rating = st.selectbox("Rating", [5, 4, 3, 2, 1], label_visibility="collapsed")
    with c2:
        st.markdown('<div class="meta-label">Review length</div>', unsafe_allow_html=True)
        st.metric(label="chars", value=f"{len(review_text)} chars", label_visibility="collapsed")
    with c3:
        st.markdown('<div class="meta-label">Verified purchase</div>', unsafe_allow_html=True)
        verified = st.selectbox("Verified", ["Yes", "No"], label_visibility="collapsed")

    st.markdown('</div>', unsafe_allow_html=True)

    analyse_clicked = st.button("🔍  Analyse review", key="analyse_btn")

    if analyse_clicked:
        if not review_text.strip():
            st.warning("Please enter a review before analysing.")
        else:
            with st.spinner("Running model..."):
                input_df = pd.DataFrame([{
                    'reviewText': review_text,
                    'overall': int(rating),
                    'verified': True if verified == "Yes" else False,
                    'unixReviewTime': int(time.time())
                }])

                try:
                    from src.feature_engineering_tabular import TabularFeatureBuilder
                    builder = TabularFeatureBuilder()
                    features_df = builder.build_features(input_df)

                    prediction = fusion_model.predict(input_df)[0]
                    fused_proba = fusion_model.predict_proba_fusion(input_df)[0]
                    nlp_proba   = fusion_model.get_nlp_proba(input_df['reviewText'])[0]
                    tab_proba   = fusion_model.get_tabular_proba(input_df)[0]

                    st.session_state['result'] = {
                        'prediction': prediction,
                        'fused_proba': float(fused_proba),
                        'nlp_proba': float(nlp_proba),
                        'tab_proba': float(tab_proba),
                        'features': features_df
                    }
                except Exception as e:
                    st.error(f"Prediction failed: {e}")

    if st.session_state.get('result'):
        r = st.session_state['result']
        is_fraud   = r['prediction'] == 1
        fused_prob = r['fused_proba']
        card_class = "result-fraud" if is_fraud else "result-genuine"
        verdict    = "⚠️ Fraudulent review detected" if is_fraud else "✅ Genuine review"

        st.markdown(f'<div class="{card_class}">', unsafe_allow_html=True)

        if is_fraud:
            st.error(verdict)
        else:
            st.success(verdict)

        m1, m2 = st.columns(2)
        with m1:
            st.metric("Fraud probability",   f"{fused_prob:.1%}")
        with m2:
            st.metric("Genuine probability", f"{1 - fused_prob:.1%}")

        st.progress(float(fused_prob))

        with st.expander("Feature breakdown"):
            feat_names = r['features'].columns.tolist()
            feat_vals  = r['features'].iloc[0].tolist()
            feat_table = pd.DataFrame({
                'Feature': feat_names,
                'Value':   [round(v, 4) if isinstance(v, float) else v for v in feat_vals]
            })
            st.dataframe(feat_table, use_container_width=True, hide_index=True)

            st.markdown("**Model probabilities**")
            prob_table = pd.DataFrame({
                'Stage':       ['NLP (60% weight)', 'Tabular (40% weight)', 'Fused (final)'],
                'Probability': [f"{r['nlp_proba']:.1%}", f"{r['tab_proba']:.1%}", f"{fused_prob:.1%}"]
            })
            st.dataframe(prob_table, use_container_width=True, hide_index=True)

        st.markdown('</div>', unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════
# TAB: Batch Analysis
# ══════════════════════════════════════════════════════════
else:
    st.caption("CSV must have columns: reviewText, overall, verified, unixReviewTime")
    uploaded = st.file_uploader("Upload CSV", type=["csv"], label_visibility="collapsed")

    if uploaded:
        df = pd.read_csv(uploaded)

        required = {'reviewText', 'overall', 'verified', 'unixReviewTime'}
        if not required.issubset(df.columns):
            st.error(f"Missing columns: {required - set(df.columns)}")
        else:
            with st.spinner(f"Analysing {len(df):,} reviews..."):
                try:
                    preds  = fusion_model.predict(df)
                    probas = fusion_model.predict_proba_fusion(df)

                    df['predicted_label']   = ['Fraud' if p == 1 else 'Genuine' for p in preds]
                    df['fraud_probability'] = [f"{p:.1%}" for p in probas]

                    total   = len(df)
                    n_fraud = int(preds.sum())
                    n_real  = total - n_fraud
                    rate    = n_fraud / total * 100

                    c1, c2, c3, c4 = st.columns(4)
                    c1.metric("Total reviews",  f"{total:,}")
                    c2.metric("Fraud detected", f"{n_fraud:,}")
                    c3.metric("Genuine",        f"{n_real:,}")
                    c4.metric("Fraud rate",     f"{rate:.1f}%")

                    display_df = df[['reviewText', 'overall', 'verified',
                                     'predicted_label', 'fraud_probability']].copy()
                    display_df['reviewText'] = display_df['reviewText'].str[:80] + '...'
                    st.dataframe(display_df, use_container_width=True, hide_index=True)

                    chart_data = pd.DataFrame(
                        df['predicted_label'].value_counts()
                    ).reset_index()
                    chart_data.columns = ['Label', 'Count']
                    st.bar_chart(chart_data.set_index('Label'))

                    csv_out = df.to_csv(index=False).encode('utf-8')
                    st.download_button(
                        label="⬇️  Export results CSV",
                        data=csv_out,
                        file_name="fraud_detection_results.csv",
                        mime="text/csv"
                    )
                except Exception as e:
                    st.error(f"Batch prediction failed: {e}")

st.markdown('</div>', unsafe_allow_html=True)
