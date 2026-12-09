import streamlit as st
import streamlit.components.v1 as components
import textwrap
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

# ============================================================
# TRIPPLE INTEL - LANDING PAGE
# ============================================================
# Run from the project folder:
#     streamlit run app.py
#
# Expected fine-tuned model directory:
#     models/distilbert
# ============================================================

st.set_page_config(
    page_title="Tripple Intel | Query Classification",
    page_icon="🟠",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# Simple page navigation using the URL query parameter.
current_page = st.query_params.get("page", "home").lower()
if current_page not in {"home", "how", "about"}:
    current_page = "home"

MODEL_ID = "Muola27/tripple-intel-distilbert"
HF_TOKEN = st.secrets["HF_TOKEN"]

# These are the seven classes used by the project.
# The model's saved id2label mapping is used first for predictions.
FALLBACK_CATEGORIES = [
    "Academic Support",
    "Accommodation",
    "Admissions",
    "Examinations",
    "Fees",
    "ICT Support",
    "Registration",
]

DISPLAY_CATEGORIES = [
    ("🎓", "Support"),
    ("🛏️", "Accommodation"),
    ("👥", "Admissions"),
    ("📝", "Examinations"),
    ("💳", "Fees"),
    ("💻", "ICT Support"),
    ("📋", "Registration"),
]

# --------------------------- MODEL ---------------------------

@st.cache_resource
def load_model():
    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_ID,
        token=HF_TOKEN
    )

    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_ID,
        token=HF_TOKEN
    )

    # The project is being run on CPU unless CUDA is available.
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()

    return tokenizer, model, device

def classify_query(text):
    tokenizer, model, device = load_model()

    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=128,
    )
    inputs = {key: value.to(device) for key, value in inputs.items()}

    with torch.no_grad():
        outputs = model(**inputs)
        probabilities = torch.softmax(outputs.logits, dim=1)[0]

    predicted_id = int(torch.argmax(probabilities).item())
    confidence = float(probabilities[predicted_id].item())

    id2label = model.config.id2label or {}
    category = id2label.get(predicted_id, id2label.get(str(predicted_id)))

    # Fall back to the project's known class order if the model has
    # generic labels such as LABEL_0, LABEL_1, etc.
    if not category or str(category).startswith("LABEL_"):
        if predicted_id >= len(FALLBACK_CATEGORIES):
            raise ValueError("The model returned an unexpected class index.")
        category = FALLBACK_CATEGORIES[predicted_id]

    return str(category), confidence


# --------------------------- DESIGN ---------------------------

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

    :root {
        --orange: #ff7900;
        --orange-light: #ff9500;
        --black: #080808;
        --white: #ffffff;
    }

    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }

    .stApp {
        background:
            radial-gradient(ellipse at 100% 25%, rgba(255, 105, 0, .20), transparent 35%),
            radial-gradient(ellipse at 0% 82%, rgba(255, 105, 0, .18), transparent 28%),
            linear-gradient(115deg, #080808 0%, #0b0b0b 58%, #100a05 100%);
        color: var(--white);
    }

    #MainMenu, footer, header {
        visibility: hidden;
    }

    .block-container {
        max-width: none;
        padding: .35rem 5vw .8rem;
    }

    /* Header and brand */
    .topbar {
        position: sticky;
        top: 0;
        z-index: 999;
        background: rgba(8,8,8,.97);
        backdrop-filter: blur(12px);
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 22px;
        padding: 8px 5vw 12px;
        border-bottom: 1px solid rgba(255,255,255,.18);
        margin: -.35rem -5vw 22px;
        width: calc(100% + 10vw);
        box-sizing: border-box;
    }

    .brand-wrap {
        display: flex;
        align-items: center;
        gap: 18px;
    }

    .brand-mark {
        position: relative;
        color: #fff;
        font-size: 28px;
        font-weight: 800;
        letter-spacing: -1.4px;
        line-height: 1;
        white-space: nowrap;
        padding-left: 9px;
    }

    .brand-mark .intel {
        color: var(--orange);
    }

    .brand-cap {
        position: absolute;
        top: -27px;
        left: 62px;
        color: #fff;
        font-size: 27px;
    }

    .brand-orbit {
        position: absolute;
        left: -13px;
        top: -19px;
        width: 58px;
        height: 58px;
        border: 4px solid var(--orange);
        border-right-color: transparent;
        border-bottom-color: transparent;
        border-radius: 50%;
        transform: rotate(-28deg);
    }

    .brand-divider {
        width: 1px;
        height: 55px;
        background: rgba(255,255,255,.45);
    }

    .brand-subtitle {
        color: #ededed;
        font-size: 14px;
        line-height: 1.45;
    }

    .nav-items {
        color: #f3f3f3;
        font-size: 14px;
        font-weight: 500;
        white-space: nowrap;
        text-align: right;
    }

    .nav-items .active {
        color: var(--orange-light);
        font-weight: 700;
        border-bottom: 2px solid var(--orange);
        padding-bottom: 9px;
    }

    /* Hero */
    .hero {
        text-align: center;
        padding: 0 8px 0;
        margin-top: 0;
    }

    .ai-pill {
        display: inline-flex;
        align-items: center;
        gap: 11px;
        border: 1px solid rgba(255,121,0,.85);
        border-radius: 40px;
        padding: 10px 22px;
        color: #f7f7f7;
        background: rgba(255,121,0,.06);
        font-size: 15px;
        margin-bottom: 12px;
    }

    .ai-pill .bot {
        color: #ff9b00;
        font-size: 21px;
    }

    .hero h1 {
        color: #fff;
        font-size: clamp(38px, 4.2vw, 64px);
        font-weight: 800;
        line-height: 1.04;
        letter-spacing: -2px;
        margin: 0 0 30px;
    }

    .hero h1 .accent {
        color: var(--orange);
    }

    /* Query box */
    .query-shell {
        max-width: 1000px;
        margin: 0 auto;
        padding: 20px;
        border: 1px solid rgba(255,255,255,.27);
        border-radius: 23px;
        background: rgba(20,20,20,.82);
        box-shadow: 0 15px 55px rgba(0,0,0,.25);
    }

    [data-testid="stForm"] {
        max-width: 1000px;
        margin: 0 auto !important;
        padding: 14px 14px 10px !important;
        border: 1px solid rgba(255,255,255,.27) !important;
        border-radius: 20px !important;
        background: rgba(20,20,20,.72) !important;
        box-shadow: 0 12px 42px rgba(0,0,0,.22);
    }

    [data-testid="stForm"] [data-testid="stHorizontalBlock"] {
        align-items: center;
        gap: 12px;
    }

    .stTextArea textarea {
        background: rgba(52,52,52,.88) !important;
        color: #fff !important;
        border: 1px solid rgba(255,255,255,.48) !important;
        border-radius: 15px !important;
        font-size: 17px !important;
        min-height: 54px !important;
    }

    .stTextArea textarea::placeholder {
        color: #c8c8c8 !important;
    }

    .stTextArea textarea:focus {
        border-color: var(--orange) !important;
        box-shadow: 0 0 0 1px var(--orange) !important;
    }

    .stTextArea label {
        display: none;
    }

    div.stButton > button,
    div.stFormSubmitButton > button {
        background: linear-gradient(100deg, #ff7900, #ff8500) !important;
        color: white !important;
        border: 0 !important;
        border-radius: 13px !important;
        min-height: 54px !important;
        font-size: 16px !important;
        font-weight: 700 !important;
        width: 100%;
        transition: .2s ease;
    }

    div.stButton > button:hover,
    div.stFormSubmitButton > button:hover {
        background: #ff941f !important;
        transform: translateY(-1px);
        box-shadow: 0 8px 25px rgba(255,121,0,.22);
    }

    /* Categories */
    .section-title {
        max-width: 900px;
        text-align: center;
        color: #fff;
        font-size: 23px;
        font-weight: 700;
        margin: 24px auto 14px;
    }

    .category-card {
        min-height: 78px;
        border: 1px solid rgba(255,255,255,.25);
        border-radius: 17px;
        background: linear-gradient(145deg, rgba(34,34,34,.95), rgba(18,18,18,.92));
        display: flex;
        flex-direction: column;
        align-items: center;
        justify-content: center;
        gap: 10px;
        text-align: center;
        color: white;
        font-size: 13px;
        font-weight: 500;
        padding: 8px 5px;
    }

    .category-icon {
        color: var(--orange);
        font-size: 27px;
        line-height: 1;
    }

    /* Classification result */
    .result-card {
        max-width: 1000px;
        margin: 25px auto 0;
        padding: 22px 26px;
        border: 1px solid rgba(255,121,0,.68);
        border-radius: 18px;
        background: rgba(35,25,15,.78);
    }

    .result-label {
        color: #ffad55;
        font-size: 12px;
        font-weight: 700;
        letter-spacing: 1.3px;
        text-transform: uppercase;
    }

    .result-category {
        color: #ff8a00;
        font-size: 28px;
        font-weight: 800;
        margin: 5px 0;
    }

    .result-confidence {
        color: #e7e7e7;
        font-size: 15px;
    }

    .footer-note {
        text-align: center;
        color: #777;
        font-size: 12px;
        margin-top: 22px;
    }

    @media (max-width: 760px) {
        .topbar {
            margin: -.35rem -5vw 18px;
            width: calc(100% + 10vw);
            padding-left: 5vw;
            padding-right: 5vw;
        }

        [data-testid="stForm"] {
            padding: 10px !important;
        }

        .brand-subtitle,
        .brand-divider {
            display: none;
        }

        .nav-items {
            font-size: 10px;
        }

        .hero h1 {
            letter-spacing: -1px;
            margin-bottom: 16px;
        }

        .query-shell {
            padding: 12px;
        }

        .category-card {
            min-height: 78px;
            font-size: 11px;
        }
    }

    /* Navigation links */
    .nav-items {
        display: flex;
        align-items: center;
        justify-content: flex-end;
        gap: 27px;
    }

    .nav-items a {
        color: #f3f3f3;
        text-decoration: none;
        font-size: 14px;
        font-weight: 500;
        padding: 8px 0;
        transition: color .2s ease;
    }

    .nav-items a:hover,
    .nav-items a.active {
        color: var(--orange-light);
    }

    .nav-items a.active {
        border-bottom: 2px solid var(--orange);
    }

    
    /* How it Works page */
    .how-page {
        max-width: 1250px;
        min-height: 0;
        margin: 12px auto 5px;
        padding: 22px 4vw 20px;
        position: relative;
        overflow: hidden;
        border: 1px solid rgba(255,255,255,.06);
        border-radius: 24px;
        background:
            radial-gradient(ellipse at 0% 20%, rgba(255,121,0,.19), transparent 26%),
            radial-gradient(ellipse at 80% 100%, rgba(255,121,0,.16), transparent 28%),
            linear-gradient(135deg, #050d0e 0%, #071011 55%, #080b0c 100%);
        box-sizing: border-box;
    }

    .how-heading {
        text-align: center;
        max-width: 650px;
        margin: 0 auto 24px;
        position: relative;
        z-index: 1;
    }

    .how-eyebrow {
        color: #ffad55;
        font-size: 10px;
        font-weight: 800;
        letter-spacing: 2px;
        margin-bottom: 8px;
    }

    .how-heading h1 {
        color: #f5f5f5;
        font-size: clamp(25px, 2.4vw, 34px);
        line-height: 1.15;
        font-weight: 500;
        letter-spacing: -1px;
        margin: 0 0 9px;
    }

    .how-heading h1 span {
        color: var(--orange);
        font-weight: 800;
    }

    .how-heading p {
        color: #b9c0c0;
        font-size: 12px;
        line-height: 1.5;
        margin: 0 auto;
        max-width: 590px;
    }

    .process-grid {
        display: grid;
        grid-template-columns: repeat(4, minmax(0, 1fr));
        gap: 15px;
        position: relative;
        z-index: 1;
    }

    .process-card {
        min-height: 155px;
        position: relative;
        padding: 15px 14px 13px;
        border: 1px solid rgba(255,255,255,.08);
        border-radius: 16px;
        background: linear-gradient(145deg, rgba(24,27,43,.98), rgba(17,20,34,.98));
        box-shadow: 0 12px 30px rgba(0,0,0,.18);
        box-sizing: border-box;
    }

    .process-number {
        position: absolute;
        top: -13px;
        right: 10px;
        width: 34px;
        height: 34px;
        display: flex;
        align-items: center;
        justify-content: center;
        border-radius: 50%;
        color: #111;
        font-size: 18px;
        font-weight: 800;
        background: linear-gradient(145deg, #fff4df, #b9a68d);
        box-shadow: 0 4px 12px rgba(0,0,0,.3);
    }

    .process-icon {
        width: 34px;
        height: 34px;
        display: flex;
        align-items: center;
        justify-content: center;
        margin-bottom: 10px;
        border: 1px solid rgba(255,255,255,.13);
        border-radius: 10px;
        color: #ff9a35;
        font-size: 18px;
        background: rgba(255,255,255,.025);
    }

    .process-card h3 {
        color: #fff;
        font-size: 13px;
        font-weight: 700;
        margin: 0 0 7px;
    }

    .process-card p {
        color: #b8bdc8;
        font-size: 10px;
        line-height: 1.55;
        margin: 0;
    }

    .how-flow {
        margin: 17px auto 0;
        max-width: 850px;
        display: flex;
        align-items: center;
        justify-content: center;
        flex-wrap: wrap;
        gap: 8px;
        color: #d7d7d7;
        font-size: 10px;
        position: relative;
        z-index: 1;
    }

    .how-flow span {
        padding: 7px 11px;
        border: 1px solid rgba(255,121,0,.35);
        border-radius: 9px;
        background: rgba(255,121,0,.06);
    }

    .how-flow b {
        color: var(--orange);
        font-size: 15px;
    }

    @media (max-width: 900px) {
        .process-grid {
            grid-template-columns: repeat(2, minmax(0, 1fr));
            row-gap: 24px;
        }

        .how-page {
            padding: 25px 22px;
        }
    }

    @media (max-width: 600px) {
        .topbar {
            gap: 10px;
        }

        .brand-mark {
            font-size: 21px;
        }

        .brand-cap {
            display: none;
        }

        .brand-orbit {
            width: 43px;
            height: 43px;
        }

        .nav-items {
            gap: 12px;
        }

        .nav-items a {
            font-size: 11px;
        }

        .process-grid {
            grid-template-columns: 1fr;
        }

        .process-card {
            min-height: 145px;
        }

        .how-page {
            margin-top: 12px;
            padding: 22px 16px;
        }

        .how-heading {
            margin-bottom: 22px;
        }
    }

    }

    </style>
    """,
    unsafe_allow_html=True,
)


# --------------------------- HEADER ---------------------------

home_active = "active" if current_page == "home" else ""
how_active = "active" if current_page == "how" else ""
about_active = "active" if current_page == "about" else ""

st.markdown(
    f"""
    <div class="topbar">
        <div class="brand-wrap">
            <div class="brand-mark">
                <div class="brand-orbit"></div>
                <span class="brand-cap">🎓</span>
                Tripple <span class="intel">Intel</span>
            </div>
            <div class="brand-divider"></div>
            <div class="brand-subtitle">
                AI Student Query<br>Classification System
            </div>
        </div>
        <nav class="nav-items">
            <a class="{home_active}" href="?page=home" target="_self">Home</a>
            <a class="{how_active}" href="?page=how" target="_self">How it Works</a>
            <a class="{about_active}" href="?page=about" target="_self">About</a>
            <!--<a href="#admin" onclick="return false;">Admin Login</a>-->
        </nav>
    </div>
    """,
    unsafe_allow_html=True,
)

if current_page == "home":
    # --------------------------- HERO ---------------------------

    st.markdown(
        """
        <div class="hero">
            <h1>
                Intelligence Behind<br>
                <span class="accent">Every Query.</span>
            </h1>
        </div>
        """,
        unsafe_allow_html=True,
    )


    # --------------------------- QUERY INPUT ---------------------------

    with st.form("tripple_intel_query_form", clear_on_submit=False):
        query_col, button_col = st.columns(
            [4.5, 1.35],
            vertical_alignment="center",
        )

        with query_col:
            query = st.text_area(
                "Enter your query",
                key="student_query",
                placeholder="💬  Type your query here...",
                height=62,
                label_visibility="collapsed",
            )

        with button_col:
            submitted = st.form_submit_button(
                "➤  Classify Query",
                use_container_width=True,
            )

    if submitted:
        if not query.strip():
            st.warning("Please enter a query before selecting Classify Query.")
        else:
            try:
                with st.spinner("Tripple Intel is analysing your query..."):
                    category, confidence = classify_query(query.strip())

                st.session_state["classification_result"] = {
                    "category": category,
                    "confidence": confidence,
                    "query": query.strip(),
                }

            except Exception as error:
                st.error(
                    "The query could not be classified. Confirm that your trained "
                    f"Hugging Face model '{MODEL_ID}'. Details: {error}"
                )


    # --------------------------- RESULT ---------------------------

    if "classification_result" in st.session_state:
        result = st.session_state["classification_result"]

        st.markdown(
            f"""
            <div class="result-card">
                <div style="display:flex; align-items:center; justify-content:space-between; gap:18px; flex-wrap:wrap;">
                    <div>
                        <div class="result-label">Classified Category</div>
                        <div class="result-category">{result["category"]}</div>
                    </div>
                    <div style="text-align:right;">
                        <div class="result-label">Confidence</div>
                        <div class="result-category">{result["confidence"] * 100:.2f}%</div>
                    </div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # --------------------------- QUERY CATEGORIES ---------------------------

    st.markdown(
        '<div class="section-title">Query Categories</div>',
        unsafe_allow_html=True,
    )

    category_spacer_left, category_area, category_spacer_right = st.columns([1.1, 7, 1.1])
    with category_area:
        category_columns = st.columns(7, gap="small")

        for column, (icon, category) in zip(category_columns, DISPLAY_CATEGORIES):
            with column:
                st.markdown(
                    f"""
                    <div class="category-card">
                        <div class="category-icon">{icon}</div>
                        <div>{category}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )



elif current_page == "how":
    # --------------------------- HOW IT WORKS PAGE ---------------------------

    components.html(
        """
        <style>
            * { box-sizing: border-box; }
            body {
                margin: 0;
                padding: 0;
                background: transparent;
                font-family: Inter, Arial, sans-serif;
                color: #ffffff;
            }
            .how-page {
                position: relative;
                overflow: hidden;
                width: 100%;
                min-height: 610px;
                padding: 62px 5.5% 55px;
                border-radius: 24px;
                background:
                    radial-gradient(ellipse at 0% 30%, rgba(255,121,0,.15), transparent 36%),
                    radial-gradient(ellipse at 100% 85%, rgba(255,121,0,.13), transparent 35%),
                    #031011;
            }
            .how-heading {
                position: relative;
                z-index: 1;
                text-align: center;
                max-width: 760px;
                margin: 0 auto 76px;
            }
            .how-eyebrow {
                color: #ff9a35;
                font-size: 11px;
                font-weight: 800;
                letter-spacing: 3px;
                margin-bottom: 22px;
            }
            .how-heading h1 {
                color: #f5f5f5;
                font-size: clamp(28px, 3.2vw, 43px);
                line-height: 1.2;
                font-weight: 500;
                letter-spacing: -1px;
                margin: 0 0 22px;
            }
            .how-heading h1 span { color: #ff7900; font-weight: 800; }
            .how-heading p {
                color: #b9c0c0;
                font-size: 14px;
                line-height: 1.8;
                margin: 0 auto;
                max-width: 650px;
            }
            .process-grid {
                display: grid;
                grid-template-columns: repeat(4, minmax(0, 1fr));
                gap: 18px;
                position: relative;
                z-index: 1;
            }
            .process-card {
                min-height: 205px;
                position: relative;
                padding: 23px 19px 20px;
                border: 1px solid rgba(255,255,255,.08);
                border-radius: 16px;
                background: linear-gradient(145deg, #181b2b, #111422);
                box-shadow: 0 12px 30px rgba(0,0,0,.18);
            }
            .process-number {
                position: absolute;
                top: -17px;
                right: 12px;
                width: 39px;
                height: 39px;
                display: flex;
                align-items: center;
                justify-content: center;
                border-radius: 50%;
                color: #111;
                font-size: 20px;
                font-weight: 800;
                background: linear-gradient(145deg, #fff4df, #b9a68d);
                box-shadow: 0 4px 12px rgba(0,0,0,.3);
            }
            .process-icon {
                width: 42px;
                height: 42px;
                display: flex;
                align-items: center;
                justify-content: center;
                margin-bottom: 18px;
                border: 1px solid rgba(255,255,255,.13);
                border-radius: 12px;
                color: #ff9a35;
                font-size: 21px;
                background: rgba(255,255,255,.025);
            }
            .process-card h3 {
                color: #fff;
                font-size: 14px;
                font-weight: 700;
                margin: 0 0 10px;
            }
            .process-card p {
                color: #b8bdc8;
                font-size: 12px;
                line-height: 1.75;
                margin: 0;
            }
            .how-flow {
                margin: 42px auto 0;
                max-width: 850px;
                display: flex;
                align-items: center;
                justify-content: center;
                flex-wrap: wrap;
                gap: 12px;
                color: #d7d7d7;
                font-size: 12px;
            }
            .how-flow span {
                padding: 10px 14px;
                border: 1px solid rgba(255,121,0,.35);
                border-radius: 9px;
                background: rgba(255,121,0,.06);
            }
            .how-flow b { color: #ff7900; font-size: 17px; }
            @media (max-width: 900px) {
                .process-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); row-gap: 28px; }
                .how-page { padding: 48px 25px; }
            }
            @media (max-width: 600px) {
                .process-grid { grid-template-columns: 1fr; }
                .process-card { min-height: 170px; }
                .how-page { padding: 40px 18px; }
                .how-heading { margin-bottom: 48px; }
            }
        </style>
        <section class="how-page">
            <div class="how-heading">
                <div class="how-eyebrow">THE PROCESS</div>
                <h1>A Simple, Clear 4-Step<br><span>Query Classification Process</span></h1>
                <p>Tripple Intel follows a straightforward process to understand a student's query and identify the university service category that best matches it.</p>
            </div>
            <div class="process-grid">
                <article class="process-card">
                    <div class="process-number">1</div>
                    <div class="process-icon">✎</div>
                    <h3>Enter Your Query</h3>
                    <p>A student types a question or concern into the query box on the Tripple Intel homepage.</p>
                </article>
                <article class="process-card">
                    <div class="process-number">2</div>
                    <div class="process-icon">⌕</div>
                    <h3>AI Analyses Your Query</h3>
                    <p>The DistilBERT language model analyses the submitted text to understand its content and context.</p>
                </article>
                <article class="process-card">
                    <div class="process-number">3</div>
                    <div class="process-icon">▤</div>
                    <h3>Get Your Classification</h3>
                    <p>The system predicts the most relevant category and displays the model's confidence score.</p>
                </article>
                <article class="process-card">
                    <div class="process-number">4</div>
                    <div class="process-icon">⌖</div>
                    <h3>Identify the Service Area</h3>
                    <p>The predicted category helps identify the university service area relevant to the student's query.</p>
                </article>
            </div>
            <div class="how-flow">
                <span>Student Query</span><b>→</b>
                <span>DistilBERT Model</span><b>→</b>
                <span>Predicted Category</span><b>→</b>
                <span>University Service Area</span>
            </div>
        </section>
        """,
        height=680,
        scrolling=False,
    )

else:
    # --------------------------- ABOUT PAGE ---------------------------

    st.html(
        """
        <style>
            .about-page {
                width: 100%;
                min-height: 650px;
                padding: 38px 4% 30px;
                color: #fff;
                text-align: center;
                background:
                    radial-gradient(ellipse at 100% 20%, rgba(255,121,0,.20), transparent 35%),
                    radial-gradient(ellipse at 0% 80%, rgba(255,121,0,.18), transparent 35%),
                    #080808;
                border-radius: 18px;
            }

            .about-label {
                display: inline-block;
                padding: 10px 28px;
                border: 1.5px solid #ff7900;
                border-radius: 40px;
                font-size: 16px;
                font-weight: 700;
                margin-bottom: 12px;
            }

            .about-page h1 {
                color: #fff;
                font-size: clamp(30px, 4vw, 48px);
                font-weight: 800;
                margin: 0 0 18px;
            }

            .about-page h1 span {
                color: #ff7900;
            }

            .about-description {
                max-width: 900px;
                margin: 0 auto;
                color: #e0e0e0;
                font-size: 17px;
                line-height: 1.7;
            }

            .contributors-heading {
                display: flex;
                align-items: center;
                justify-content: center;
                gap: 25px;
                margin: 35px 0 24px;
                font-size: 30px;
                font-weight: 800;
            }

            .contributors-heading span {
                width: 100px;
                height: 3px;
                background: #ff7900;
            }

            .contributors-grid {
                display: grid;
                grid-template-columns: repeat(3, minmax(0, 1fr));
                gap: 24px;
                max-width: 1100px;
                margin: 0 auto 30px;
            }

            .contributor-card {
                min-height: 145px;
                padding: 18px;
                display: flex;
                flex-direction: column;
                align-items: center;
                justify-content: center;
                gap: 12px;
                border: 1px solid rgba(255,255,255,.22);
                border-radius: 19px;
                background: rgba(255,255,255,.07);
            }

            .contributor-icon {
                width: 65px;
                height: 65px;
                display: flex;
                align-items: center;
                justify-content: center;
                border-radius: 50%;
                background: #e87500;
                color: white;
                font-size: 34px;
            }

            .contributor-card h3 {
                margin: 0;
                color: #fff;
                font-size: 18px;
                font-weight: 700;
            }

            .about-acknowledgement {
                max-width: 1100px;
                margin: 0 auto;
                padding: 22px 35px;
                display: flex;
                align-items: center;
                justify-content: center;
                gap: 28px;
                text-align: left;
                border: 1px solid rgba(255,255,255,.25);
                border-radius: 20px;
                background: rgba(255,255,255,.07);
            }

            .ack-icon {
                color: #ff7900;
                font-size: 48px;
                padding-right: 25px;
                border-right: 2px solid #ff7900;
            }

            .ack-text {
                color: #eee;
                font-size: 16px;
                line-height: 1.7;
            }

            .ack-text strong {
                color: #ff8a00;
            }

            @media (max-width: 750px) {
                .contributors-grid {
                    grid-template-columns: 1fr;
                    gap: 14px;
                }

                .about-acknowledgement {
                    flex-direction: column;
                    text-align: center;
                    padding: 18px;
                }

                .ack-icon {
                    border-right: none;
                    border-bottom: 2px solid #ff7900;
                    padding: 0 0 12px;
                }

                .contributors-heading {
                    font-size: 24px;
                    gap: 12px;
                }

                .contributors-heading span {
                    width: 45px;
                }
            }
        </style>

        <section class="about-page">

            <div class="about-label">About Tripple Intel</div>

            <h1>
                What is <span>Tripple Intel?</span>
            </h1>

            <p class="about-description">
                Tripple Intel is an AI-powered student query classification
                system that uses Natural Language Processing (NLP) to
                automatically classify student queries into relevant
                university service categories.
            </p>

            <div class="contributors-heading">
                <span></span>
                Contributors
                <span></span>
            </div>

            <div class="contributors-grid">

                <div class="contributor-card">
                    <div class="contributor-icon">♙</div>
                    <h3>Dr. Fortine Mata</h3>
                </div>

                <div class="contributor-card">
                    <div class="contributor-icon">♙</div>
                    <h3>Mr. Boniface Mwangi</h3>
                </div>

                <div class="contributor-card">
                    <div class="contributor-icon">♙</div>
                    <h3>Ms. Veronica Muola</h3>
                </div>

            </div>

            <div class="about-acknowledgement">

                <div class="ack-icon">🎓</div>

                <div class="ack-text">
                    Developed as a capstone project in contribution to the
                    <strong>Africa AI Programme – Upskilling Programme</strong>,
                    at the <strong>University of Embu.</strong>
                </div>

            </div>

        </section>
        """,
    )

