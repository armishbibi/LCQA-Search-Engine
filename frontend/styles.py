import streamlit as st


# --------------------------------------------------
# Buttons that get the quiet "outline" look instead of the solid green one.
# Streamlit (1.39+) adds an `st-key-<key>` class to widgets that have a key,
# so these match the keys used in layout.py and results.py.
# On older Streamlit versions they simply stay solid green.
# --------------------------------------------------

_SECONDARY_KEYS = (
    '[class*="st-key-lcqa_sample_"]',
    '[class*="st-key-lcqa_ac_"]',
    ".st-key-lcqa_clear_results",
    ".st-key-lcqa_previous_page",
    ".st-key-lcqa_next_page",
)


def _secondary(suffix=""):
    """Selector list for the outline buttons, e.g. _secondary(':hover')."""
    return ",\n".join(f".stApp {key} button{suffix}" for key in _SECONDARY_KEYS)


_SECONDARY_CSS = f"""
{_secondary()} {{
    background-color: #FFFFFF !important;
    color: var(--lcqa-green-dark) !important;
    border: 1.5px solid var(--lcqa-border-strong) !important;
    box-shadow: none !important;
    font-weight: 500 !important;
}}
{_secondary(" p")},
{_secondary(" span")} {{
    color: var(--lcqa-green-dark) !important;
}}
{_secondary(":hover")} {{
    background-color: var(--lcqa-cream) !important;
    border-color: var(--lcqa-gold) !important;
    color: var(--lcqa-green-dark) !important;
}}
"""


_BASE_CSS = """
@import url('https://fonts.googleapis.com/css2?family=Newsreader:opsz,wght@6..72,500;6..72,600&family=Public+Sans:wght@400;500;600;700&display=swap');

/* ============================================================
   TOKENS  (results.py reads --lcqa-green / --lcqa-cream / --lcqa-gold)
   ============================================================ */
:root {
    color-scheme: light only;

    --lcqa-green: #1F4D3A;
    --lcqa-green-dark: #143527;
    --lcqa-green-light: #2B684E;
    --lcqa-cream: #F7F1E3;
    --lcqa-gold: #C9A227;
    --lcqa-gold-soft: #F1E2A8;

    --lcqa-page: #FBF9F4;
    --lcqa-surface: #FFFFFF;
    --lcqa-sidebar: #F3EEE1;
    --lcqa-border: #DDD5C0;
    --lcqa-border-strong: #BFB7A4;
    --lcqa-text: #16221D;
    --lcqa-muted: #4A5A53;

    --lcqa-serif: 'Newsreader', Georgia, 'Times New Roman', serif;
    --lcqa-sans: 'Public Sans', 'Segoe UI', -apple-system, BlinkMacSystemFont, sans-serif;
}

/* ============================================================
   PAGE BASE  (explicit light surface + dark text, whatever the OS theme)
   ============================================================ */
.stApp,
[data-testid="stAppViewContainer"],
[data-testid="stMain"] {
    background-color: var(--lcqa-page) !important;
    color: var(--lcqa-text) !important;
    color-scheme: light only;
    font-family: var(--lcqa-sans);
}

header[data-testid="stHeader"] {
    background-color: var(--lcqa-page) !important;
}

header[data-testid="stHeader"] button,
header[data-testid="stHeader"] svg,
[data-testid="stSidebarCollapseButton"] button,
[data-testid="stExpandSidebarButton"] {
    color: var(--lcqa-text) !important;
    fill: currentColor !important;
}

[data-testid="stDecoration"],
footer,
#MainMenu {
    display: none !important;
}

.stApp [data-testid="stMainBlockContainer"],
.stApp .block-container {
    max-width: 1120px;
    padding-top: 2rem;
    padding-bottom: 3rem;
}

/* Text */
.stApp p,
.stApp li,
.stApp label,
.stApp strong,
.stApp em,
.stApp small,
.stApp [data-testid="stMarkdownContainer"],
.stApp [data-testid="stWidgetLabel"],
.stApp [data-testid="stWidgetLabel"] p,
.stApp [data-testid="stWidgetLabel"] label {
    color: var(--lcqa-text) !important;
}

.stApp [data-testid="stWidgetLabel"] p {
    font-size: 0.9rem;
    font-weight: 600;
}

.stApp h1, .stApp h2, .stApp h3, .stApp h4, .stApp h5, .stApp h6 {
    color: var(--lcqa-green-dark) !important;
    font-family: var(--lcqa-serif);
    letter-spacing: -0.01em;
}

.stApp [data-testid="stCaptionContainer"],
.stApp [data-testid="stCaptionContainer"] * {
    color: var(--lcqa-muted) !important;
}

.stApp a {
    color: var(--lcqa-green-light) !important;
}

.stApp hr {
    border-color: var(--lcqa-border) !important;
    margin: 2rem 0 !important;
}

/* ============================================================
   HEADER BANNER
   ============================================================ */
.lcqa-header {
    position: relative;
    overflow: hidden;
    background: linear-gradient(120deg, #143527 0%, #1F4D3A 70%, #2B684E 100%);
    border-bottom: 3px solid var(--lcqa-gold);
    border-radius: 16px;
    padding: 2.3rem 2.6rem 2.2rem;
    margin: 0 0 1.75rem 0;
    box-shadow: 0 8px 24px rgba(20, 53, 39, 0.14);
}

/* Eight-pointed star lattice, fading in from the right edge */
.lcqa-header::before {
    content: "";
    position: absolute;
    inset: 0;
    background-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='64' height='64' viewBox='0 0 64 64'%3E%3Cpath d='M32 4 L38.5 16.3 L51.8 12.2 L47.7 25.5 L60 32 L47.7 38.5 L51.8 51.8 L38.5 47.7 L32 60 L25.5 47.7 L12.2 51.8 L16.3 38.5 L4 32 L16.3 25.5 L12.2 12.2 L25.5 16.3 Z' fill='none' stroke='%23C9A227' stroke-opacity='0.5' stroke-width='1'/%3E%3C/svg%3E");
    background-size: 64px 64px;
    opacity: 0.45;
    -webkit-mask-image: linear-gradient(90deg, transparent 25%, #000 100%);
    mask-image: linear-gradient(90deg, transparent 25%, #000 100%);
    pointer-events: none;
}

.lcqa-header-inner {
    position: relative;
    max-width: 40rem;
}

.stApp .lcqa-header .lcqa-badge {
    display: inline-block;
    background-color: rgba(201, 162, 39, 0.2);
    border: 1px solid rgba(229, 193, 88, 0.7);
    color: #FFF6DC !important;
    font-size: 0.8rem;
    font-weight: 600;
    padding: 0.2rem 0.75rem;
    border-radius: 999px;
    margin-bottom: 0.9rem;
}

.stApp .lcqa-header .lcqa-title {
    font-family: var(--lcqa-serif);
    font-size: 2.6rem !important;
    font-weight: 600 !important;
    line-height: 1.12 !important;
    letter-spacing: -0.015em;
    margin: 0 0 0.7rem 0 !important;
    padding: 0 !important;
    color: #FFFFFF !important;
}

.stApp .lcqa-header .lcqa-subtitle {
    font-size: 1.02rem !important;
    line-height: 1.6 !important;
    margin: 0 !important;
    color: #EFE9D8 !important;
}

/* ============================================================
   SECTION HEADINGS, CHIP LABELS, EMPTY STATE
   ============================================================ */
.stApp .lcqa-section-title {
    font-family: var(--lcqa-serif);
    font-size: 1.6rem;
    font-weight: 600;
    line-height: 1.25;
    color: var(--lcqa-green-dark) !important;
    margin: 0 0 0.2rem 0;
}

.stApp .lcqa-section-sub {
    font-size: 0.95rem;
    color: var(--lcqa-muted) !important;
    margin: 0 0 1rem 0;
}

.stApp .lcqa-ac-label {
    font-size: 0.88rem;
    font-weight: 600;
    color: var(--lcqa-muted) !important;
    margin: 0.9rem 0 0.35rem 0;
}

.stApp .lcqa-empty {
    border: 1.5px dashed var(--lcqa-border-strong);
    border-radius: 12px;
    padding: 1.6rem 1.4rem;
    margin-top: 1.25rem;
    text-align: center;
    background-color: rgba(255, 255, 255, 0.6);
}

.stApp .lcqa-empty-title {
    font-family: var(--lcqa-serif);
    font-size: 1.2rem;
    font-weight: 600;
    color: var(--lcqa-green-dark) !important;
    margin: 0 0 0.25rem 0;
}

.stApp .lcqa-empty-text {
    font-size: 0.93rem;
    color: var(--lcqa-muted) !important;
    margin: 0;
}

.stApp .lcqa-footer {
    text-align: center;
    color: var(--lcqa-muted) !important;
    font-size: 0.85rem;
    padding: 0.5rem 0;
}

/* ============================================================
   SIDEBAR
   ============================================================ */
section[data-testid="stSidebar"],
section[data-testid="stSidebar"] > div {
    background-color: var(--lcqa-sidebar) !important;
}

section[data-testid="stSidebar"] {
    border-right: 1px solid var(--lcqa-border) !important;
}

.stApp .lcqa-side-title {
    font-family: var(--lcqa-serif);
    font-size: 1.35rem;
    font-weight: 600;
    color: var(--lcqa-green-dark) !important;
    margin: 0 0 0.9rem 0;
}

.stApp .lcqa-side-heading {
    font-size: 0.95rem;
    font-weight: 700;
    color: var(--lcqa-green-dark) !important;
    margin: 0.4rem 0 0.6rem 0;
}

.lcqa-stats {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 0.5rem;
    margin-bottom: 0.5rem;
}

.lcqa-stat {
    background-color: var(--lcqa-surface);
    border: 1px solid var(--lcqa-border);
    border-left: 3px solid var(--lcqa-gold);
    border-radius: 8px;
    padding: 0.5rem 0.7rem;
}

.lcqa-stat-wide {
    grid-column: span 2;
}

.stApp .lcqa-stat-value {
    font-family: var(--lcqa-serif);
    font-size: 1.4rem;
    font-weight: 600;
    line-height: 1.2;
    color: var(--lcqa-green-dark) !important;
}

.stApp .lcqa-stat-label {
    font-size: 0.78rem;
    color: var(--lcqa-muted) !important;
}

.lcqa-arch {
    margin: 0;
}

.lcqa-arch dt {
    font-size: 0.85rem;
    font-weight: 700;
    color: var(--lcqa-green-dark) !important;
    margin-top: 0.55rem;
}

.lcqa-arch dd {
    font-size: 0.85rem;
    color: var(--lcqa-muted) !important;
    margin: 0.1rem 0 0 0;
}

/* ============================================================
   INPUTS
   ============================================================ */
div[data-baseweb="input"],
div[data-baseweb="textarea"] {
    background-color: #FFFFFF !important;
    border: 1.5px solid var(--lcqa-border-strong) !important;
    border-radius: 10px !important;
}

div[data-baseweb="base-input"] {
    background-color: #FFFFFF !important;
}

div[data-baseweb="input"]:focus-within,
div[data-baseweb="textarea"]:focus-within {
    border-color: var(--lcqa-green) !important;
    box-shadow: 0 0 0 3px rgba(31, 77, 58, 0.16) !important;
}

div[data-testid="stTextInput"] input,
div[data-testid="stTextArea"] textarea {
    background-color: transparent !important;
    border: none !important;
    box-shadow: none !important;
    color: var(--lcqa-text) !important;
    -webkit-text-fill-color: var(--lcqa-text) !important;
    caret-color: var(--lcqa-green) !important;
    font-family: var(--lcqa-sans);
    font-size: 1rem !important;
    padding: 0.7rem 0.9rem !important;
}

div[data-testid="stTextInput"] input::placeholder,
div[data-testid="stTextArea"] textarea::placeholder {
    color: #6B7872 !important;
    -webkit-text-fill-color: #6B7872 !important;
    opacity: 1 !important;
}

/* Select box and its dropdown */
div[data-baseweb="select"] > div {
    background-color: #FFFFFF !important;
    border: 1.5px solid var(--lcqa-border-strong) !important;
    border-radius: 10px !important;
    min-height: 2.6rem;
}

div[data-baseweb="select"] *,
div[data-baseweb="select"] input {
    color: var(--lcqa-text) !important;
    -webkit-text-fill-color: var(--lcqa-text) !important;
}

div[data-baseweb="select"] svg {
    fill: var(--lcqa-text) !important;
}

ul[role="listbox"],
div[data-baseweb="popover"] ul {
    background-color: #FFFFFF !important;
}

li[role="option"] {
    background-color: #FFFFFF !important;
    color: var(--lcqa-text) !important;
}

li[role="option"] *,
li[role="option"] div {
    color: var(--lcqa-text) !important;
}

li[role="option"]:hover,
li[role="option"][aria-selected="true"] {
    background-color: var(--lcqa-cream) !important;
}

/* Slider and tooltips */
div[data-testid="stSliderThumbValue"],
div[data-testid="stSliderThumbValue"] *,
div[data-testid="stTickBarMin"],
div[data-testid="stTickBarMax"] {
    color: var(--lcqa-green-dark) !important;
}

div[data-testid="stTooltipContent"],
div[data-testid="stTooltipContent"] * {
    background-color: var(--lcqa-green-dark) !important;
    color: var(--lcqa-cream) !important;
}

/* ============================================================
   BUTTONS  (solid green by default, outline variants appended below)
   ============================================================ */
.stButton > button,
div[data-testid="stButton"] > button,
div[data-testid="stFormSubmitButton"] > button {
    background-color: var(--lcqa-green) !important;
    color: #FFFDF7 !important;
    border: 1px solid var(--lcqa-green) !important;
    border-radius: 10px !important;
    font-family: var(--lcqa-sans);
    font-weight: 600 !important;
    min-height: 2.75rem;
    padding: 0.45rem 1.2rem !important;
    transition: background-color 0.15s ease, border-color 0.15s ease;
}

.stButton > button p,
.stButton > button span,
div[data-testid="stButton"] > button p,
div[data-testid="stButton"] > button span,
div[data-testid="stFormSubmitButton"] > button p,
div[data-testid="stFormSubmitButton"] > button span {
    color: #FFFDF7 !important;
}

.stButton > button:hover,
div[data-testid="stButton"] > button:hover,
div[data-testid="stFormSubmitButton"] > button:hover {
    background-color: var(--lcqa-green-light) !important;
    border-color: var(--lcqa-green-light) !important;
}

.stButton > button:focus-visible,
div[data-testid="stFormSubmitButton"] > button:focus-visible,
button[data-baseweb="tab"]:focus-visible {
    outline: 3px solid var(--lcqa-gold) !important;
    outline-offset: 2px;
}

.stButton > button:disabled,
div[data-testid="stButton"] > button:disabled {
    opacity: 0.45 !important;
    cursor: not-allowed !important;
}

/* ============================================================
   CARDS: search form, tabs, expanders, uploader, metrics, alerts, code
   ============================================================ */
div[data-testid="stForm"] {
    background-color: var(--lcqa-surface) !important;
    border: 1px solid var(--lcqa-border) !important;
    border-radius: 14px !important;
    padding: 1.1rem 1.2rem !important;
    box-shadow: 0 2px 10px rgba(22, 34, 29, 0.05);
}

/* Tabs: the panel becomes the card */
div[data-baseweb="tab-list"] {
    background-color: transparent !important;
    gap: 0.25rem;
}

div[data-baseweb="tab-border"] {
    background-color: var(--lcqa-border) !important;
}

div[data-baseweb="tab-highlight"] {
    background-color: var(--lcqa-gold) !important;
    height: 3px !important;
}

button[data-baseweb="tab"] {
    background-color: transparent !important;
    font-weight: 600 !important;
}

button[data-baseweb="tab"] p {
    color: var(--lcqa-muted) !important;
    font-weight: 600;
}

button[data-baseweb="tab"][aria-selected="true"] p {
    color: var(--lcqa-green-dark) !important;
}

div[data-baseweb="tab-panel"],
div[role="tabpanel"] {
    background-color: var(--lcqa-surface) !important;
    border: 1px solid var(--lcqa-border);
    border-radius: 14px;
    padding: 1.25rem 1.4rem 1.4rem !important;
    margin-top: 0.75rem;
    box-shadow: 0 2px 10px rgba(22, 34, 29, 0.05);
}

/* A form inside a tab panel does not need a second card */
div[data-baseweb="tab-panel"] div[data-testid="stForm"],
div[role="tabpanel"] div[data-testid="stForm"] {
    border: none !important;
    box-shadow: none !important;
    padding: 0 !important;
    background-color: transparent !important;
}

/* Expanders */
div[data-testid="stExpander"] {
    background-color: var(--lcqa-surface) !important;
    border: 1px solid var(--lcqa-border) !important;
    border-radius: 10px !important;
}

div[data-testid="stExpander"] details,
div[data-testid="stExpander"] summary {
    background-color: transparent !important;
}

div[data-testid="stExpander"] summary,
div[data-testid="stExpander"] summary * {
    color: var(--lcqa-green-dark) !important;
    font-weight: 600;
}

div[data-testid="stExpander"] summary svg {
    fill: var(--lcqa-green-dark) !important;
}

/* File uploader */
section[data-testid="stFileUploaderDropzone"] {
    background-color: #FFFDF7 !important;
    border: 1.5px dashed var(--lcqa-border-strong) !important;
    border-radius: 12px !important;
}

section[data-testid="stFileUploaderDropzone"] *,
div[data-testid="stFileUploaderFile"] * {
    color: var(--lcqa-text) !important;
}

section[data-testid="stFileUploaderDropzone"] button {
    background-color: #FFFFFF !important;
    border: 1.5px solid var(--lcqa-border-strong) !important;
    border-radius: 8px !important;
}

section[data-testid="stFileUploaderDropzone"] button,
section[data-testid="stFileUploaderDropzone"] button * {
    color: var(--lcqa-green-dark) !important;
}

/* Metrics (also used by the results statistics) */
div[data-testid="stMetric"] {
    background-color: var(--lcqa-surface) !important;
    border: 1px solid var(--lcqa-border) !important;
    border-left: 4px solid var(--lcqa-gold) !important;
    border-radius: 10px !important;
    padding: 0.65rem 0.9rem !important;
}

div[data-testid="stMetricLabel"],
div[data-testid="stMetricLabel"] *,
div[data-testid="stMetricValue"],
div[data-testid="stMetricValue"] * {
    color: var(--lcqa-text) !important;
}

div[data-testid="stMetricValue"] * {
    font-family: var(--lcqa-serif);
    font-weight: 600;
}

/* Alerts: white card, coloured edge by type */
div[data-testid="stAlert"] {
    background-color: #FFFFFF !important;
    border: 1px solid var(--lcqa-border) !important;
    border-left: 4px solid var(--lcqa-gold) !important;
    border-radius: 10px !important;
}

div[data-testid="stAlert"] > div,
div[data-testid="stAlert"] [data-baseweb="notification"] {
    background-color: transparent !important;
}

div[data-testid="stAlert"],
div[data-testid="stAlert"] * {
    color: var(--lcqa-text) !important;
}

div[data-testid="stAlert"]:has([data-testid="stAlertContentSuccess"]) {
    border-left-color: var(--lcqa-green-light) !important;
    background-color: #EEF5F0 !important;
}

div[data-testid="stAlert"]:has([data-testid="stAlertContentWarning"]) {
    border-left-color: #B7791F !important;
    background-color: #FBF3E0 !important;
}

div[data-testid="stAlert"]:has([data-testid="stAlertContentError"]) {
    border-left-color: #B3261E !important;
    background-color: #FBEDEC !important;
}

/* Code block (JSON schema example) */
div[data-testid="stCode"],
div[data-testid="stCode"] pre,
div[data-testid="stCode"] code {
    background-color: #F6F1E4 !important;
    color: var(--lcqa-text) !important;
    border-radius: 8px;
}

div[data-testid="stCode"] span {
    color: inherit !important;
    text-shadow: none !important;
}

/* ============================================================
   RESULTS  (restyles the classes written by results.py)
   ============================================================ */
.stApp .lcqa-results-heading {
    font-family: var(--lcqa-serif);
    font-size: 1.2rem;
    font-weight: 600;
    color: var(--lcqa-green-dark) !important;
    margin: 1rem 0 0.6rem 0;
}

.stApp .lcqa-result-head {
    gap: 0.9rem;
}

.stApp .lcqa-rank {
    background-color: var(--lcqa-green);
    color: var(--lcqa-cream) !important;
    font-size: 0.85rem;
    font-weight: 600;
    padding: 0.18rem 0.75rem;
}

.stApp .lcqa-score {
    color: var(--lcqa-green-dark) !important;
    font-size: 0.9rem;
    font-weight: 600;
}

.stApp .lcqa-doc-id {
    color: var(--lcqa-muted) !important;
    opacity: 1;
    margin-left: auto;
}

.stApp .lcqa-score-track {
    background-color: rgba(201, 162, 39, 0.22);
}

.stApp .lcqa-label {
    text-transform: none;
    letter-spacing: 0;
    font-size: 0.82rem;
    font-weight: 600;
    color: var(--lcqa-green-light) !important;
    opacity: 1;
    margin: 1rem 0 0.25rem 0;
}

.stApp .lcqa-question {
    font-family: var(--lcqa-serif);
    font-size: 1.3rem;
    font-weight: 600;
    line-height: 1.35;
    color: var(--lcqa-green-dark) !important;
}

.stApp .lcqa-text {
    font-size: 0.98rem;
    line-height: 1.7;
    color: var(--lcqa-text) !important;
}

.stApp .lcqa-snippet {
    background-color: var(--lcqa-cream);
    border-left: 3px solid var(--lcqa-gold);
    border-radius: 0 8px 8px 0;
    padding: 0.7rem 0.9rem;
    font-size: 0.95rem;
    color: var(--lcqa-text) !important;
}

.stApp .lcqa-hit {
    background-color: var(--lcqa-gold-soft);
    box-shadow: inset 0 -2px 0 var(--lcqa-gold);
    color: var(--lcqa-text) !important;
    padding: 0 0.12rem;
    border-radius: 2px;
}

.stApp .lcqa-page-info {
    color: var(--lcqa-muted) !important;
    font-weight: 600;
}

/* ============================================================
   MOBILE
   ============================================================ */
@media (max-width: 640px) {
    .lcqa-header { padding: 1.5rem 1.25rem; }
    .stApp .lcqa-header .lcqa-title { font-size: 1.9rem !important; }
    .stApp [data-testid="stMainBlockContainer"],
    .stApp .block-container { padding-top: 1rem; }
}
"""


def apply_styles():
    """Applies the Emerald-Cream-Gold theme with forced high-contrast colours."""
    st.markdown(
        f"<style>{_BASE_CSS}\n{_SECONDARY_CSS}</style>",
        unsafe_allow_html=True,
    )
