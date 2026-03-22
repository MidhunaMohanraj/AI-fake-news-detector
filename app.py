"""
app.py — Fake News Detector Streamlit UI
Run:  streamlit run app.py
(Train the model first with:  python train.py)
"""
        
import os
import pickle
import re
import streamlit as st
import numpy as np
import plotly.graph_objects as go
 
# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="AI Fake News Detector",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── CSS ────────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
  @import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;600&family=Inter:wght@400;600;700&display=swap');

  html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
  .main { background: #07080f; }

  .hero {
    background: linear-gradient(135deg, #0a0f1e 0%, #07080f 60%, #0f0a00 100%);
    border: 1px solid #1e2030;
    border-radius: 16px;
    padding: 40px;
    text-align: center;
    margin-bottom: 28px;
  }
  .hero h1 { font-size: 44px; font-weight: 700; color: #fff; margin: 0 0 8px; }
  .hero p  { color: #64748b; font-size: 16px; margin: 0; }

  .verdict-real {
    background: linear-gradient(135deg, #052010, #031a0c);
    border: 2px solid #16a34a;
    border-radius: 14px;
    padding: 28px 32px;
    text-align: center;
    margin: 20px 0;
  }
  .verdict-fake {
    background: linear-gradient(135deg, #1a0505, #150303);
    border: 2px solid #dc2626;
    border-radius: 14px;
    padding: 28px 32px;
    text-align: center;
    margin: 20px 0;
  }
  .verdict-uncertain {
    background: linear-gradient(135deg, #1a1200, #100d00);
    border: 2px solid #d97706;
    border-radius: 14px;
    padding: 28px 32px;
    text-align: center;
    margin: 20px 0;
  }

  .verdict-label  { font-size: 42px; font-weight: 700; letter-spacing: -1px; margin-bottom: 6px; }
  .verdict-sublbl { font-size: 14px; color: #94a3b8; }

  .info-card {
    background: #0c0d18;
    border: 1px solid #1e2030;
    border-radius: 10px;
    padding: 20px 22px;
    margin-bottom: 14px;
  }
  .info-title { font-size: 11px; font-weight: 700; letter-spacing: 3px;
                text-transform: uppercase; color: #475569; margin-bottom: 10px; }

  .signal-good { color: #4ade80; font-size: 13px; margin: 4px 0; }
  .signal-bad  { color: #f87171; font-size: 13px; margin: 4px 0; }
  .signal-warn { color: #fbbf24; font-size: 13px; margin: 4px 0; }

  .example-chip {
    display: inline-block;
    background: #0f1020;
    border: 1px solid #2a2d4a;
    color: #94a3b8;
    padding: 6px 14px;
    border-radius: 20px;
    font-size: 12px;
    margin: 4px;
    cursor: pointer;
  }

  div.stButton > button {
    background: linear-gradient(135deg, #1d4ed8, #3b82f6);
    color: white;
    font-weight: 700;
    border: none;
    border-radius: 10px;
    padding: 13px 28px;
    font-size: 15px;
    width: 100%;
  }
  div.stButton > button:hover { opacity: 0.85; }

  .stTextArea textarea {
    background: #0c0d18 !important;
    border-color: #1e2030 !important;
    color: #e2e8f0 !important;
    font-family: 'Inter', sans-serif !important;
    font-size: 14px !important;
  }
</style>
""", unsafe_allow_html=True)

# ── Load model ─────────────────────────────────────────────────────────────────
@st.cache_resource
def load_model():
    if not os.path.exists("model.pkl"):
        return None, None
    with open("model.pkl", "rb") as f:
        data = pickle.load(f)
    return data["pipeline"], data.get("accuracy", None)

pipeline, model_accuracy = load_model()

# ── Linguistic signal analyser (no ML needed) ─────────────────────────────────
def analyse_signals(text: str) -> dict:
    t = text.lower()

    clickbait_words = [
        "shocking", "unbelievable", "you won't believe", "breaking", "exclusive",
        "secret", "exposed", "bombshell", "must see", "urgent", "alert",
        "they don't want you to know", "wake up", "share before deleted",
    ]
    credibility_words = [
        "according to", "researchers", "study", "published", "reported",
        "spokesperson", "confirmed", "percent", "data", "source",
    ]
    caps_ratio = sum(1 for c in text if c.isupper()) / max(len(text), 1)
    exclaim    = text.count("!")
    question   = text.count("?")
    word_count = len(text.split())
    found_click  = [w for w in clickbait_words  if w in t]
    found_cred   = [w for w in credibility_words if w in t]
    has_numbers  = bool(re.search(r'\b\d+\.?\d*\s*(%|percent|million|billion|thousand)\b', t))
    has_quotes   = bool(re.search(r'["\'"].{5,}["\'"]', text))

    return {
        "clickbait_words": found_click,
        "credibility_words": found_cred,
        "caps_ratio": caps_ratio,
        "exclamations": exclaim,
        "questions": question,
        "word_count": word_count,
        "has_numbers": has_numbers,
        "has_quotes": has_quotes,
    }

def signals_to_html(sig: dict) -> str:
    lines = []
    if sig["clickbait_words"]:
        words = ", ".join(sig["clickbait_words"][:4])
        lines.append(f'<p class="signal-bad">⚠️ Clickbait language detected: <em>{words}</em></p>')
    else:
        lines.append('<p class="signal-good">✅ No clickbait language found</p>')

    if sig["credibility_words"]:
        words = ", ".join(sig["credibility_words"][:4])
        lines.append(f'<p class="signal-good">✅ Credibility markers present: <em>{words}</em></p>')
    else:
        lines.append('<p class="signal-bad">⚠️ No credibility markers (sources, data, quotes)</p>')

    if sig["caps_ratio"] > 0.08:
        lines.append(f'<p class="signal-bad">⚠️ Excessive CAPS usage ({sig["caps_ratio"]*100:.0f}%)</p>')
    else:
        lines.append('<p class="signal-good">✅ Normal capitalisation</p>')

    if sig["exclamations"] > 2:
        lines.append(f'<p class="signal-bad">⚠️ High exclamation mark usage ({sig["exclamations"]})</p>')
    else:
        lines.append('<p class="signal-good">✅ Normal punctuation</p>')

    if sig["has_numbers"]:
        lines.append('<p class="signal-good">✅ Contains statistics/numbers</p>')
    else:
        lines.append('<p class="signal-warn">⚡ No specific statistics found</p>')

    if sig["has_quotes"]:
        lines.append('<p class="signal-good">✅ Contains quoted sources</p>')
    else:
        lines.append('<p class="signal-warn">⚡ No quoted sources found</p>')

    if sig["word_count"] < 30:
        lines.append(f'<p class="signal-warn">⚡ Very short text ({sig["word_count"]} words) — low confidence prediction</p>')

    return "\n".join(lines)

# ── Confidence gauge chart ─────────────────────────────────────────────────────
def gauge_chart(prob_real: float):
    color = "#16a34a" if prob_real >= 0.65 else ("#dc2626" if prob_real <= 0.35 else "#d97706")
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=round(prob_real * 100, 1),
        number={"suffix": "%", "font": {"size": 36, "color": "#e2e8f0"}},
        gauge={
            "axis": {"range": [0, 100], "tickcolor": "#334155",
                     "tickfont": {"color": "#64748b", "size": 11}},
            "bar":  {"color": color},
            "bgcolor": "#0c0d18",
            "borderwidth": 0,
            "steps": [
                {"range": [0,  35], "color": "#1a0505"},
                {"range": [35, 65], "color": "#1a1200"},
                {"range": [65, 100],"color": "#052010"},
            ],
            "threshold": {
                "line": {"color": "#94a3b8", "width": 2},
                "thickness": 0.75,
                "value": 50,
            },
        },
        title={"text": "Credibility Score", "font": {"color": "#64748b", "size": 13}},
    ))
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font_color="#e2e8f0",
        height=240,
        margin=dict(t=30, b=10, l=20, r=20),
    )
    return fig

# ── Sidebar ────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🔍 Fake News Detector")
    st.markdown("---")

    if model_accuracy:
        st.markdown("### 🤖 Model Status")
        st.success(f"✅ Model loaded\nAccuracy: **{model_accuracy*100:.1f}%**")
    else:
        st.error("⚠️ Model not found!\nRun `python train.py` first.")

    st.markdown("---")
    st.markdown("### 📖 How to Use")
    st.markdown("""
1. Paste a **headline + article text** in the box
2. Click **Analyse**
3. See the verdict + confidence score + linguistic signals
    """)

    st.markdown("---")
    st.markdown("### ⚠️ Limitations")
    st.markdown("""
- Trained on English news only
- Works best on political/world news
- Always verify with trusted sources
- ML models can be wrong — use as a **tool**, not a judge
    """)

    st.markdown("---")
    st.markdown("### 🔗 Verify With")
    st.markdown("""
- [Snopes](https://snopes.com)
- [FactCheck.org](https://factcheck.org)
- [AFP Fact Check](https://factcheck.afp.com)
- [Reuters Fact Check](https://reuters.com/fact-check)
    """)

# ── Main UI ────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="hero">
  <h1>🔍 AI Fake News Detector</h1>
  <p>Paste any news article or headline — the AI classifies it as Real or Fake with a confidence score</p>
</div>
""", unsafe_allow_html=True)

# ── Example headlines ──────────────────────────────────────────────────────────
EXAMPLES = {
    "📰 Real — Climate report": (
        "Scientists warn of accelerating climate change as global temperatures rise\n\n"
        "According to a new report published by the Intergovernmental Panel on Climate Change, "
        "global temperatures have risen by 1.1 degrees Celsius since pre-industrial times. "
        "Researchers from 195 countries confirmed that human activities are the primary driver. "
        "The data, drawn from over 14,000 peer-reviewed studies, shows a 40 percent increase "
        "in CO2 emissions over the past decade. A UN spokesperson said immediate action is required."
    ),
    "🚨 Fake — Health hoax": (
        "DOCTORS DON'T WANT YOU TO KNOW THIS!! Secret cure they've been hiding from the public\n\n"
        "SHOCKING new discovery proves that drinking lemon water every morning CURES cancer!! "
        "Big Pharma has been suppressing this information for decades! Wake up people! "
        "Share this before it gets deleted!! You won't believe what they've been hiding from us! "
        "Unbelievable bombshell exposed! Must see urgent alert!"
    ),
    "🏛️ Real — Politics": (
        "Senate passes bipartisan infrastructure bill after months of negotiations\n\n"
        "The United States Senate passed a $1.2 trillion infrastructure package on Tuesday "
        "with a bipartisan vote of 69 to 30. According to congressional reporters, the bill "
        "allocates $550 billion in new federal spending for roads, bridges, broadband and water systems. "
        "President Biden confirmed the signing ceremony will take place next week. "
        "Several Republican senators crossed party lines to support the legislation."
    ),
}

st.markdown("**Try an example:**")
cols = st.columns(len(EXAMPLES))
for i, (label, content) in enumerate(EXAMPLES.items()):
    with cols[i]:
        if st.button(label, key=f"ex_{i}"):
            st.session_state["input_text"] = content

# ── Text input ─────────────────────────────────────────────────────────────────
input_text = st.text_area(
    "📋 Paste article headline + body text here",
    value=st.session_state.get("input_text", ""),
    height=200,
    placeholder="Paste any news headline or full article text here...\n\nFor best results include both the headline and at least a few sentences of the article body.",
    label_visibility="visible",
)

analyse_clicked = st.button("🔍 Analyse Article")

# ── Results ────────────────────────────────────────────────────────────────────
if analyse_clicked:
    text = input_text.strip()

    if len(text) < 20:
        st.warning("⚠️ Please paste more text — at least a headline and a couple of sentences.")
    elif pipeline is None:
        st.error("❌ Model not loaded. Please run `python train.py` first to train the model.")
    else:
        with st.spinner("🧠 Analysing..."):
            prob        = pipeline.predict_proba([text])[0]
            prob_fake   = prob[0]
            prob_real   = prob[1]
            prediction  = "REAL" if prob_real >= 0.5 else "FAKE"
            confidence  = max(prob_real, prob_fake)
            signals     = analyse_signals(text)

        # Uncertain zone
        if 0.4 <= prob_real <= 0.6:
            verdict_class = "verdict-uncertain"
            emoji = "🤔"
            label = "UNCERTAIN"
            color = "#d97706"
            explanation = "The model is not confident either way. Verify with a trusted fact-checker."
        elif prediction == "REAL":
            verdict_class = "verdict-real"
            emoji = "✅"
            label = "LIKELY REAL"
            color = "#4ade80"
            explanation = "This article shows characteristics consistent with real news."
        else:
            verdict_class = "verdict-fake"
            emoji = "🚨"
            label = "LIKELY FAKE"
            color = "#f87171"
            explanation = "This article shows characteristics commonly found in misinformation."

        # Verdict box
        st.markdown(f"""
<div class="{verdict_class}">
  <div class="verdict-label" style="color:{color};">{emoji}  {label}</div>
  <div class="verdict-sublbl">{explanation}</div>
</div>
""", unsafe_allow_html=True)

        # Two column layout
        col_left, col_right = st.columns([1, 1])

        with col_left:
            # Gauge
            st.plotly_chart(gauge_chart(prob_real), use_container_width=True)

            # Score breakdown
            st.markdown('<div class="info-card">', unsafe_allow_html=True)
            st.markdown('<div class="info-title">◈ Confidence Breakdown</div>', unsafe_allow_html=True)

            bar_real = int(prob_real * 100)
            bar_fake = int(prob_fake * 100)
            st.markdown(f"""
<div style="margin: 8px 0;">
  <div style="display:flex;justify-content:space-between;font-size:13px;margin-bottom:4px;">
    <span style="color:#4ade80;">✅ Real</span>
    <span style="color:#4ade80;font-weight:700;">{bar_real}%</span>
  </div>
  <div style="background:#1e2030;border-radius:6px;height:10px;">
    <div style="background:#16a34a;width:{bar_real}%;height:10px;border-radius:6px;"></div>
  </div>
</div>
<div style="margin: 8px 0;">
  <div style="display:flex;justify-content:space-between;font-size:13px;margin-bottom:4px;">
    <span style="color:#f87171;">🚨 Fake</span>
    <span style="color:#f87171;font-weight:700;">{bar_fake}%</span>
  </div>
  <div style="background:#1e2030;border-radius:6px;height:10px;">
    <div style="background:#dc2626;width:{bar_fake}%;height:10px;border-radius:6px;"></div>
  </div>
</div>
""", unsafe_allow_html=True)
            st.markdown('</div>', unsafe_allow_html=True)

        with col_right:
            # Linguistic signals
            st.markdown('<div class="info-card">', unsafe_allow_html=True)
            st.markdown('<div class="info-title">◈ Linguistic Signal Analysis</div>', unsafe_allow_html=True)
            st.markdown(signals_to_html(signals), unsafe_allow_html=True)
            st.markdown('</div>', unsafe_allow_html=True)

            # Text stats
            st.markdown('<div class="info-card">', unsafe_allow_html=True)
            st.markdown('<div class="info-title">◈ Text Statistics</div>', unsafe_allow_html=True)
            st.markdown(f"""
<p style="color:#94a3b8;font-size:13px;margin:4px 0;">📝 Word count: <b style="color:#e2e8f0;">{signals['word_count']}</b></p>
<p style="color:#94a3b8;font-size:13px;margin:4px 0;">❗ Exclamation marks: <b style="color:#e2e8f0;">{signals['exclamations']}</b></p>
<p style="color:#94a3b8;font-size:13px;margin:4px 0;">🔠 CAPS ratio: <b style="color:#e2e8f0;">{signals['caps_ratio']*100:.1f}%</b></p>
<p style="color:#94a3b8;font-size:13px;margin:4px 0;">📊 Has statistics: <b style="color:#e2e8f0;">{'Yes' if signals['has_numbers'] else 'No'}</b></p>
<p style="color:#94a3b8;font-size:13px;margin:4px 0;">💬 Has quoted sources: <b style="color:#e2e8f0;">{'Yes' if signals['has_quotes'] else 'No'}</b></p>
""", unsafe_allow_html=True)
            st.markdown('</div>', unsafe_allow_html=True)

        # Disclaimer
        st.markdown("""
<div style="background:#0c0d18;border:1px solid #1e2030;border-radius:8px;padding:14px 18px;margin-top:16px;font-size:12px;color:#475569;">
  ⚠️ <b style="color:#64748b;">Disclaimer:</b> This tool is for educational purposes only. ML models are not perfect — 
  always verify news with trusted fact-checkers like <a href="https://snopes.com" style="color:#3b82f6;">Snopes</a>, 
  <a href="https://factcheck.org" style="color:#3b82f6;">FactCheck.org</a>, or 
  <a href="https://reuters.com/fact-check" style="color:#3b82f6;">Reuters Fact Check</a>.
</div>
""", unsafe_allow_html=True)

else:
    # Empty state
    st.markdown("""
<div style="text-align:center;padding:50px 20px;color:#334155;">
  <div style="font-size:64px;margin-bottom:16px;">🔍</div>
  <h3 style="color:#475569;">Paste a news article above and click Analyse</h3>
  <p style="font-size:14px;color:#334155;">Or try one of the example articles to see it in action</p>
</div>
""", unsafe_allow_html=True)
