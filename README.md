# 🔍 AI Fake News Detector

<div align="center">

![Banner](https://capsule-render.vercel.app/api?type=waving&color=gradient&customColorList=2,6,30&height=200&section=header&text=AI%20Fake%20News%20Detector&fontSize=44&fontColor=fff&animation=twinkling&fontAlignY=35&desc=ML-Powered%20Misinformation%20Detection%20%7C%20100%25%20Offline%20%7C%20No%20API%20Key&descAlignY=55&descSize=15)

<p>
  <img src="https://img.shields.io/badge/Python-3.9%2B-3776AB?style=for-the-badge&logo=python&logoColor=white"/>
  <img src="https://img.shields.io/badge/Streamlit-1.35-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white"/>
  <img src="https://img.shields.io/badge/Scikit--Learn-1.4-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white"/>
  <img src="https://img.shields.io/badge/Accuracy-~98%25-22C55E?style=for-the-badge"/>
  <img src="https://img.shields.io/badge/No%20API%20Key-100%25%20Offline-brightgreen?style=for-the-badge&logo=lock"/>
  <img src="https://img.shields.io/badge/License-MIT-blue?style=for-the-badge"/>
</p>

<p>
  <b>Paste any news article → Get an instant Real / Fake verdict with confidence score, linguistic signal analysis, and credibility breakdown.</b><br/>
  Trained on 44,000+ real articles. Runs 100% locally — no internet, no API key, no cost.
</p>

[Features](#-features) • [Demo](#-demo) • [Getting the Dataset](#-getting-the-dataset) • [Installation](#-installation) • [How It Works](#-how-it-works) • [FAQ](#-faq)

</div>

---

## 🌟 Why This Project?

Misinformation spreads faster than the truth — studies show fake news travels **6x faster** on social media than real news. This project builds a complete, end-to-end ML pipeline to fight that:

- 🧠 **Trains from scratch** on 44,000+ real/fake news articles
- 📊 **~98% accuracy** on the ISOT benchmark dataset
- 🔍 **Linguistic analysis** explains WHY something looks fake
- 🔒 **100% private** — your text never leaves your machine
- ⚡ **Zero API cost** — pure scikit-learn, runs on any laptop

---

## ✨ Features

| Feature | Description |
|---|---|
| 🤖 **ML Classifier** | TF-IDF + Logistic Regression trained on 44,000+ articles |
| 📊 **Confidence Gauge** | Visual credibility score from 0–100% |
| 🔍 **Linguistic Signals** | Detects clickbait words, CAPS abuse, missing sources, exclamation overuse |
| 📈 **Score Breakdown** | Side-by-side Real vs Fake probability bars |
| 🤔 **Uncertainty Zone** | Flags borderline cases instead of giving false confidence |
| 📋 **Text Statistics** | Word count, exclamation marks, CAPS ratio, quotes, statistics |
| 🧪 **3 Built-in Examples** | Try real and fake article examples instantly |
| 🔗 **Fact-Checker Links** | Direct links to Snopes, FactCheck.org, Reuters Fact Check |
| ⚠️ **Responsible Design** | Always includes disclaimer — tool assists, not replaces, judgment |

---

## 🖥️ Demo

```
╔══════════════════════════════════════════════════════════════════╗
║  🔍 AI Fake News Detector                                        ║
╠══════════════════════════════════════════════════════════════════╣
║                                                                  ║
║  Input: "SHOCKING!! Doctors DON'T WANT YOU TO KNOW about        ║
║  this secret cure they've been hiding!! Share before deleted!"  ║
║                                                                  ║
║  ┌──────────────────────────────────────────────────────────┐   ║
║  │  🚨  LIKELY FAKE                                         │   ║
║  │  This article shows characteristics of misinformation    │   ║
║  └──────────────────────────────────────────────────────────┘   ║
║                                                                  ║
║  [Credibility Gauge: 8%] ████░░░░░░░░░░░░░░░░░░░░░░░░░         ║
║                                                                  ║
║  Linguistic Signals:                                             ║
║  ⚠️  Clickbait language: "shocking", "secret", "exposed"        ║
║  ⚠️  No credibility markers found                               ║
║  ⚠️  Excessive CAPS usage (14%)                                 ║
║  ⚠️  High exclamation mark count (4)                            ║
║  ⚡  No statistics found                                         ║
║  ⚡  No quoted sources                                           ║
╚══════════════════════════════════════════════════════════════════╝
```

---

## 📦 Getting the Dataset

This project uses the **ISOT Fake News Dataset** — 44,898 articles from Reuters (real) and unreliable sources (fake).

### Step 1 — Download
1. Go to: [kaggle.com/datasets/clmentbisaillon/fake-and-real-news-dataset](https://www.kaggle.com/datasets/clmentbisaillon/fake-and-real-news-dataset)
2. Click **Download** (requires a free Kaggle account)
3. Extract the ZIP — you'll get `True.csv` and `Fake.csv`

### Step 2 — Place in project
```
ai-fake-news-detector/
└── data/
    ├── True.csv    ← place here
    └── Fake.csv    ← place here
```

> **Note:** The `data/` folder is in `.gitignore` — your dataset won't be committed to GitHub (it's 57MB and not yours to redistribute).

---

## 🚀 Installation

### Step 1 — Clone
```bash
git clone https://github.com/YOUR_USERNAME/ai-fake-news-detector.git
cd ai-fake-news-detector
```

### Step 2 — Virtual environment
```bash
# Windows
python -m venv venv
venv\Scripts\activate

# macOS / Linux
python3 -m venv venv
source venv/bin/activate
```

### Step 3 — Install dependencies
```bash
pip install -r requirements.txt
```

### Step 4 — Train the model *(one-time setup)*
```bash
python train.py
```

This will:
- Load and clean 44,000+ articles
- Train a TF-IDF + Logistic Regression pipeline
- Print accuracy and confusion matrix
- Save the trained model as `model.pkl`

Expected output:
```
📂  Loading dataset...
    Real articles : 21,417
    Fake articles : 23,481
    Total         : 44,898

🏋️  Training model (TF-IDF + Logistic Regression)...

✅  Accuracy: 98.67%
💾  Model saved → model.pkl  (89.3 MB)

🚀  Done! Now run:  streamlit run app.py
```

### Step 5 — Launch the app
```bash
streamlit run app.py
```

Opens at **http://localhost:8501** 🎉

---

## 🧠 How It Works

```
┌─────────────────────────────────────────────────────────────┐
│  44,898 Articles (ISOT Dataset)                             │
│  True.csv (Reuters) + Fake.csv (unreliable sources)         │
└────────────────────────┬────────────────────────────────────┘
                         │
                         ▼
┌─────────────────────────────────────────────────────────────┐
│  Preprocessing (train.py)                                   │
│  • Combine title + article text                             │
│  • Label: Real=1, Fake=0                                    │
│  • 80/20 train-test split (stratified)                      │
└────────────────────────┬────────────────────────────────────┘
                         │
                         ▼
┌─────────────────────────────────────────────────────────────┐
│  TF-IDF Vectoriser                                          │
│  • 100,000 features (unigrams + bigrams)                    │
│  • Sublinear TF scaling                                     │
│  • Min document frequency: 2                                │
└────────────────────────┬────────────────────────────────────┘
                         │
                         ▼
┌─────────────────────────────────────────────────────────────┐
│  Logistic Regression Classifier                             │
│  • L2 regularisation (C=1.0)                               │
│  • LBFGS solver                                             │
│  • Outputs probability for Real + Fake                      │
└────────────────────────┬────────────────────────────────────┘
                         │
                         ▼
┌─────────────────────────────────────────────────────────────┐
│  Streamlit App (app.py)                                     │
│  • Load model.pkl                                           │
│  • User pastes article text                                 │
│  • predict_proba() → confidence scores                      │
│  • Parallel linguistic signal analysis (rule-based)         │
│  • Render verdict + gauge + signals + stats                 │
└─────────────────────────────────────────────────────────────┘
```

### Why TF-IDF + Logistic Regression?

| Approach | Accuracy | Speed | Explainability |
|---|---|---|---|
| TF-IDF + Logistic Regression | ~98% | ⚡ Instant | ✅ High |
| BERT / Transformers | ~99% | 🐢 Slow (GPU needed) | ❌ Black box |
| LSTM / RNN | ~97% | 🐢 Slow | ❌ Black box |

For a local, CPU-only app, TF-IDF + LR gives the best speed/accuracy/explainability tradeoff.

---

## 📁 Project Structure

```
ai-fake-news-detector/
│
├── app.py              # 🖥️  Streamlit web app
├── train.py            # 🏋️  Model training script
├── requirements.txt    # 📦  Python dependencies
├── .gitignore          # 🚫  Excluded files (data/, model.pkl)
├── LICENSE             # 📄  MIT License
├── README.md           # 📖  You are here
│
├── data/               # 📁  Place dataset here (not committed)
│   ├── True.csv
│   └── Fake.csv
│
└── model.pkl           # 🤖  Trained model (generated after train.py)
```

---

## 🛠️ Tech Stack

| Technology | Version | Purpose |
|---|---|---|
| [Python](https://python.org) | 3.9+ | Core language |
| [Scikit-learn](https://scikit-learn.org) | 1.4 | TF-IDF vectoriser + Logistic Regression |
| [Streamlit](https://streamlit.io) | 1.35 | Web UI |
| [Pandas](https://pandas.pydata.org) | 2.2 | Data loading & manipulation |
| [NumPy](https://numpy.org) | 1.26 | Numerical operations |
| [Plotly](https://plotly.com) | 5.22 | Confidence gauge chart |

---

## 🤔 FAQ

**Q: Why ~98% accuracy?**
> The ISOT dataset has very distinctive language patterns between Reuters (real) and the fake sources. Real-world accuracy on diverse, modern articles will be lower — treat it as an assistive tool, not a judge.

**Q: Does it work on non-political news?**
> It's trained primarily on political and world news. It may be less accurate on sports, entertainment, or highly technical articles.

**Q: Can I use a different dataset?**
> Yes! Any CSV with a text column and a label column works. Modify the column names in `train.py`.

**Q: Why not use BERT or GPT?**
> BERT would need a GPU and 10x the setup complexity for ~1% more accuracy. This project prioritises accessibility — it runs on any laptop.

**Q: Is `model.pkl` safe to commit to GitHub?**
> It's 80–100MB, so it would slow down your repo. It's in `.gitignore` by default. Users re-train it themselves.

---

## 🗺️ Roadmap

- [ ] 🌐 URL input — paste a news URL and auto-scrape the article
- [ ] 📊 SHAP values — visualise which words drove the prediction
- [ ] 🧪 A/B compare two articles side by side
- [ ] 🌍 Multilingual support (Hindi, Spanish, French)
- [ ] 🔄 BERT fine-tuned version for higher accuracy
- [ ] 📱 Deploy as a browser extension
- [ ] 📤 Export analysis as PDF report

---

## 🤝 Contributing

1. Fork this repo
2. Create a branch: `git checkout -b feature/your-idea`
3. Commit: `git commit -m 'feat: your feature'`
4. Push & open a Pull Request

---

## 📄 License

MIT License — see [LICENSE](LICENSE) for details.

---

## 🙏 Acknowledgements

- [ISOT Fake News Dataset](https://www.kaggle.com/datasets/clmentbisaillon/fake-and-real-news-dataset) — University of Victoria
- [Scikit-learn](https://scikit-learn.org) — the ML backbone
- [Streamlit](https://streamlit.io) — for making Python apps effortless

---

<div align="center">

**⭐ Found this useful? Star the repo — it really helps!**

Made with ❤️ and Python

![Footer](https://capsule-render.vercel.app/api?type=waving&color=gradient&customColorList=2,6,30&height=100&section=footer)

</div>
