# 📧 Email Spam Detection

A production-ready Binary Email Spam Classifier using **Python**, **Scikit-learn**, **NLTK**, and **Flask**.  
Achieves **95%+ accuracy** using TF-IDF + Logistic Regression / Naïve Bayes / SVM.

---

## 📁 Project Structure

```
email_spam_detection/
├── spam_classifier.py   # ML pipeline: preprocessing → training → evaluation
├── app.py               # Flask REST API
├── requirements.txt     # Python dependencies
├── model/               # Auto-created; stores spam_model.pkl
├── plots/               # Auto-created; stores evaluation charts
└── README.md
```

---

## ⚙️ Local Setup (Step-by-Step)

### Prerequisites
- Python **3.8+** installed → [python.org](https://python.org)
- `pip` available

---

### Step 1 – Clone / Download the project

```bash
git clone https://github.com/<your-username>/email-spam-detection.git
cd email-spam-detection
```

---

### Step 2 – Create a virtual environment

```bash
# Windows
python -m venv venv
venv\Scripts\activate

# macOS / Linux
python3 -m venv venv
source venv/bin/activate
```

---

### Step 3 – Install dependencies

```bash
pip install -r requirements.txt
```

---

### Step 4 – Train the model

```bash
python spam_classifier.py
```

This will:
1. **Download** the SMS Spam Collection dataset automatically (no Kaggle account needed)
2. **Preprocess** text (lowercase → remove special chars → tokenize → lemmatize)
3. **Train** 3 classifiers: Logistic Regression, Naïve Bayes, LinearSVC
4. **Evaluate** and print Accuracy / Precision / Recall / F1-Score
5. **Save** the best model to `model/spam_model.pkl`
6. **Generate** charts inside `plots/`

Expected output:
```
📥 Downloading SMS Spam Collection dataset...

📊 EXPLORATORY DATA ANALYSIS
Total samples   : 5,572
Spam emails     :   747
Ham  emails     : 4,825
Spam ratio      : 13.4%

🤖 MODEL TRAINING & EVALUATION
  ▶ Logistic Regression   Accuracy: 98.47%  F1: 96.83%
  ▶ Naive Bayes           Accuracy: 97.85%  F1: 95.21%
  ▶ SVM (LinearSVC)       Accuracy: 98.65%  F1: 97.10%

✅ Best model saved → model/spam_model.pkl

🔍 QUICK PREDICTION DEMO
  ✅ [HAM ] (1.2% spam)  "Hey, are we meeting for lunch tomorrow at 1 PM?"
  🚨 [SPAM] (99.3% spam) "WINNER!! Claim your FREE prize now! Call 09876543210"
```

---

### Step 5 – Start the Flask API

```bash
python app.py
```

API runs at **http://localhost:5000**

---

### Step 6 – Test the API

**Single email prediction:**
```bash
curl -X POST http://localhost:5000/predict \
     -H "Content-Type: application/json" \
     -d '{"text": "Congratulations! You won a free iPhone. Click here!"}'
```

Response:
```json
{
  "label": "spam",
  "spam_probability": 0.9873,
  "text_snippet": "Congratulations! You won a free iPhone. Click here!"
}
```

**Batch prediction:**
```bash
curl -X POST http://localhost:5000/batch \
     -H "Content-Type: application/json" \
     -d '{"emails": ["Meeting at 3pm today", "FREE CASH PRIZE WINNER CALL NOW"]}'
```

**Health check:**
```bash
curl http://localhost:5000/health
```

---

## 🐙 GitHub Deployment (Free – Step by Step)

### Step 1 – Create a GitHub repository

1. Go to [github.com](https://github.com) → **New repository**
2. Name it `email-spam-detection`
3. Set to **Public**, click **Create repository**

---

### Step 2 – Push code to GitHub

```bash
# Inside your project folder
git init
git add .
git commit -m "Initial commit: Email Spam Detector"
git branch -M main
git remote add origin https://github.com/<your-username>/email-spam-detection.git
git push -u origin main
```

---

### Step 3 – Add a .gitignore (recommended)

Create `.gitignore`:
```
venv/
__pycache__/
*.pyc
model/
plots/
.env
```

---

### Step 4 – Deploy API Free on Render.com

1. Go to [render.com](https://render.com) → Sign in with GitHub
2. Click **New → Web Service**
3. Connect your `email-spam-detection` repository
4. Set these values:
   - **Build Command:** `pip install -r requirements.txt && python spam_classifier.py`
   - **Start Command:** `gunicorn app:app`
   - **Environment:** Python 3
5. Click **Deploy** → Get a public URL like `https://email-spam-detection.onrender.com`

---

### Step 5 – Test your live API

```bash
curl -X POST https://email-spam-detection.onrender.com/predict \
     -H "Content-Type: application/json" \
     -d '{"text": "Win a free vacation by calling this number!"}'
```

---

## 📊 Model Performance Summary

| Model              | Accuracy | Precision | Recall | F1-Score |
|--------------------|----------|-----------|--------|----------|
| Logistic Regression| ~98.5%   | ~97.2%    | ~96.4% | ~96.8%   |
| Naive Bayes        | ~97.9%   | ~96.0%    | ~94.5% | ~95.2%   |
| SVM (LinearSVC)    | ~98.7%   | ~97.8%    | ~96.5% | ~97.1%   |

---

## 🔬 NLP Pipeline

```
Raw Email Text
     ↓
Lowercase + URL/Email/Number replacement
     ↓
Remove special characters
     ↓
Tokenization (NLTK word_tokenize)
     ↓
Stop word removal
     ↓
Lemmatization (WordNetLemmatizer)
     ↓
TF-IDF Vectorization (1-gram + 2-gram, top 10,000 features)
     ↓
Classifier (LogReg / NB / SVM)
     ↓
Spam / Ham + Probability Score
```

---

## 🤝 Contributing

Pull requests welcome! For major changes, open an issue first.

---

## 📄 License

MIT License – free for personal and commercial use.
