# 🛡️ PhishGuard - AI Powered Phishing URL Detector

PhishGuard is an AI-powered phishing URL detection system built using Machine Learning and FastAPI with a modern React frontend.

It predicts whether a given URL is:

- ✅ Legitimate (1)
- 🚨 Phishing (0)

The system also provides explainability for predictions using feature-based importance.

---

## 🚀 Features

- 🔍 URL feature extraction
- 🤖 ML-based phishing detection
- 📊 Explainable predictions
- ⚡ FastAPI backend
- 🎨 Modern React UI
- 📈 High accuracy trained on custom dataset

---

## 🏗️ Project Structure

```
PhishGuard/
│
├── api/                 # FastAPI backend
│   ├── main.py
│   └── model/
│       ├── phishing_model.pkl
│       └── scaler.pkl
│
├── ui/                  # React frontend
│
├── train_model.py       # Training script
├── url_features.py      # Feature extraction logic
├── requirements.txt
└── README.md
```

---

## 🧠 Model Details

- Algorithm: Random Forest Classifier
- Labels:
  - 0 → Phishing
  - 1 → Legitimate
- Trained using custom URL feature dataset
- Includes feature-based explainability

---

## ⚙️ Backend Setup

```bash
cd api
pip install -r ../requirements.txt
uvicorn main:app --reload
```

Backend runs on:

```
http://127.0.0.1:8000
```

---

## 💻 Frontend Setup

```bash
cd ui
npm install
npm start
```

Frontend runs on:

```
http://localhost:3000
```

---

## 📡 API Endpoint

### POST `/predict`

Request:
```json
{
  "url": "https://example.com"
}
```

Response:
```json
{
  "prediction": 1,
  "label": "Legitimate",
  "confidence": 0.94,
  "explanation": {
    "feature_1": 0.23,
    "feature_2": -0.12
  }
}
```

---

## 🎯 Hackathon Objective

To build an intelligent, explainable phishing detection system that helps users identify malicious URLs in real time.

---

## 👨‍💻 Built With

- Python
- FastAPI
- Scikit-Learn
- React
- TailwindCSS

---

## 📌 Future Improvements

- Browser extension
- Live URL scanning
- Deep learning model integration
- Deployment on cloud

---

## 📄 License

This project is built for educational and hackathon purposes.