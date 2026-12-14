# Disease Prediction System

A machine learning web app that predicts whether a tumour is benign or malignant from measurements, built for learning and demonstration.

> **Disclaimer:** This project is for education only. Its predictions are **not a medical diagnosis** and must not be used for health decisions. Please consult a qualified doctor for any medical concern.

## Features
- Trains and compares two models: Logistic Regression and Random Forest
- Automatically picks the better model (about 94% test accuracy)
- Simple web page where you enter measurements and get a prediction with a confidence percentage

## Dataset
Breast Cancer Wisconsin (Diagnostic) - a public UCI dataset included with scikit-learn.

## Tech Stack
Python, Pandas, NumPy, scikit-learn, Streamlit

## How to run

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
python train_model.py
streamlit run app.py
```

The app opens at http://localhost:8501

## Project files
- `train_model.py` - loads the data, trains and compares the models, saves the best one
- `app.py` - Streamlit web interface
- `requirements.txt` - Python packages needed
