# ISED: Integrated Multi-Modal Stress Detection System

> **AI-Driven Emotional Changing Monitoring Framework**

A multimodal stress detection framework developed as a senior thesis project. ISED combines physiological signals and emotion-related text to classify stress as **Low, Medium, or High**, and serves the trained models through an interactive Streamlit app.

![ISED app](screenshots/app.png)

---

## Overview

ISED uses two complementary data sources:

- **WESAD**: physiological signals (ECG, EDA, EMG, respiration, temperature)
- **ISEAR**: emotion-related text used for behavioral analysis

Each source has its own machine learning pipeline. The predictions of all trained models are then combined into one final stress classification.

---

## Results

Both pipelines use an 80/20 stratified train-test split. Test sets contain 599 samples (WESAD) and 1,114 samples (ISEAR).

| Data source | Model | Accuracy | F1 (weighted) |
|---|---|---|---|
| WESAD | Logistic Regression | 0.920 | 0.921 |
| WESAD | SVM | 0.933 | 0.935 |
| WESAD | **Random Forest** | **0.988** | **0.988** |
| ISEAR | Logistic Regression | 0.920 | 0.920 |
| ISEAR | **SVM** | **0.942** | **0.942** |
| ISEAR | Random Forest | 0.902 | 0.902 |

The WESAD classes are imbalanced (Low 1,598, Medium 516, High 879 of 2,993 segments), so F1 is reported alongside accuracy. See [Limitations](#limitations) for how to read these scores.

---

## Machine Learning Pipeline

### WESAD: physiological signals

- Signals: ECG, EDA, EMG, respiration, and temperature
- For each signal, the **mean** and **standard deviation** are extracted, giving **10 statistical features** per segment
- Features are standardized with `StandardScaler`
- Models: Logistic Regression, SVM, Random Forest

### ISEAR: text classification

- Text is converted with **TF-IDF** (up to 5,000 features)
- Three ISEAR emotions are used and mapped to stress levels: **Joy = Low, Fear = Medium, Anger = High** (5,569 samples)
- Models: Logistic Regression, SVM, Random Forest

### Multimodal prediction

ISED combines the predictions of **six trained models** (three per data source). The final stress level is chosen by **majority vote**. If the vote is tied, the **WESAD Random Forest** prediction decides.

---

## Interactive Application

The trained models are served through a **Streamlit** app that lets you:

- Enter physiological signal features
- Enter emotion-related text
- Run multimodal inference
- View the final stress classification
- Inspect individual model predictions

---

## Tech Stack

| Area | Tools |
|---|---|
| Language | Python |
| Machine learning | scikit-learn (Logistic Regression, SVM, Random Forest) |
| Data processing | pandas, NumPy, StandardScaler, TF-IDF |
| Application | Streamlit |
| Model persistence | Joblib |
| Datasets | WESAD, ISEAR |

---

## Project Structure

```
├── app.py              Streamlit application
├── notebook.ipynb      Data processing, training, and evaluation
├── models/             Saved trained models
├── ISED/
│   ├── ISEAR/          eng_dataset.csv (text data)
│   └── WESAD/          Recordings for subjects S2 and S3
├── requirements.txt    Python dependencies
└── README.md
```

---

## Getting Started

1. **Clone the repository**
   ```bash
   git clone https://github.com/amalcaziiz/emotion-monitoring-ai.git
   cd emotion-monitoring-ai
   ```

2. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

3. **Run the app**
   ```bash
   streamlit run app.py
   ```

To retrain the models, open `notebook.ipynb` and run the cells in order.

---

## Limitations

- **Only two WESAD subjects.** The physiological data comes from two participants (S2 and S3), and the train-test split is random and stratified by label, so segments from the same person appear in both sets. The high WESAD scores (up to 98.8%) show that the models learn patterns within these two people, not that they generalize to new people. A fair test needs more subjects and leave-one-subject-out validation.
- **Independent datasets.** WESAD and ISEAR come from different people and are not paired. The multimodal vote shows how the two sources can be combined at prediction time, but the models were not trained together on matched signal-and-text data.
- **Proxy labels for the text data.** ISEAR labels emotions, not stress. Mapping Joy, Fear, and Anger to Low, Medium, and High is a simplifying assumption, and the text models are effectively emotion classifiers. Only three of ISEAR's seven emotions are used.
- **Simple features.** Only the mean and standard deviation of each signal are used. Richer features (heart rate variability, frequency features) could improve results.
- **Not a medical tool.** This is a research prototype and must not be used for diagnosis or health decisions.

---

## Project Context

**Senior Capstone / Thesis Project**

**Research focus:** multimodal machine learning, physiological signal analysis, natural language processing, and stress classification.

---

## Author

**Amal Bashir Abdi**
GitHub: [@amalcaziiz](https://github.com/amalcaziiz)
