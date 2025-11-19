# 💳 Credit Card Fraud Detection (Machine Learning)

This project detects fraudulent credit card transactions using Machine Learning with special techniques for handling **highly imbalanced datasets**.  
The main goal is to maximize **Recall for the fraud class**, while maintaining a high **PR-AUC** score.

---

## 🚀 Project Highlights

✔️ **Imbalanced-learn Pipeline** → (Imputer → SMOTE → Random Forest)  
✔️ **Stratified Train-Test Split** → preserves class ratio  
✔️ **Cross-Validation using PR-AUC** → better for imbalanced data  
✔️ **Complete Evaluation Metrics** → Recall, F1, ROC-AUC, PR-AUC  
✔️ **Precision–Recall Curve Visualization**  
✔️ **Saved ML Pipeline using Joblib**  
✔️ **Clean, Reproducible Code**  
✔️ **Ready for Deployment**

---

## 📂 Project Structure

```
credit-card-fraud-detection/
│
├── src/
│   └── credit_card_fraud_improved.py        # Main ML pipeline code
│
├── notebooks/
│   └── credit_card_fraud.ipynb              # EDA + modelling notebook (optional)
│
├── models/
│   └── fraud_pipeline_smote_rf.joblib        # Saved model (optional)
│
├── requirements.txt
└── README.md
```

---

## 📊 Dataset

- **Source:** Kaggle — Credit Card Fraud Detection Dataset  
- **Samples:** 284,807 transactions  
- **Fraud cases:** only **492** (~0.17%)  
- **Features:** 30 anonymized PCA features + `Amount` + `Class`

> Due to extreme imbalance, traditional accuracy is **misleading** → this project focuses on Recall and PR-AUC.

---

## 🧠 Machine Learning Approach

### 1️⃣ Data Splitting  
- Stratified train-test split (80/20)  
- Prevents losing rare fraud examples in test set

---

### 2️⃣ Pipeline (No Data Leakage)

```
SimpleImputer → SMOTE → RandomForestClassifier
```

✔ SMOTE is applied **only on training data**  
✔ No leakage into test set  
✔ Clean, production-ready pipeline

---

### 3️⃣ Cross-Validation

- 5-Fold Stratified CV  
- Scoring metric: **average_precision** (PR-AUC)

This metric is the **best** for fraud detection.

---

### 4️⃣ Model Evaluation (Test Set)

You can update values based on your run:

| Metric | Score |
|--------|--------|
| Accuracy | ~0.99 |
| Precision | ~0.90–1.00 |
| **Recall (Fraud Class)** | **High due to SMOTE** |
| F1-Score | High |
| ROC-AUC | 0.99+ |
| **PR-AUC** | **0.99+** |

---

## 📈 Visualizations

- Class distribution plot  
- Correlation heatmap  
- Precision–Recall curve  
- (Optional) ROC curve  
- (Optional) Feature importance plot  

---

## ▶️ How to Run the Project

### Install dependencies:
```
pip install -r requirements.txt
```

### Run the training/evaluation script:
```
python src/credit_card_fraud_improved.py
```

### Load the saved model:
```python
import joblib
model = joblib.load("models/fraud_pipeline_smote_rf.joblib")
```

---

## 🛠 Technologies Used

- Python  
- Pandas, NumPy  
- Matplotlib, Seaborn  
- Scikit-learn  
- Imbalanced-Learn (SMOTE)  
- Joblib  

---

## 📌 Future Improvements

- Hyperparameter tuning (RandomizedSearchCV)  
- Try XGBoost / LightGBM for better recall  
- Deploy model with Streamlit  
- Add threshold tuning (fraud detection depends on cost of false negatives)  

---

## 🤝 Contributing
Pull requests are welcome. For major changes, please open an issue first to discuss.

---

## 📜 License
This project is open-source and available under the MIT License.

