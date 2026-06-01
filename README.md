# 🤖 Predictive Modeling Using Machine Learning

> **Dataset:** Titanic Passenger Survival  
> **Goal:** Predict survival using ML algorithms  
> **Models:** Logistic Regression, Decision Tree, Random Forest

---

## 📁 Project Structure

```
ml_project/
├── ml_model.py          # Main ML script
├── requirements.txt     # Required libraries
├── outputs/
│   ├── 01_confusion_matrices.png
│   ├── 02_roc_curves.png
│   ├── 03_model_comparison.png
│   └── 04_feature_importance.png
└── README.md
```

---

## 🔧 Algorithms Used

| Algorithm | Type | Description |
|---|---|---|
| Logistic Regression | Linear | Predicts probability of survival |
| Decision Tree | Tree-based | Splits data based on feature conditions |
| Random Forest | Ensemble | Combines 100 decision trees |

---

## 📊 Model Results

| Model | Accuracy | AUC Score |
|---|---|---|
| Logistic Regression | 78.77% | 0.8654 |
| Random Forest | 75.98% | 0.8257 |
| Decision Tree | 73.74% | 0.7872 |

🏆 **Best Model: Logistic Regression (78.77% accuracy)**

---

## 📈 Visualizations

### 1. Confusion Matrices
![Confusion](outputs/01_confusion_matrices.png)

### 2. ROC Curves
![ROC](outputs/02_roc_curves.png)

### 3. Model Comparison
![Comparison](outputs/03_model_comparison.png)

### 4. Feature Importance
![Features](outputs/04_feature_importance.png)

---

## 🔑 Key Findings

- **Gender (Sex)** is the most important feature for predicting survival
- **Fare** and **Pclass** are the next strongest predictors
- **Logistic Regression** performed best with 78.77% accuracy
- All models achieved AUC > 0.78, indicating good predictive power

---

## ▶️ How to Run

```bash
pip install -r requirements.txt
python ml_model.py
```

---

*Project submitted as part of Data Analytics training — Thiranex*
