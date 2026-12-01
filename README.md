# 📊 Flipkart Customer Satisfaction (CSAT) Prediction

<p align="center">
  <img src="https://capsule-render.vercel.app/api?type=waving&color=0:0f0c29,100:302b63&height=200&section=header&text=Flipkart%20CSAT%20Prediction&fontSize=32&fontColor=ffffff" width="100%" />
</p>

<p align="center">
  <img src="https://media.giphy.com/media/qgQUggAC3Pfv687qPC/giphy.gif" width="250" />
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-Data%20Science-blue?logo=python" />
  <img src="https://img.shields.io/badge/Machine%20Learning-XGBoost-orange" />
  <img src="https://img.shields.io/badge/Status-Completed-success" />
</p>

<p align="center">
  <b>Machine Learning Capstone Project</b>
</p>

---

## 📌 Project Overview

This project focuses on predicting **Customer Satisfaction (CSAT) scores** using historical customer support interaction data from Flipkart.

The objective is to develop a machine learning classification model that can predict customer satisfaction levels based on customer support interaction features.

By identifying customers who may be dissatisfied, businesses can take proactive actions to improve customer experience and service quality.

---

## 🎯 Business Objective

Customer satisfaction is an important factor in customer retention and business growth.

This project aims to:

- Predict customer satisfaction scores using machine learning
- Identify patterns in customer support interactions
- Handle imbalanced customer satisfaction classes
- Compare multiple classification algorithms
- Select the best-performing model
- Understand important factors influencing customer satisfaction

---

## 🧰 Technologies Used

<p>
  <img src="https://skillicons.dev/icons?i=python" />
  <img src="https://skillicons.dev/icons?i=mysql" />
</p>

| Category | Technologies |
|---|---|
| Programming | Python |
| Data Processing | Pandas, NumPy |
| Machine Learning | Scikit-learn |
| Classification Models | Random Forest, XGBoost, CatBoost |
| Model Optimization | GridSearchCV |
| Evaluation | Accuracy, F1 Score, ROC-AUC |
| Visualization | Matplotlib, Seaborn |
| Explainability | SHAP |

---

## ⚙️ Project Workflow

<p align="center">
  <img src="https://img.shields.io/badge/1-Data%20Preparation-blue" />
  →
  <img src="https://img.shields.io/badge/2-Model%20Training-purple" />
  →
  <img src="https://img.shields.io/badge/3-Evaluation-orange" />
  →
  <img src="https://img.shields.io/badge/4-Optimization-green" />
</p>

### 1. Data Preparation
- Prepared customer support interaction data
- Processed features for machine learning
- Prepared training and testing datasets
- Addressed class imbalance using sample weights and class weights

### 2. Model Building

The following machine learning models were implemented:

- Random Forest Classifier
- XGBoost Classifier
- CatBoost Classifier
- Ensemble Model

### 3. Model Evaluation

Models were evaluated using:

- Accuracy
- Weighted F1 Score
- Macro ROC-AUC Score
- Classification Report
- Confusion Matrix

### 4. Hyperparameter Tuning

GridSearchCV was used to optimize model parameters.

Stratified K-Fold cross-validation was applied to evaluate model performance across different data splits.

### 5. Model Explainability

SHAP was used to understand the contribution of different features to model predictions.

---

## 🤖 Machine Learning Models

### Random Forest

Random Forest combines multiple decision trees to improve prediction stability and reduce overfitting.

### XGBoost

XGBoost uses gradient boosting to build decision trees sequentially, with each tree helping correct errors made by previous trees.

### CatBoost

CatBoost is a gradient boosting algorithm designed to work effectively with categorical features and structured datasets.

---

## 📈 Model Performance

The following results are based on the reported project evaluation.

| Model | Weighted F1 Score | ROC-AUC Score |
|---|---:|---:|
| Random Forest | 0.79 | 0.8914 |
| XGBoost | 0.81 | 0.8920 |
| CatBoost | 0.80 | 0.8920 |
| Ensemble Model | 0.80 | 0.8910 |

### 🏆 Best Model: XGBoost

XGBoost was selected as the final prediction model.

Reported performance:

- **Accuracy:** 81%
- **Weighted F1 Score:** 0.81
- **Macro ROC-AUC Score:** 0.8920

XGBoost achieved the highest reported Weighted F1 Score among the compared models.

---

## 🔍 Feature Importance & SHAP Analysis

SHAP (SHapley Additive exPlanations) was used to understand which features influenced the model's predictions.

Important features identified in the project include:

- `Chance_to_churn`
- `sentiment_score`
- `response_time_minutes`
- `connected_handling_time`
- `sentiment_label`
- `Tenure Bucket_0-30`

SHAP analysis helps improve model interpretability and provides insights into factors associated with customer satisfaction.

---

## 💼 Business Insights

The model can support business decisions by helping organizations:

- Identify potentially dissatisfied customers
- Prioritize customer support interactions
- Improve customer service response time
- Identify areas for agent training
- Support customer retention strategies
- Improve overall customer experience

---

## 📂 Project Structure

```text
flipkart-csat-prediction/
│
├── data/
│   └── README.md
│
├── notebooks/
│   └── CSAT_Prediction.ipynb
│
├── images/
│   ├── confusion_matrix.png
│   ├── model_comparison.png
│   └── shap_summary.png
│
├── README.md
├── requirements.txt
└── .gitignore
```

Update the filenames according to the actual files you upload.

---

## 🚀 Future Improvements

- Improve prediction performance for minority classes
- Perform additional feature engineering
- Explore advanced ensemble techniques
- Build an interactive CSAT prediction dashboard
- Deploy the model using Streamlit or Flask
- Develop a real-time customer satisfaction prediction system

---

## 👨‍💻 Author

**Lucky Turkar**

🎓 Electronics and Telecommunication Engineering  
🏫 Wainganga College of Engineering and Management  
📊 Aspiring Data Scientist

<p align="center">
  <a href="https://github.com/turkarlucky1-dotcom">
    <img src="https://img.shields.io/badge/GitHub-Lucky%20Turkar-181717?style=for-the-badge&logo=github" />
  </a>
  <a href="https://www.linkedin.com/in/lucky-turkar-977440373">
    <img src="https://img.shields.io/badge/LinkedIn-Connect-0A66C2?style=for-the-badge&logo=linkedin" />
  </a>
</p>

---

<p align="center">
  ⭐ If you find this project interesting, consider giving it a star! ⭐
</p>
