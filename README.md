# 📊 Flipkart Customer Satisfaction Prediction using Machine Learning

<p align="center">
  <img src="https://capsule-render.vercel.app/api?type=waving&color=0:0f0c29,100:302b63&height=200&section=header&text=Flipkart%20CSAT%20Prediction&fontSize=34&fontColor=ffffff" width="100%" />
</p>

<p align="center">
  <img src="https://media.giphy.com/media/qgQUggAC3Pfv687qPC/giphy.gif" width="260" />
</p>

<h2 align="center">🤖 Machine Learning | 📊 Data Science | 🐍 Python</h2>

<p align="center">
  <img src="https://readme-typing-svg.herokuapp.com?font=Fira+Code&size=18&pause=1000&color=7AA2F7&center=true&vCenter=true&width=600&lines=Predicting+Customer+Satisfaction;Exploring+Machine+Learning+Models;XGBoost+%7C+Random+Forest+%7C+CatBoost;Data+Driven+Business+Insights;Understanding+Customer+Experience" />
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white" />
  <img src="https://img.shields.io/badge/Machine_Learning-orange?style=for-the-badge" />
  <img src="https://img.shields.io/badge/XGBoost-EC6B23?style=for-the-badge" />
  <img src="https://img.shields.io/badge/SHAP-Explainable_AI-blueviolet?style=for-the-badge" />
</p>

---

## 🌟 About the Project

**Flipkart Customer Satisfaction Prediction** is a Machine Learning classification project that predicts customer satisfaction scores (CSAT) based on historical customer support interaction data.

The main objective is to analyze customer support information, identify important factors affecting customer satisfaction, and build a classification model that predicts satisfaction scores from 1 to 5.

This project explores multiple machine learning algorithms and compares their performance to identify an effective prediction model.

---

## 🎯 Project Objectives

- Predict customer satisfaction scores using Machine Learning.
- Analyze customer support interaction data.
- Understand customer behavior and service quality.
- Handle imbalanced target classes.
- Compare different classification algorithms.
- Optimize model performance using hyperparameter tuning.
- Identify important features using SHAP analysis.

---

## 📂 Dataset Information

**Dataset Name:** Flipkart Customer Support Data

**Target Variable:** `CSAT Score`

The target variable contains five satisfaction categories:

| CSAT Score | Meaning |
|---|---|
| 1 | Very Dissatisfied |
| 2 | Dissatisfied |
| 3 | Neutral |
| 4 | Satisfied |
| 5 | Very Satisfied |

### Dataset Features

- Channel Name
- Category and Sub-category
- Customer Remarks
- Product Category
- Item Price
- Response Time
- Connected Handling Time
- Agent Information
- Supervisor and Manager
- Agent Shift
- Tenure Bucket
- Customer City

**Data preparation:** The project documents 84,810 records with 15 selected features before encoding. The encoded feature set contains 33 features.

---

## 🛠️ Technologies & Libraries

### Programming Language
<p>
  <img src="https://skillicons.dev/icons?i=python" />
</p>

### Python Libraries

<p>
  <img src="https://img.shields.io/badge/Pandas-150458?style=for-the-badge&logo=pandas&logoColor=white" />
  <img src="https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white" />
  <img src="https://img.shields.io/badge/Scikit--Learn-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white" />
  <img src="https://img.shields.io/badge/XGBoost-EC6B23?style=for-the-badge" />
  <img src="https://img.shields.io/badge/CatBoost-FFCC00?style=for-the-badge" />
  <img src="https://img.shields.io/badge/SHAP-6A5ACD?style=for-the-badge" />
  <img src="https://img.shields.io/badge/Matplotlib-11557C?style=for-the-badge" />
  <img src="https://img.shields.io/badge/Seaborn-4C72B0?style=for-the-badge" />
</p>

---

## ⚙️ Project Workflow

### 1. Data Collection and Understanding
- Load the customer support dataset.
- Understand the dataset structure.
- Explore features and target variables.
- Identify missing values and data types.

### 2. Exploratory Data Analysis (EDA)
- Analyze customer satisfaction distribution.
- Explore customer support channels.
- Study response and handling times.
- Understand relationships between features.

### 3. Data Preprocessing
- Handle missing values.
- Encode categorical variables.
- Apply ordinal encoding and one-hot encoding.
- Prepare numerical features.
- Handle class imbalance.

### 4. Feature Engineering
- Select relevant features.
- Transform categorical variables.
- Remove unnecessary or low-variance features.
- Prepare data for model training.

### 5. Machine Learning Model Building

The following classification algorithms were explored:

- Random Forest Classifier
- XGBoost Classifier
- CatBoost Classifier
- Ensemble Classification Model

### 6. Hyperparameter Optimization

- GridSearchCV
- Stratified K-Fold Cross Validation
- Weighted F1 Score optimization
- Model parameter tuning

### 7. Model Evaluation

The models were evaluated using:

- Accuracy Score
- Precision
- Recall
- F1 Score
- ROC-AUC Score
- Confusion Matrix
- Classification Report

### 8. Model Explainability

SHAP (SHapley Additive exPlanations) was used to understand feature contributions and interpret model predictions.

---

## 🤖 Machine Learning Algorithms

| Algorithm | Description |
|---|---|
| Random Forest | Uses multiple decision trees for classification |
| XGBoost | Uses gradient boosting to improve prediction performance |
| CatBoost | Gradient boosting algorithm designed to handle categorical data |
| Ensemble Model | Combines multiple models to generate predictions |

---

## 🏆 Model Performance

### Best Performing Model: XGBoost

The XGBoost classifier achieved the best reported weighted F1 score in the model comparison.

| Evaluation Metric | Result |
|---|---:|
| Accuracy | 81% |
| Weighted F1 Score | 0.81 |
| Macro ROC-AUC | Approximately 0.89 |

*Results are reported from the project experiments. Performance can vary depending on the evaluation setup.*

---

## 🔍 Feature Importance using SHAP

SHAP was implemented to understand which features influence customer satisfaction predictions.

Important features discussed in the analysis include:

- `Chance_to_churn`
- `sentiment_score`
- `response_time_minutes`
- `connected_handling_time`
- `sentiment_label`
- `Tenure Bucket`

SHAP provides insights into how individual features contribute to the model's predictions.

---

## 💡 Business Benefits

This project can help businesses:

- Identify potentially dissatisfied customers.
- Improve customer support quality.
- Understand factors affecting customer experience.
- Optimize customer service response times.
- Identify areas for agent performance improvement.
- Support customer retention strategies.

---

## 📁 Project Structure

```text
flipkart-customer-satisfaction-ml/
│
├── data/
│   └── README.md
│
├── notebooks/
│   └── flipkart_csat_analysis.ipynb
│
├── src/
│   └── flipkart_customer_satisfaction_classification.py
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

---

## 🚀 Future Improvements

- Improve prediction performance for minority CSAT classes.
- Perform additional feature engineering.
- Develop an interactive customer satisfaction dashboard.
- Deploy the trained model using Streamlit.
- Create a real-time CSAT prediction application.
- Improve explainability and model monitoring.

---

## 👨‍💻 Author

**Lucky Turkar**

🎓 Electronics and Telecommunication Engineering  
🏫 Wainganga College of Engineering and Management  
📊 Aspiring Data Scientist  
🤖 Machine Learning Enthusiast

<p align="center">
  <a href="https://github.com/turkarlucky1-dotcom">
    <img src="https://img.shields.io/badge/GitHub-Profile-181717?style=for-the-badge&logo=github" />
  </a>
  <a href="https://www.linkedin.com/in/lucky-turkar-977440373">
    <img src="https://img.shields.io/badge/LinkedIn-Connect-0A66C2?style=for-the-badge&logo=linkedin" />
  </a>
  <a href="mailto:turkarlucky1@gmail.com">
    <img src="https://img.shields.io/badge/Gmail-Contact-EA4335?style=for-the-badge&logo=gmail" />
  </a>
</p>

---

<p align="center">
  ⭐ If you find this project useful, don't forget to give it a star! ⭐
</p>

<p align="center">
  <i>"Turning Customer Data into Business Insights."</i>
</p>
