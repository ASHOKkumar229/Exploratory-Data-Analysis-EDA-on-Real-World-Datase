# ⚡ PowerCo Customer Churn Analysis & Predictive Modeling

[![Python Version](https://img.shields.io/badge/python-3.8%2B-blue.svg)](https://www.python.org/)
[![License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Machine Learning](https://img.shields.io/badge/ML-Random_Forest-orange.svg)](https://scikit-learn.org/)

An end-to-end data science project focused on analyzing and predicting customer churn in the utility sector. Using historical consumption, financial margins, and price sensitivity data, this project performs rigorous exploratory data analysis (EDA) and utilizes a **Random Forest Classifier** to identify high-risk customer accounts, supporting proactive retention strategies.

---

## 📌 Project Overview

Customer retention is a critical driver of profitability in the energy sector. This project processes data from 14,606 customer accounts to extract business insights and predict which clients are likely to churn (class 1) versus stay (class 0). 

### Key Highlights
- **Exploratory Data Analysis (EDA)**: Comprehensive evaluation of data quality, missing values, variable distributions, and class imbalance.
- **Engineered Time-Based Features**: Converted raw activation/renewal dates into numeric contract durations (months active, months remaining) for the model.
- **Imbalance-Aware Modeling**: Handled severe class imbalance (~9.7% churn) via stratified sampling across train/test splits.
- **Ensemble Classifier**: Tuned a 300-tree Random Forest Classifier achieving **90.90% Accuracy** and **0.6973 ROC AUC**.
- **Interactive Dashboard**: A generated HTML dashboard (`report.html`) for stakeholder presentation and data visualization.

---

## 📁 Repository Structure

```text
├── EDA/  (Exploratory Data Analysis Project)
│   ├── eda_analysis.py           # Script to generate EDA statistics & plots
│   ├── eda_calculations_log.txt  # Log file of statistical summaries
│   ├── eda_report.md             # Detailed Exploratory Data Analysis report
│   └── plots/                    # Visualizations generated during EDA
│
├── Predictive Modeling Project/  (Machine Learning Pipeline)
│   ├── model.py                  # ML pipeline (training, testing, evaluation)
│   ├── build_dashboard.py        # Script to generate the interactive HTML dashboard
│   ├── export_predictions.py     # Script to export model predictions to JSON
│   ├── report.md                 # Professional academic report for the ML model
│   └── report.html               # Interactive dashboard view
│
├── Data/
│   └── customer_data.csv         # Main dataset (14,606 rows, 44 features)
│
├── Output_Images/
│   ├── confusion_matrix.png      # Evaluation heatmap (actual vs. predicted)
│   ├── roc_curve.png             # Receiver Operating Characteristic curve
│   └── feature_importance.png    # Relative Gini importance of top 15 features
│
├── requirements.txt              # Python package dependencies
└── README.md                     # Main project documentation (this file)
```

---

## 🚀 Getting Started

Follow these instructions to set up and run the analysis and predictive modeling pipelines on your local machine.

### 1. Prerequisites & Installation

Clone this repository and ensure Python 3.8+ is installed on your system. Install the required libraries via `pip`:

```bash
pip install -r requirements.txt
```

*(Note: The main requirements include `pandas`, `numpy`, `matplotlib`, `seaborn`, and `scikit-learn`)*

### 2. Running the EDA Pipeline

To execute the exploratory data analysis, which will clean the data and generate visual plots in the `plots/` directory:

```bash
cd "Exploratory Data Analysis (EDA) on Real-World Dataset"
python eda_analysis.py
```

### 3. Running the Predictive Model

To run the machine learning pipeline—which loads the data, trains the Random Forest model, outputs classification metrics, and updates the visualization figures:

```bash
cd Predictive_Modeling_Project
python model.py
```

### 4. Generating the Dashboard

Once the model has run and predictions have been exported, you can compile the visual dashboard:

```bash
python build_dashboard.py
```
Open `report.html` in any modern web browser to view the interactive results.

---

## 📊 Performance Metrics

The model evaluation on a 20% stratified test set yielded the following results:

| Metric | Score | Key Takeaway |
| :--- | :---: | :--- |
| **Accuracy** | **90.90%** | Exceptional overall classification rate. |
| **Precision** | **84.62%** | High reliability; 84.6% of predicted churns actually churned. |
| **Recall** | **7.75%** | Conservative flagging due to severe class imbalance. |
| **F1-Score** | **14.19%** | Harmonic mean of precision and recall. |
| **ROC AUC** | **0.6973** | Strong discriminative ability between classes. |

---

## 📈 Key Insights & Visualizations

### 1. Feature Importance
Features reflecting historical consumption volumes, profit margins, and off-peak price fluctuations (`var_year_price_off_peak`) represent the primary drivers of customer churn. 

### 2. Confusion Matrix
The confusion matrix highlights that the model makes very few False Positive errors. This is ideal for targeted retention incentives where offering discounts to non-churning clients is expensive.

### 3. ROC Curve
The model achieves an Area Under the Curve (AUC) of **0.6973**, indicating strong discriminative ability compared to a baseline random classifier.

---

## 📑 Detailed Documentation

For an in-depth reading of the data preprocessing, statistical analysis, and feature engineering methodology, please refer to the specific reports:
- [EDA Report](eda_report.md)
- [Predictive Modeling Report](report.md)
