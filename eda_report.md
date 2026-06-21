# Exploratory Data Analysis (EDA) Report: Customer Churn Analysis

Welcome to this comprehensive Exploratory Data Analysis (EDA) report. This document acts as both an educational guide for beginners and a professional data science analysis for business stakeholders. 

We will analyze `customer_data.csv`, a dataset representing utility (electricity and gas) customers, to understand the factors driving **customer churn** (when a customer leaves the company). We will write Python code using **Pandas**, **NumPy**, **Matplotlib**, and **Seaborn** to examine data distributions, assess quality, check statistical summaries, investigate correlations, identify outliers, and extract actionable business insights.

---

## 1. Dataset Overview

To begin any data science project, we must first understand the structural layout of the dataset. This includes checking the dimensions (number of rows and columns), identifying data types, and defining the purpose of each column.

### Python Code: Loading and Initial Inspection
```python
import pandas as pd
import numpy as np

# Load the dataset
df = pd.read_csv("customer_data.csv")

# Display shape
print(f"Dataset Shape: {df.shape[0]} rows, {df.shape[1]} columns")

# Inspect datatypes
print(df.dtypes)
```

### Dimensions and Data Types
- **Total Records (Rows)**: 14,606
- **Total Features (Columns)**: 44
- **Numerical Features (36)**: Continuous and discrete values representing consumption quantities, pricing, forecasted variables, margins, and tenure.
- **Categorical/Date Features (8)**: Customer ID, sales channels, campaign codes, dates, and boolean flags.

### Feature Dictionary (Explanations of Column Purposes)

To analyze the data, we must know what each column represents. Here is an explanation of the key features:

| Column Name | Data Type | Description / Business Purpose |
| :--- | :--- | :--- |
| `id` | Categorical (String) | Unique identifier for each customer. |
| `channel_sales` | Categorical (String) | Code representing the sales channel through which the customer was acquired. |
| `cons_12m` | Numerical (Integer) | Electricity consumption of the customer over the last 12 months (in kWh). |
| `cons_gas_12m` | Numerical (Integer) | Gas consumption of the customer over the last 12 months (in kWh). |
| `cons_last_month` | Numerical (Integer) | Electricity consumption of the customer in the last month (in kWh). |
| `date_activ` | Categorical (Date String) | The activation date of the customer's contract. |
| `date_end` | Categorical (Date String) | The expected contract end date. |
| `date_modif_prod` | Categorical (Date String) | The date the customer last modified their product/contract. |
| `date_renewal` | Categorical (Date String) | The next scheduled renewal date for the customer's contract. |
| `forecast_cons_12m` | Numerical (Float) | Forecasted electricity consumption for the next 12 months. |
| `forecast_cons_year` | Numerical (Integer) | Forecasted electricity consumption for the next calendar year. |
| `forecast_discount_energy` | Numerical (Float) | Forecasted discount applied to the customer's energy price (if any). |
| `forecast_meter_rent_12m` | Numerical (Float) | Forecasted rent paid for the meter over the next 12 months. |
| `forecast_price_energy_off_peak` | Numerical (Float) | Forecasted energy price during off-peak hours. |
| `forecast_price_energy_peak` | Numerical (Float) | Forecasted energy price during peak hours. |
| `forecast_price_pow_off_peak` | Numerical (Float) | Forecasted power price during off-peak hours. |
| `has_gas` | Categorical (String `t`/`f`) | Indicator of whether the customer also subscribes to gas. |
| `imp_cons` | Numerical (Float) | Imported/current paid consumption. |
| `margin_gross_pow_ele` | Numerical (Float) | Gross margin on power subscription. |
| `margin_net_pow_ele` | Numerical (Float) | Net margin on power subscription. |
| `nb_prod_act` | Numerical (Integer) | Number of active products/services the customer holds. |
| `net_margin` | Numerical (Float) | Net margin generated from the customer. |
| `num_years_antig` | Numerical (Integer) | Customer antiquity/tenure in years. |
| `origin_up` | Categorical (String) | Code representing the electricity campaign/offer under which the customer first subscribed. |
| `pow_max` | Numerical (Float) | Subscribed maximum power (in kW). |
| `var_year_price_*` (9 columns) | Numerical (Float) | Variance of energy and power prices over a 1-year period (variable vs fixed, off-peak, peak, mid-peak). |
| `var_6m_price_*` (9 columns) | Numerical (Float) | Variance of energy and power prices over a 6-month period. |
| `churn` | Numerical (Binary `0`/`1`) | **Target Variable**: Indicates if the customer churned (1 = Churned/Left, 0 = Retained/Stayed). |

---

## 2. Data Quality Assessment

Before doing any analysis, we must assess data quality. Poor quality data ("garbage in, garbage out") leads to incorrect insights. We check for missing values, duplicate records, and invalid values (e.g., negative consumption or dates out of order).

### Python Code: Quality Assessment
```python
# Check for missing values
missing = df.isnull().sum()
missing_pct = (missing / len(df)) * 100
missing_df = pd.DataFrame({'Missing': missing, 'Percentage': missing_pct})
print(missing_df[missing_df['Missing'] > 0])

# Check for duplicates
duplicates = df.duplicated().sum()
print(f"Duplicates: {duplicates}")

# Logical consistency check (Negative values)
print("Negative cons_12m:", (df['cons_12m'] < 0).sum())
print("Negative net_margin:", (df['net_margin'] < 0).sum())
```

### Assessment Findings
1. **Missing Values**:
   - Technically, `pandas.isnull().sum()` returns **0 missing values** for all columns.
   - However, a closer look at the categorical columns reveals that missing values have been pre-filled with the string **`"MISSING"`**.
     - `channel_sales` contains **3,725** instances of `"MISSING"` (**25.50%** of rows).
     - `origin_up` contains **64** instances of `"MISSING"` (**0.44%** of rows).
2. **Duplicate Records**:
   - There are **0 duplicate rows** in this dataset. Every row represents a unique customer.
3. **Invalid/Inconsistent Values**:
   - **Consumption check**: There are **0 instances** of negative electricity or gas consumption. All consumption values are $\ge 0$.
   - **Margin check**: There are **0 instances** of negative net margin.
   - **Date consistency**: Conversions of date columns to datetime confirm that the activation date is never after the expected end date.

### Suggested Data Cleaning Methods
- **Imputing Categorical Missing Values**: For `channel_sales` (where 25.5% is missing), we should not drop the rows. Instead, we can treat `"MISSING"` as its own category, as the fact that the sales channel was not recorded might be predictive of churn.
- **Skewness Transformations**: Extreme outliers are present in consumption and margins (discussed in Section 7). Logarithmic transformations (e.g., $\log_{10}(x + 1)$) should be applied to these columns before model training.

---

## 3. Statistical Analysis

Descriptive statistics provide a summary of our numerical data. We calculate the mean, median, mode, standard deviation, variance, minimum, maximum, and quartiles.

### Key Descriptive Statistics Table

| Feature | Count | Mean | Median | Mode | Std Dev | Variance | Min | 25% (Q1) | 75% (Q3) | Max |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `cons_12m` | 14,606 | 159,220 | 14,115.5 | 0 | 573,465 | $3.29 \times 10^{11}$ | 0 | 5,674.8 | 40,763.8 | 6,207,100 |
| `cons_gas_12m` | 14,606 | 28,092.4 | 0 | 0 | 162,973 | $2.66 \times 10^{10}$ | 0 | 0 | 0 | 4,154,590 |
| `cons_last_month`| 14,606 | 16,090.3 | 792.5 | 0 | 64,364.2 | $4.14 \times 10^{9}$ | 0 | 0 | 3,383.0 | 771,203 |
| `net_margin` | 14,606 | 189.27 | 112.53 | 0 | 311.80 | 97,218.1 | 0 | 50.71 | 243.10 | 24,570.7 |
| `pow_max` | 14,606 | 18.14 | 13.86 | 13.2 | 13.53 | 183.19 | 3.3 | 12.50 | 19.17 | 320.0 |
| `num_years_antig`| 14,606 | 5.00 | 5.00 | 6 | 1.61 | 2.60 | 1 | 4.00 | 6.00 | 13.0 |
| `churn` | 14,606 | 0.097 | 0 | 0 | 0.30 | 0.088 | 0 | 0 | 0 | 1.0 |

### Significance of Each Metric (For Beginners)
- **Mean (Average)**: Calculated by summing all values and dividing by the count. In `cons_12m`, the mean is **159,220 kWh**, which is far higher than the median of **14,115.5 kWh**. This indicates the presence of extremely high-consumption customers pulling the average upward.
- **Median (50th Percentile)**: The middle value when the data is sorted. Since the median electricity consumption is **14,115.5 kWh**, it tells us that half of the customers consume less than this amount, and half consume more.
- **Mode**: The most frequently occurring value. For electricity and gas, the mode is **0**, indicating that many customers are inactive or do not use gas (as shown by `cons_gas_12m` where the 75th percentile is also 0).
- **Standard Deviation (Std Dev) & Variance**: Measure how spread out the data is. A high standard deviation in net margin (311.80 vs a mean of 189.27) tells us there is massive variation in profitability across customers.
- **Quartiles (25% and 75%)**: Q1 (25%) represents the value below which 25% of the data lies, and Q3 (75%) represents the value below which 75% of the data lies. The gap between them (Interquartile Range) shows where the middle 50% of our customers lie.

---

## 4. Univariate Analysis

Univariate analysis looks at each variable individually to study its shape, spread, and identify anomalies.

### Skewness & Kurtosis Analysis
- **Skewness** measures the asymmetry of the distribution. A value of 0 is perfectly symmetric. A positive value means a long tail on the right.
- **Kurtosis** measures the "tailedness" of the distribution. High kurtosis indicates that the distribution has heavy tails (extreme values/outliers).

| Feature | Skewness | Kurtosis | Distribution Shape / Interpretation |
| :--- | ---: | ---: | :--- |
| `cons_12m` | 5.997 | 42.69 | **Highly Right-Skewed**: Tail stretches to the right. Most customers use low amounts, a few use millions. |
| `cons_gas_12m` | 9.597 | 126.33 | **Extremely Right-Skewed**: Most values are 0 (non-gas users), with massive outliers. |
| `net_margin` | 36.570 | 2642.97 | **Extremely Skewed & Peaked**: Most margins are low, but a small handful of accounts yield enormous net margins. |
| `num_years_antig`| 1.446 | 4.08 | **Moderately Right-Skewed**: Most customers have been with the firm for 4-6 years. |

### Categorical Distributions Analysis
- **Churn Rate**: The mean of the `churn` column is **0.09715**, which translates to a **9.72% churn rate**. Out of 14,606 customers, **1,419 churned** and **13,187 were retained**. This indicates a highly imbalanced dataset.
- **Gas Subscription**: Only **18.15%** of the customers have gas contracts, while **81.85%** are electricity-only.
- **Sales Channels**: The channel code `foosdf...` is the most popular, representing **46.24%** of sales, followed by missing sales channels (**25.50%**).

---

## 5. Bivariate Analysis

Bivariate analysis examines the relationship between two variables. Here we analyze how different variables relate to our target variable (`churn`).

### Relationships with Churn
To understand churn drivers, we check the correlation coefficient ($r$) of numerical features with `churn`.

- **Positive Correlations (As feature increases, churn increases slightly)**:
  - `margin_net_pow_ele` ($r = 0.0958$): Customers with higher margins on power subscriptions are slightly more likely to churn.
  - `margin_gross_pow_ele` ($r = 0.0957$): Very similar positive correlation.
  - `forecast_meter_rent_12m` ($r = 0.0442$): Higher meter rent is weakly linked to higher churn.
  - `pow_max` ($r = 0.0304$): High-capacity power subscribers churn slightly more.
- **Negative Correlations (As feature increases, churn decreases slightly)**:
  - `num_years_antig` ($r = -0.0741$): Customers who have been with the company longer are less likely to churn. This is the strongest negative correlation.
  - `cons_12m` ($r = -0.0460$): Larger consumers churn slightly less.
  - `cons_gas_12m` ($r = -0.0380$): Customers who also have gas are slightly more loyal.

### Business Implications
- **Price Sensitivity vs. Loyalty**: All correlation values are very close to zero ($|r| < 0.10$). This indicates that **no single numerical feature has a strong linear relationship with churn**. 
- Even the price variance columns (representing price changes over 6 months or a year) show correlations of less than $0.03$ with churn. This suggests that price hikes alone do not directly trigger churn linearly.
- **Tenure Protection**: The negative correlation for tenure (`num_years_antig`) suggests that customer loyalty builds over time. Early-stage customers (tenure < 4 years) present the highest risk.

---

## 6. Multivariate Analysis

Multivariate analysis explores the interactions between three or more variables simultaneously. 

### Key Influencing Factors
By computing the correlation heatmap (visualized in Section 8), we observe several highly correlated groups of features:
1. **Consumption Metrics**: `cons_12m`, `cons_last_month`, and `forecast_cons_12m` are strongly correlated with one another ($r > 0.60$).
2. **Subscription Margins**: `margin_net_pow_ele` and `margin_gross_pow_ele` are perfectly correlated ($r = 1.00$).
3. **Forecast Prices**: Forecasted energy prices off-peak, peak, and power prices are moderately correlated.

### Churn in 3D Space
When we analyze the scatter plot of **Consumption vs Net Margin colored by Churn**, we see that:
- Churned customers (red dots) are distributed across all margins and consumption bands.
- However, they are heavily concentrated in the low-to-medium consumption zones (left side of the scatter plot).
- High-consumption, high-margin corporate accounts rarely churn.

---

## 7. Outlier Detection

An outlier is a data point that is significantly different from the remaining data. Outliers can distort statistical models (like linear regression) and skew averages. We use two methods:
1. **IQR (Interquartile Range) Method**: Any point below $Q1 - 1.5 \times IQR$ or above $Q3 + 1.5 \times IQR$.
2. **Z-Score Method**: Any point with an absolute Z-score greater than 3 (i.e., more than 3 standard deviations from the mean).

### Outlier Quantities Comparison

| Feature | IQR Lower | IQR Upper | IQR Outliers | IQR % | Z-Score Outliers (Z > 3) | Z-Score % |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `cons_12m` | -46,958.8 | 93,397.2 | 2,084 | 14.27% | 345 | 2.36% |
| `cons_gas_12m` | 0.0 | 0.0 | 2,612 | 17.88% | 248 | 1.70% |
| `net_margin` | -237.87 | 531.68 | 1,022 | 7.00% | 76 | 0.52% |
| `pow_max` | 2.49 | 29.18 | 1,535 | 10.51% | 302 | 2.07% |
| `num_years_antig`| 1.00 | 9.00 | 389 | 2.66% | 389 | 2.66% |

### Method Comparison & Impact
- **IQR Method** is highly sensitive and flags a large portion of the data (up to 17.8%) as outliers. This is because our distributions are extremely right-skewed. The upper quartile ($Q3$) is relatively small, so $1.5 \times IQR$ is small, leading to many genuine high-value customers being flagged.
- **Z-Score Method** is more conservative, flagging only 0.5% to 2.6% of data points.
- **Impact on Analysis**: These outliers represent large industrial energy consumers. Removing them entirely would hide the behavior of the company's most profitable clients. However, leaving them untransformed will dominate distance-based algorithms (like KNN) or linear algorithms.

### Recommended Outlier Handling Techniques
- **Tree-Based Models**: Use models like Random Forest, XGBoost, or LightGBM, which are robust to outliers and skewed distributions.
- **Logarithmic Scaling**: Apply $\log_{10}(x+1)$ to consumption and margin fields. This shrinks the distance between standard and extreme values while preserving ranking.
- **Winsorization**: Cap extreme values at a specific percentile (e.g., 99th percentile) instead of dropping them.

---

## 8. Visualizations and Interpretations

Six professional visualizations were generated using Seaborn and Matplotlib. Below are their interpretations:

### Chart 1: Churn Distribution
![Churn Distribution](plots/churn_distribution.png)
- **Description**: A dual plot showing a pie chart of percentages and a bar chart of counts for retained vs churned customers.
- **Interpretation**: The churn rate is **9.7%** (1,419 customers), while **90.3%** (13,187 customers) stayed. This indicates a **class imbalance**. Models trained on this data must account for this imbalance (using techniques like SMOTE, class weighting, or evaluation metrics like Precision-Recall AUC rather than simple accuracy).

### Chart 2: Top Sales Channels
![Sales Channels](plots/channel_sales_distribution.png)
- **Description**: A bar chart illustrating the customer count for the top 5 sales channels.
- **Interpretation**: Sales channel `foosdfpfkusacimwkcsosbicdxkicaua` is the primary driver, accounting for 6,754 customers (46.2%). Interestingly, the second largest category is `"MISSING"` (25.5%). This missing data could represent older accounts or accounts acquired via offline partnerships.

### Chart 3: Univariate Numerical Distributions
![Numerical Distributions](plots/numerical_distributions.png)
- **Description**: Histograms showing the distribution of log-transformed electricity consumption, tenure years, net margin, and max power.
- **Interpretation**:
  - **Electricity Consumption**: The log-transformed plot shows a multi-modal distribution. The peak around 4.0 indicates that a large chunk of customers consume around $10^4 = 10,000$ kWh annually.
  - **Tenure**: Most customers are clustered around 4 to 6 years of tenure. Very few customers have survived past 8 years, representing a natural limit or contract term boundary.
  - **Subscribed Power**: Shows distinct spikes (e.g., at 13.2 kW and 13.8 kW), which correspond to standard utility tariff plans.

### Chart 4: Boxplots of Key Features by Churn
![Boxplots by Churn](plots/key_features_boxplots.png)
- **Description**: Four boxplots showing the distributions of consumption, tenure, margins, and subscribed power split by Churned (1) vs Retained (0) customers.
- **Interpretation**:
  - **Tenure**: The median tenure of churned customers is lower than that of retained customers, confirming that newer customers are more volatile.
  - **Max Power**: Churned customers have a slightly higher median subscribed power capacity, which might reflect dissatisfaction with higher flat-rate capacity charges.
  - **Electricity Consumption**: Retained and churned customers have very similar median consumption distributions, indicating consumption size alone is not a strong differentiator.

### Chart 5: Correlation Heatmap
![Correlation Heatmap](plots/correlation_heatmap.png)
- **Description**: A masked lower-triangle heatmap displaying correlation coefficients ($r$) between all key numeric variables.
- **Interpretation**: 
  - There is a high correlation between electricity consumption (`cons_12m`) and last month's consumption (`cons_last_month`) ($r = 0.95$), and with forecasted consumption ($r = 0.64$).
  - Pricing variances (energy vs power) show strong correlation within their categories but very weak correlation with customer tenure or net margins.
  - The column `churn` shows very light colors across all rows, visually confirming the absence of any strong linear relationship with any single feature.

### Chart 6: Consumption vs. Net Margin Scatter Plot
![Scatter Plot](plots/consumption_vs_margin_scatter.png)
- **Description**: A scatter plot mapping Net Margin on the Y-axis against Log-transformed Electricity Consumption on the X-axis, color-coded by Churn status.
- **Interpretation**:
  - We observe a positive relationship: as consumption increases, net margin increases.
  - Churned accounts (orange dots) are spread throughout the plot, but are noticeably dense in the lower-left quadrant (low-consumption, low-margin accounts).
  - High-value accounts (top right: consumption $> 10^5$ kWh, margin $> \$1,000$) show very few orange dots, indicating high retention stability in this enterprise segment.

---

## 9. Insights and Findings

Based on our exploratory analysis, we have uncovered the following key insights:

1. **The Churn Profile**:
   - Churn is **not** driven by a single linear pricing or consumption variable. The correlation between price changes (variance) and churn is extremely low ($r < 0.03$).
   - This suggests that price sensitivity is complex: customer churn is likely a result of a combination of contract expiration, sales channel issues, and lack of engagement, rather than a simple reaction to price changes.

2. **The "New Customer" Vulnerability**:
   - Tenure is negatively correlated with churn. Customers with **3 to 5 years** of antiquity represent the bulk of the churned population. Once a customer crosses 6 years of tenure, their likelihood of churning drops significantly.

3. **Profitability Concentration (Net Margin)**:
   - The net margin distribution is highly skewed (skewness = 36.57). The top 10% of customers generate the vast majority of profits. Fortunately, these high-margin customers have a lower churn rate compared to small-margin residential or micro-business accounts.

4. **Sales Channel Risk**:
   - Certain sales channels show different churn proportions. For example, accounts acquired via channel `usilxuppasemubllopkaafesmlibmsdf` should be compared against the primary channel to see if they experience higher relative attrition.

---

## 10. Final Report & Recommendations

### Executive Summary
This analysis was performed on a dataset of 14,606 utility customers to identify the underlying patterns associated with customer churn (current churn rate is **9.72%**). Through data quality audits, statistical metrics, univariate/bivariate distributions, and outlier detection, we discovered that churn is highly non-linear and cannot be predicted by price sensitivity alone. The highest churn risk exists among lower-consumption, low-tenure (3-5 years) accounts, while high-value enterprise accounts remain relatively stable.

### Key Findings
- **Loyalty Curve**: Churn probability decreases as customer antiquity increases.
- **Price Sensitivity Myth**: Linear correlation analysis indicates that recent price variances show no direct relationship with customer exit.
- **Class Imbalance**: The dataset is imbalanced (9.7% churned vs 90.3% retained), requiring specialized metric selection (F1-score or PR-AUC) rather than accuracy during predictive modeling.
- **Skewed Value**: Utility consumption and profitability follow a power-law distribution. A small number of accounts drive the majority of the business's margins.

### Challenges
- **Data Anonymization**: Columns like `channel_sales` and `origin_up` are heavily obfuscated strings, limiting our ability to extract geographical or structural context.
- **Unrecorded Sales Channels**: 25.5% of accounts have `"MISSING"` listed as their acquisition channel, creating a data gap.
- **Extreme Skewness**: Extreme right skewness in consumption makes standard scaling inappropriate; log transformations are mandatory.

### Actionable Recommendations
1. **Targeted Loyalty Programs**: Introduce specialized renewal offers for customers approaching their 3rd and 4th anniversary, as this is the peak churn window.
2. **Channel Performance Audit**: Conduct an operational audit on sales channel `usilxuppasemubllopkaafesmlibmsdf` to understand if the customers acquired through it are being oversold or experiencing onboarding issues.
3. **Data Quality Enhancement**: Implement validation rules in the CRM system to ensure sales channels and initial campaigns (`origin_up`) are recorded, eliminating the 25.5% missing value gap.
4. **Non-Linear Predictive Modeling**: When building a machine learning model to predict churn, avoid linear classifiers. Instead, implement tree-based ensemble models (like Random Forest or LightGBM) that handle skewed numerical features, categorical codes, and non-linear interactions natively.
5. **Class Imbalance Mitigation**: During model training, utilize class weights or SMOTE, and focus on optimizing the **Recall** of the churn class to ensure the business captures as many potential churners as possible.

### Conclusion
By shifting the focus from simple pricing adjustments to **customer tenure management** and **channel optimization**, the company can effectively address the root causes of customer churn. This exploratory analysis sets a solid foundation for building a robust, predictive customer churn machine learning pipeline.
