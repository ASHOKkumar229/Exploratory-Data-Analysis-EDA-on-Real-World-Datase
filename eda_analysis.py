import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

# Set styling for professional look
sns.set_theme(style="whitegrid")
plt.rcParams.update({
    'font.size': 11,
    'axes.labelsize': 12,
    'axes.titlesize': 14,
    'xtick.labelsize': 10,
    'ytick.labelsize': 10,
    'figure.titlesize': 16,
    'figure.figsize': (10, 6)
})

# Color palette
PRIMARY_COLOR = "#2b5c8f"    # Deep Slate Blue
ACCENT_COLOR = "#e07a5f"     # Terracotta Coral
NEUTRAL_DARK = "#3d405b"     # Dark charcoal for text
PALETTE = [PRIMARY_COLOR, ACCENT_COLOR]

def load_data(filepath):
    print(f"--- Loading dataset from {filepath} ---")
    df = pd.read_csv(filepath)
    print(f"Dataset successfully loaded. Shape: {df.shape[0]} rows, {df.shape[1]} columns.\n")
    return df

def dataset_overview(df):
    print("### 1. Dataset Overview")
    print(f"- **Total Records**: {df.shape[0]}")
    print(f"- **Total Features**: {df.shape[1]}")
    
    # Identify numerical and categorical features
    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = df.select_dtypes(exclude=[np.number]).columns.tolist()
    
    print(f"- **Numerical Features ({len(num_cols)})**: {num_cols}")
    print(f"- **Categorical/Date Features ({len(cat_cols)})**: {cat_cols}")
    
    # Detailed data types table
    dtypes_df = pd.DataFrame({
        'Feature': df.columns,
        'DataType': df.dtypes.astype(str),
        'Non-Null Count': df.notnull().sum(),
        'Null Count': df.isnull().sum(),
        'Distinct Values': df.nunique()
    }).reset_index(drop=True)
    
    print("\n#### Feature Datatypes and Distinct Values Summary")
    print(dtypes_df.to_markdown(index=False))
    print("\n")
    return num_cols, cat_cols

def data_quality_assessment(df):
    print("### 2. Data Quality Assessment")
    
    # Missing values
    missing_count = df.isnull().sum()
    missing_percent = (missing_count / len(df)) * 100
    missing_df = pd.DataFrame({
        'Feature': df.columns,
        'Missing Values': missing_count,
        'Percentage (%)': missing_percent
    }).sort_values(by='Missing Values', ascending=False)
    
    # Filter features that have missing values
    missing_df_filtered = missing_df[missing_df['Missing Values'] > 0]
    
    print("#### Missing Values Details")
    if len(missing_df_filtered) > 0:
        print(missing_df_filtered.to_markdown(index=False))
    else:
        print("No missing values detected in any feature!")
        
    # Duplicate records
    duplicate_rows = df.duplicated().sum()
    print(f"\n- **Duplicate Records**: {duplicate_rows} ({(duplicate_rows/len(df))*100:.2f}%)")
    
    # Check for invalid values in specific columns (e.g. negative consumption, negative margin, etc.)
    print("\n#### Business Rule/Consistency Checks")
    neg_cons = (df['cons_12m'] < 0).sum()
    neg_gas = (df['cons_gas_12m'] < 0).sum()
    neg_last_month = (df['cons_last_month'] < 0).sum()
    neg_margin = (df['net_margin'] < 0).sum()
    
    print(f"- Negative electricity consumption (cons_12m < 0): {neg_cons} instances")
    print(f"- Negative gas consumption (cons_gas_12m < 0): {neg_gas} instances")
    print(f"- Negative last month consumption (cons_last_month < 0): {neg_last_month} instances")
    print(f"- Negative net margin (net_margin < 0): {neg_margin} instances")
    
    # Date inconsistencies (e.g., date_activ after date_end)
    date_cols = ['date_activ', 'date_end', 'date_modif_prod', 'date_renewal']
    df_temp = df.copy()
    for col in date_cols:
        if col in df_temp.columns:
            df_temp[col] = pd.to_datetime(df_temp[col], errors='coerce')
            
    bad_dates = (df_temp['date_activ'] > df_temp['date_end']).sum()
    print(f"- Contracts where activation date is after end date: {bad_dates} instances")
    print("\n")

def statistical_analysis(df, num_cols):
    print("### 3. Statistical Analysis")
    
    # Generate descriptive statistics for numerical columns
    desc_stats = df[num_cols].describe(percentiles=[0.25, 0.50, 0.75]).transpose()
    desc_stats['variance'] = df[num_cols].var()
    desc_stats['median'] = df[num_cols].median()
    
    # Find mode for each column (first mode in case of multiple)
    modes = []
    for col in num_cols:
        mode_val = df[col].mode()
        modes.append(mode_val[0] if not mode_val.empty else np.nan)
    desc_stats['mode'] = modes
    
    # Reorder columns to match request: mean, median, mode, std, variance, min, max, quartiles
    col_order = ['count', 'mean', 'median', 'mode', 'std', 'variance', 'min', '25%', '50%', '75%', 'max']
    desc_stats = desc_stats[col_order]
    
    # Format and display
    print("#### Summary Descriptive Statistics")
    print(desc_stats.to_markdown())
    print("\n")
    return desc_stats

def univariate_analysis(df, num_cols, cat_cols):
    print("### 4. Univariate Analysis")
    
    # Select key numerical columns for skewness/kurtosis calculation
    key_num_cols = ['cons_12m', 'cons_gas_12m', 'cons_last_month', 'forecast_cons_12m', 
                    'forecast_meter_rent_12m', 'net_margin', 'pow_max', 'num_years_antig']
    
    skewness = df[key_num_cols].skew()
    kurtosis = df[key_num_cols].kurtosis()
    
    skew_df = pd.DataFrame({
        'Feature': key_num_cols,
        'Skewness': skewness,
        'Kurtosis': kurtosis,
        'Distribution Shape': skewness.apply(lambda x: 'Highly Skewed (> 1 or < -1)' if abs(x) > 1 else ('Moderately Skewed (0.5 to 1 or -0.5 to -1)' if abs(x) > 0.5 else 'Symmetric (-0.5 to 0.5)'))
    })
    
    print("#### Skewness and Kurtosis of Key Numerical Features")
    print(skew_df.to_markdown(index=False))
    print("\n")
    
    # Categorical univariate analysis
    print("#### Categorical Variable Distributions")
    for col in ['channel_sales', 'origin_up', 'has_gas']:
        if col in df.columns:
            counts = df[col].value_counts(dropna=False)
            percents = df[col].value_counts(dropna=False, normalize=True) * 100
            dist_df = pd.DataFrame({
                'Category': counts.index.astype(str),
                'Count': counts.values,
                'Percentage (%)': percents.values
            })
            print(f"\n##### Distribution of {col}")
            print(dist_df.to_markdown(index=False))
    print("\n")

def outlier_detection(df, num_cols):
    print("### 5. Outliers Detection Summary")
    key_num_cols = ['cons_12m', 'cons_gas_12m', 'cons_last_month', 'forecast_cons_12m', 
                    'forecast_meter_rent_12m', 'net_margin', 'pow_max', 'num_years_antig']
    
    outlier_summary = []
    
    for col in key_num_cols:
        col_data = df[col].dropna()
        n = len(col_data)
        
        # IQR Method
        q1 = col_data.quantile(0.25)
        q3 = col_data.quantile(0.75)
        iqr = q3 - q1
        lower_bound_iqr = q1 - 1.5 * iqr
        upper_bound_iqr = q3 + 1.5 * iqr
        outliers_iqr = ((col_data < lower_bound_iqr) | (col_data > upper_bound_iqr)).sum()
        pct_iqr = (outliers_iqr / n) * 100
        
        # Z-Score Method (threshold = 3)
        if n > 1:
            z_scores = np.abs(stats.zscore(col_data))
            outliers_z = (z_scores > 3).sum()
            pct_z = (outliers_z / n) * 100
        else:
            outliers_z = 0
            pct_z = 0.0
            
        outlier_summary.append({
            'Feature': col,
            'IQR Lower Bound': lower_bound_iqr,
            'IQR Upper Bound': upper_bound_iqr,
            'IQR Outlier Count': outliers_iqr,
            'IQR Outlier %': pct_iqr,
            'Z-Score Outlier Count (Z > 3)': outliers_z,
            'Z-Score Outlier %': pct_z
        })
        
    outlier_df = pd.DataFrame(outlier_summary)
    print(outlier_df.to_markdown(index=False))
    print("\n")

def bivariate_and_multivariate_analysis(df, num_cols):
    print("### 6. Correlation Analysis with Churn")
    
    # Calculate correlation of all numerical variables with Churn
    # Select numeric columns
    numeric_df = df[num_cols].dropna()
    correlations = numeric_df.corr()['churn'].sort_values(ascending=False)
    
    corr_df = pd.DataFrame({
        'Feature': correlations.index,
        'Correlation with Churn (r)': correlations.values,
        'Relationship Type': pd.Series(correlations.values).apply(
            lambda x: 'Strong Positive (>0.5)' if x > 0.5 else (
                      'Moderate Positive (0.2 to 0.5)' if x > 0.2 else (
                      'Weak Positive (0.0 to 0.2)' if x > 0 else (
                      'Strong Negative (<-0.5)' if x < -0.5 else (
                      'Moderate Negative (-0.2 to -0.5)' if x < -0.2 else 'Weak Negative (-0.2 to 0.0)'))))
        )
    })
    
    print("#### Correlation coefficients (r) with the target variable (churn):")
    print(corr_df.to_markdown(index=False))
    print("\n")

def generate_visualizations(df):
    print("### 7. Generating Visualizations...")
    
    # Ensure plots directory exists
    os.makedirs('plots', exist_ok=True)
    
    # 1. Churn Distribution (Pie Chart and Bar Chart combined)
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    # Pie chart
    churn_counts = df['churn'].value_counts()
    axes[0].pie(churn_counts, labels=['Retained (0)', 'Churned (1)'], autopct='%1.1f%%',
                startangle=90, colors=PALETTE, explode=[0, 0.1], textprops={'fontsize': 12, 'weight': 'bold'})
    axes[0].set_title('Percentage of Customer Churn vs Retention', fontsize=14, pad=20, weight='bold')
    
    # Bar chart
    sns.countplot(x='churn', data=df, ax=axes[1], palette=PALETTE)
    axes[1].set_title('Count of Retained vs Churned Customers', fontsize=14, pad=20, weight='bold')
    axes[1].set_xlabel('Customer Status (0 = Retained, 1 = Churned)', labelpad=10)
    axes[1].set_ylabel('Number of Customers', labelpad=10)
    for p in axes[1].patches:
        height = p.get_height()
        axes[1].annotate(f'{int(height)}',
                    (p.get_x() + p.get_width() / 2., height),
                    ha='center', va='center',
                    xytext=(0, 8),
                    textcoords='offset points',
                    fontsize=11, weight='bold')
                    
    plt.tight_layout()
    plt.savefig('plots/churn_distribution.png', dpi=300)
    plt.close()
    print("- Saved: plots/churn_distribution.png")
    
    # 2. Channel Sales Distribution
    if 'channel_sales' in df.columns:
        plt.figure(figsize=(12, 6))
        # Top 5 sales channels, grouping others
        channel_counts = df['channel_sales'].value_counts(dropna=False)
        top_channels = channel_counts.head(5)
        sns.barplot(x=top_channels.index.astype(str), y=top_channels.values, color=PRIMARY_COLOR)
        plt.title('Top 5 Sales Channels Distribution', fontsize=14, weight='bold', pad=15)
        plt.xlabel('Sales Channel Code', labelpad=10)
        plt.ylabel('Number of Customers', labelpad=10)
        plt.xticks(rotation=15, ha='right')
        # Annotate values
        for i, val in enumerate(top_channels.values):
            plt.text(i, val + (max(top_channels.values)*0.01), f'{val}', ha='center', va='bottom', weight='bold')
        plt.tight_layout()
        plt.savefig('plots/channel_sales_distribution.png', dpi=300)
        plt.close()
        print("- Saved: plots/channel_sales_distribution.png")
        
    # 3. Univariate Distributions (Grid of Histograms for key numerical columns)
    fig, axes = plt.subplots(2, 2, figsize=(14, 12))
    
    # Log transformations are highly useful for skewed data like consumption
    # We add 1 to avoid log(0)
    sns.histplot(np.log10(df['cons_12m'] + 1), bins=30, kde=True, ax=axes[0, 0], color=PRIMARY_COLOR)
    axes[0, 0].set_title('Distribution of 12-Month Electricity Cons (Log10)', weight='bold')
    axes[0, 0].set_xlabel('Log10(Electricity Cons in kWh + 1)')
    axes[0, 0].set_ylabel('Density')
    
    # Tenure
    sns.histplot(df['num_years_antig'], bins=15, kde=True, ax=axes[0, 1], color=PRIMARY_COLOR)
    axes[0, 1].set_title('Distribution of Client Antiquity (Tenure)', weight='bold')
    axes[0, 1].set_xlabel('Number of Years')
    axes[0, 1].set_ylabel('Density')
    
    # Net Margin
    sns.histplot(df['net_margin'], bins=30, kde=True, ax=axes[1, 0], color=PRIMARY_COLOR)
    axes[1, 0].set_title('Distribution of Net Margin', weight='bold')
    axes[1, 0].set_xlabel('Net Margin ($)')
    axes[1, 0].set_ylabel('Density')
    
    # Max Power
    sns.histplot(df['pow_max'], bins=30, kde=True, ax=axes[1, 1], color=PRIMARY_COLOR)
    axes[1, 1].set_title('Distribution of Subscribed Power (Max Power)', weight='bold')
    axes[1, 1].set_xlabel('Subscribed Power (kW)')
    axes[1, 1].set_ylabel('Density')
    
    plt.suptitle('Univariate Distributions of Key Numerical Metrics', weight='bold', y=0.98, fontsize=16)
    plt.tight_layout()
    plt.savefig('plots/numerical_distributions.png', dpi=300)
    plt.close()
    print("- Saved: plots/numerical_distributions.png")
    
    # 4. Boxplots of Key Features by Churn (Bivariate)
    fig, axes = plt.subplots(2, 2, figsize=(14, 12))
    
    # Cons_12m by Churn (using log scale for visualization due to severe outliers)
    sns.boxplot(x='churn', y=np.log10(df['cons_12m'] + 1), data=df, ax=axes[0, 0], palette=PALETTE)
    axes[0, 0].set_title('Electricity Consumption (Log10) by Churn', weight='bold')
    axes[0, 0].set_xlabel('Churn Status (0 = Retained, 1 = Churned)')
    axes[0, 0].set_ylabel('Log10(Electricity Cons + 1)')
    
    # Tenure by Churn
    sns.boxplot(x='churn', y='num_years_antig', data=df, ax=axes[0, 1], palette=PALETTE)
    axes[0, 1].set_title('Customer Tenure by Churn', weight='bold')
    axes[0, 1].set_xlabel('Churn Status (0 = Retained, 1 = Churned)')
    axes[0, 1].set_ylabel('Number of Years')
    
    # Net Margin by Churn (zoomed in to 95th percentile to avoid outlier compression)
    margin_limit = df['net_margin'].quantile(0.95)
    sns.boxplot(x='churn', y='net_margin', data=df[df['net_margin'] <= margin_limit], ax=axes[1, 0], palette=PALETTE)
    axes[1, 0].set_title('Net Margin by Churn (filtered <= 95th percentile)', weight='bold')
    axes[1, 0].set_xlabel('Churn Status (0 = Retained, 1 = Churned)')
    axes[1, 0].set_ylabel('Net Margin ($)')
    
    # Subscribed Power by Churn
    sns.boxplot(x='churn', y='pow_max', data=df, ax=axes[1, 1], palette=PALETTE)
    axes[1, 1].set_title('Subscribed Power by Churn', weight='bold')
    axes[1, 1].set_xlabel('Churn Status (0 = Retained, 1 = Churned)')
    axes[1, 1].set_ylabel('Subscribed Power (kW)')
    
    plt.suptitle('Bivariate Relationship of Key Metrics vs Churn (Boxplots)', weight='bold', y=0.98, fontsize=16)
    plt.tight_layout()
    plt.savefig('plots/key_features_boxplots.png', dpi=300)
    plt.close()
    print("- Saved: plots/key_features_boxplots.png")
    
    # 5. Correlation Heatmap (Multivariate)
    plt.figure(figsize=(14, 12))
    # Select variables of interest to make the correlation matrix readable
    key_vars = [
        'churn', 'cons_12m', 'cons_gas_12m', 'cons_last_month', 
        'forecast_cons_12m', 'forecast_cons_year', 'forecast_meter_rent_12m', 
        'forecast_price_energy_off_peak', 'forecast_price_energy_peak', 
        'forecast_price_pow_off_peak', 'net_margin', 'pow_max', 
        'num_years_antig', 'margin_gross_pow_ele', 'margin_net_pow_ele'
    ]
    corr_matrix = df[key_vars].corr()
    
    # Mask for upper triangle
    mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
    
    sns.heatmap(corr_matrix, mask=mask, annot=True, fmt=".2f", cmap="mako", 
                vmin=-1, vmax=1, center=0, square=True, linewidths=.5, 
                cbar_kws={"shrink": .8}, annot_kws={"size": 9})
    plt.title('Correlation Matrix of Key Numerical Variables & Churn', fontsize=16, weight='bold', pad=20)
    plt.xticks(rotation=45, ha='right')
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig('plots/correlation_heatmap.png', dpi=300)
    plt.close()
    print("- Saved: plots/correlation_heatmap.png")
    
    # 6. Scatter Plot (Bivariate relationship between variables colored by churn)
    plt.figure(figsize=(10, 7))
    # Scatter plot of Net Margin vs Log10(Electricity Cons) colored by Churn
    sns.scatterplot(x=np.log10(df['cons_12m'] + 1), y='net_margin', hue='churn', 
                    data=df[df['net_margin'] <= df['net_margin'].quantile(0.99)], 
                    palette=PALETTE, alpha=0.6, edgecolor='none')
    plt.title('Customer Margin vs. Electricity Consumption (Log10)', fontsize=14, weight='bold', pad=15)
    plt.xlabel('Log10(12-Month Electricity Consumption in kWh + 1)', labelpad=10)
    plt.ylabel('Net Margin ($) - Filtered to 99th Percentile', labelpad=10)
    plt.legend(title='Churn Status (1 = Churned)', title_fontsize=11, loc='upper left')
    plt.tight_layout()
    plt.savefig('plots/consumption_vs_margin_scatter.png', dpi=300)
    plt.close()
    print("- Saved: plots/consumption_vs_margin_scatter.png")
    
    print("All visualizations successfully created in the 'plots/' directory.\n")

if __name__ == "__main__":
    import sys
    # Redirect stdout to a text file for capturing numerical calculations
    original_stdout = sys.stdout
    log_filepath = "eda_calculations_log.txt"
    
    with open(log_filepath, "w") as f:
        sys.stdout = f
        
        # Load
        df = load_data("customer_data.csv")
        
        # 1. Overview
        num_cols, cat_cols = dataset_overview(df)
        
        # 2. Quality
        data_quality_assessment(df)
        
        # 3. Statistical Analysis
        statistical_analysis(df, num_cols)
        
        # 4. Univariate Analysis
        univariate_analysis(df, num_cols, cat_cols)
        
        # 5. Outliers
        outlier_detection(df, num_cols)
        
        # 6. Bivariate & Multivariate
        bivariate_and_multivariate_analysis(df, num_cols)
        
        # 7. Visualizations
        generate_visualizations(df)
        
    sys.stdout = original_stdout
    print(f"EDA analysis run completed successfully. Detailed logs are written to {log_filepath}.")
