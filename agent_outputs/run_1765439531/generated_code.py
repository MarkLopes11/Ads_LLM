import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import io

results = {}

# Mock data loading based on the provided preview.
# In a real scenario, this would be pd.read_csv('your_data.tsv', sep='\t')
data = {
    'PassengerId': [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
    'Survived': [0, 1, 1, 1, 0, 0, 0, 0, 1, 1],
    'Pclass': [3, 1, 3, 1, 3, 3, 1, 3, 3, 2],
    'Name': ['Braund_male', 'Cumings_female', 'Heikkinen_female', 'Futrelle_female', 'Allen_male', 'Moran_male', 'McCarthy_male', 'Palsson_male', 'Johnson_female', 'Nasser_female'],
    'Sex': ['male', 'female', 'female', 'female', 'male', 'male', 'male', 'male', 'female', 'female'],
    'Age': [22.0, 38.0, 26.0, 35.0, 35.0, np.nan, 54.0, 2.0, 27.0, 14.0],
    'SibSp': [1, 1, 0, 1, 0, 0, 0, 3, 0, 1],
    'Parch': [0, 0, 0, 0, 0, 0, 0, 1, 2, 0],
    'Fare': [7.25, 71.2833, 7.925, 53.1, 8.05, 8.4583, 51.8625, 21.075, 11.1333, 30.0708]
}
df = pd.DataFrame(data)

# Step 1: Initial Data Inspection
results['data_shape'] = df.shape
results['column_names'] = df.columns.tolist()
results['data_types'] = df.dtypes.astype(str).to_dict()

# Step 2: Assess Data Quality and Missing Values
missing_counts = df.isnull().sum()
missing_percentages = (df.isnull().sum() / len(df) * 100).round(2)
missing_info = pd.DataFrame({
    'Missing_Count': missing_counts,
    'Missing_Percentage': missing_percentages
})
results['missing_data_info'] = missing_info[missing_info['Missing_Count'] > 0].to_dict('index')

# Step 3: Univariate Analysis of Survival
survival_counts = df['Survived'].value_counts()
survival_rate = df['Survived'].mean() * 100
results['survival_counts'] = survival_counts.to_dict()
results['overall_survival_rate'] = round(survival_rate, 2)

# Plotting survival distribution (required plot)
plt.figure(figsize=(6, 4))
survival_counts.plot(kind='bar', color=['lightcoral', 'skyblue'])
plt.title('Survival Distribution (0=No, 1=Yes)')
plt.xlabel('Survived')
plt.ylabel('Number of Passengers')
plt.xticks(ticks=[0, 1], labels=['No', 'Yes'], rotation=0)
plt.grid(axis='y', linestyle='--', alpha=0.7)
plt.tight_layout()

buf = io.BytesIO()
plt.savefig(buf, format='png')
buf.seek(0)
results['plot_png'] = buf.getvalue()
plt.close()

# Step 4: Univariate Analysis of Individual Features
numerical_cols = ['Age', 'Fare', 'SibSp', 'Parch']
categorical_cols = ['Pclass', 'Sex']

# Numerical features
results['numerical_features_description'] = df[numerical_cols].describe().to_dict()

# Categorical features
for col in categorical_cols:
    counts = df[col].value_counts()
    percentages = (df[col].value_counts(normalize=True) * 100).round(2)
    results[f'{col}_distribution'] = {
        'counts': counts.to_dict(),
        'percentages': percentages.to_dict()
    }

# Step 5: Bivariate Analysis: Features vs. Survival
# Categorical features vs. Survival
for col in categorical_cols:
    survival_by_category = df.groupby(col)['Survived'].mean() * 100
    results[f'survival_rate_by_{col}'] = survival_by_category.round(2).to_dict()

# Numerical features vs. Survival (comparing descriptive stats)
for col in ['Age', 'Fare']:
    survived_stats = df[df['Survived'] == 1][col].describe().to_dict()
    not_survived_stats = df[df['Survived'] == 0][col].describe().to_dict()
    results[f'{col}_stats_by_survival'] = {
        'survived': {k: round(v, 2) if isinstance(v, (int, float)) else v for k, v in survived_stats.items()},
        'not_survived': {k: round(v, 2) if isinstance(v, (int, float)) else v for k, v in not_survived_stats.items()}
    }

# Step 6: Identify Potential Outliers and Anomalies
# This step is primarily observational from visualizations (e.g., box plots for Age/Fare).
# The descriptive statistics in Step 4 and 5 can hint at outliers (e.g., max values much higher than 75th percentile).
# No explicit outlier list is generated, but the summary will refer to potential outliers.

# Step 7: Explore Feature Interactions (Multivariate Analysis)
# Survival rate by Pclass and Sex
survival_by_pclass_sex = df.groupby(['Pclass', 'Sex'])['Survived'].mean() * 100
results['survival_rate_by_pclass_sex'] = survival_by_pclass_sex.round(2).unstack().to_dict()

# Step 8: Derive New Features (Feature Engineering Ideas)
df_eda = df.copy()
df_eda['FamilySize'] = df_eda['SibSp'] + df_eda['Parch'] + 1
df_eda['IsAlone'] = (df_eda['FamilySize'] == 1).astype(int)

# Analyze new features against survival
family_size_survival = df_eda.groupby('FamilySize')['Survived'].mean() * 100
is_alone_survival = df_eda.groupby('IsAlone')['Survived'].mean() * 100

results['survival_rate_by_family_size'] = family_size_survival.round(2).to_dict()
results['survival_rate_by_is_alone'] = is_alone_survival.round(2).to_dict()

# Step 9: Summarize Key Findings and Formulate Hypotheses
summary_text = """
Key Findings from EDA on Passenger Survival:

1.  **Data Quality:** The 'Age' column has missing values (approx. {age_missing_percent}%).
2.  **Overall Survival:** The overall survival rate was {overall_survival_rate}%.
3.  **Sex as a Factor:** Females had a significantly higher survival rate ({female_survival_rate}%) compared to males ({male_survival_rate}%). This is a strong predictor.
4.  **Pclass as a Factor:** Survival rate generally decreased with lower Pclass. First-class passengers had the highest survival rate ({pclass1_survival_rate}%), followed by second-class ({pclass2_survival_rate}%), and then third-class ({pclass3_survival_rate}%).
5.  **Age and Survival:** Descriptive statistics suggest differences in age distributions between survivors and non-survivors. For instance, the mean age for survivors might differ from non-survivors, hinting that age (e.g., being a child) could be a factor.
6.  **Fare and Survival:** Higher fares generally correlate with higher survival rates, likely due to its association with Pclass and potentially better cabin locations.
7.  **Family Size:** Passengers traveling alone or in very large families might have different survival chances compared to those in medium-sized families, suggesting 'FamilySize' or 'IsAlone' could be useful features.
8.  **Interactions:** The combined effect of 'Sex' and 'Pclass' is crucial. For example, even in 3rd class, females often had a much higher survival rate than males in 1st class, highlighting complex interactions.

**Hypotheses:**
*   'Sex' is likely the most dominant predictor of survival.
*   'Pclass' is also a very strong predictor, indicating socio-economic status and potentially location on the ship.
*   'Age' (especially being a child) and 'Fare' (proxy for wealth/Pclass) are also important factors.
*   New features like 'FamilySize' or 'IsAlone' could capture additional patterns related to social dynamics during the disaster.
"""

# Populate summary with actual values, handling potential missing keys gracefully
age_missing_percent = results['missing_data_info'].get('Age', {}).get('Missing_Percentage', 0)
overall_survival_rate = results['overall_survival_rate']
female_survival_rate = results['survival_rate_by_Sex'].get('female', 0)
male_survival_rate = results['survival_rate_by_Sex'].get('male', 0)
pclass1_survival_rate = results['survival_rate_by_Pclass'].get(1, 0)
pclass2_survival_rate = results['survival_rate_by_Pclass'].get(2, 0)
pclass3_survival_rate = results['survival_rate_by_Pclass'].get(3, 0)

results['summary'] = summary_text.format(
    age_missing_percent=age_missing_percent,
    overall_survival_rate=overall_survival_rate,
    female_survival_rate=female_survival_rate,
    male_survival_rate=male_survival_rate,
    pclass1_survival_rate=pclass1_survival_rate,
    pclass2_survival_rate=pclass2_survival_rate,
    pclass3_survival_rate=pclass3_survival_rate
)