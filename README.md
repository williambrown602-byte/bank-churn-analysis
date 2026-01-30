# Bank Customer Churn Prediction

A machine learning project that predicts customer churn for a banking institution using various classification algorithms and comprehensive feature engineering.

## Overview

This project analyzes bank customer data to predict which customers are likely to churn (leave the bank). The model uses demographic information, account details, and behavioral patterns to identify at-risk customers, enabling proactive retention strategies.

## Key Features

- **Comprehensive EDA**: In-depth exploratory data analysis with visualizations
- **Feature Engineering**: Created meaningful features including:
  - Balance per product ratio
  - Salary to balance ratio
  - Age and tenure groupings
  - High balance flags
- **Multiple ML Models**: Comparison of 5 different algorithms:
  - Logistic Regression
  - Random Forest
  - Gradient Boosting
  - AdaBoost
  - Support Vector Classifier (SVC)
- **Production-Ready Pipeline**: Complete preprocessing and model pipeline for deployment
- **Model Interpretability**: Feature importance analysis for business insights

## Tech Stack

- **Python 3.x**
- **Data Processing**: pandas, numpy
- **Visualization**: matplotlib, seaborn
- **Machine Learning**: scikit-learn
- **Model Persistence**: joblib

## Project Structure

```
Churn_data/
├── churn python script.py          # Main analysis script
├── Untitled-1.ipynb                # Jupyter notebook with analysis
├── Bank Customer Churn Prediction.csv.xlsx  # Dataset (~10K+ customers)
├── best_churn_model_pipeline.pkl   # Trained model pipeline
└── README.md                        # This file
```

## Dataset

The dataset contains approximately 10,000 bank customer records with the following features:

**Demographics**:
- Customer ID
- Age
- Gender
- Country

**Account Information**:
- Credit score
- Account tenure
- Account balance
- Number of products
- Credit card ownership
- Active membership status
- Estimated salary

**Target Variable**:
- Churn (0 = retained, 1 = churned)

## Methodology

### 1. Data Exploration
- Statistical summary and distribution analysis
- Missing value assessment
- Target variable balance check
- Correlation analysis

### 2. Feature Engineering
Created additional features to improve model performance:
- `balance_per_product`: Average balance per product owned
- `salary_balance_ratio`: Ratio of salary to account balance
- `age_group`: Categorical age brackets
- `tenure_bucket`: Tenure groupings
- `high_balance`: Binary flag for high-value customers

### 3. Model Training
- Train/test split (80/20) with stratification
- 5-fold cross-validation for model selection
- ROC AUC as primary evaluation metric
- Comprehensive performance metrics on test set

### 4. Model Evaluation
Models evaluated using:
- Accuracy
- Precision
- Recall
- F1-Score
- ROC AUC
- Confusion Matrix
- Feature Importance (for tree-based models)

## Results

The best performing model was selected based on cross-validated ROC AUC scores. The final model demonstrates strong predictive performance with balanced precision and recall, making it suitable for production deployment.

## Installation

1. Clone the repository
```bash
git clone <repository-url>
cd Churn_data
```

2. Install required packages
```bash
pip install pandas numpy matplotlib seaborn scikit-learn joblib openpyxl
```

## Usage

### Training the Model

Run the complete analysis:
```bash
python "churn python script.py"
```

Or open the Jupyter notebook:
```bash
jupyter notebook "Untitled-1.ipynb"
```

### Making Predictions

Load the trained pipeline and make predictions on new customers:

```python
import joblib
import pandas as pd

# Load the saved pipeline
pipeline = joblib.load('best_churn_model_pipeline.pkl')

# Prepare new customer data
new_customer = pd.DataFrame([{
    'credit_score': 650,
    'country': 'France',
    'gender': 'Male',
    'age': 40,
    'tenure': 3,
    'balance': 50000.0,
    'products_number': 2,
    'credit_card': 1,
    'active_member': 1,
    'estimated_salary': 60000.0,
    # Add engineered features...
}])

# Predict
churn_probability = pipeline.predict_proba(new_customer)[0, 1]
print(f"Churn Probability: {churn_probability:.2%}")
```

## Key Insights

Through exploratory data analysis, several factors were identified as strong indicators of churn:

- **Age**: Older customers show different churn patterns
- **Active Membership**: Active members have lower churn rates
- **Number of Products**: Customers with multiple products tend to be more loyal
- **Geography**: Churn rates vary significantly by country
- **Balance**: Account balance shows complex relationships with churn

## Future Improvements

- Implement SMOTE or other techniques to handle class imbalance
- Hyperparameter tuning for optimal model performance
- Additional feature engineering (recency, frequency, monetary patterns)
- Model deployment as REST API
- Real-time prediction dashboard
- A/B testing framework for retention strategies

## License

This project is available for educational and portfolio purposes.

## Contact

For questions or collaboration opportunities, please reach out via GitHub or LinkedIn.
