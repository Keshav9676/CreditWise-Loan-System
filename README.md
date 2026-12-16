# CreditWise – Loan Approval Prediction

## Overview

CreditWise is a Machine Learning project that predicts whether a loan application is likely to be approved or rejected based on an applicant's financial details, credit history, employment status, and personal information.

The project explores data preprocessing, Exploratory Data Analysis (EDA), feature encoding, feature engineering, model training, and evaluation. It also includes an interactive **Streamlit web application** where users can compare models and generate predictions for individual or multiple applicants.

## Objectives

- Analyze applicant financial and personal information.
- Handle missing values and prepare data for machine learning.
- Explore relationships between applicant attributes and loan approval.
- Train and compare multiple classification algorithms.
- Build an interactive application for loan approval predictions.

## Dataset

The project uses `loan_approval_data.csv`, containing **1,000 records and 20 columns**.

### Key Features

| Feature | Description |
|---|---|
| Applicant_Income | Applicant's income |
| Coapplicant_Income | Co-applicant's income |
| Employment_Status | Employment category |
| Age | Applicant's age |
| Marital_Status | Marital status |
| Dependents | Number of dependents |
| Credit_Score | Applicant's credit score |
| Existing_Loans | Number of existing loans |
| DTI_Ratio | Debt-to-income ratio |
| Savings | Applicant's savings |
| Collateral_Value | Value of collateral |
| Loan_Amount | Requested loan amount |
| Loan_Term | Loan repayment period |
| Loan_Purpose | Purpose of the loan |
| Property_Area | Applicant's property area |
| Education_Level | Education qualification |
| Gender | Applicant's gender |
| Employer_Category | Employer classification |

**Target Variable:** `Loan_Approved`

- `Yes` – Loan approved
- `No` – Loan not approved

`Applicant_ID` is excluded from model training.

## Technologies Used

- **Programming Language:** Python
- **Data Manipulation:** Pandas, NumPy
- **Data Visualization:** Matplotlib, Seaborn
- **Machine Learning:** Scikit-learn
- **Web Application:** Streamlit
- **Development Environment:** Jupyter Notebook, VS Code

## Project Workflow

### 1. Data Loading
- Imported the dataset using Pandas.
- Examined dataset structure, data types, and statistical summaries.

### 2. Data Preprocessing
- Identified missing values.
- Applied mean imputation to numerical columns.
- Applied most-frequent imputation to categorical columns.
- Removed the `Applicant_ID` column.

### 3. Exploratory Data Analysis (EDA)

Performed EDA to understand the dataset and identify patterns using:

- Loan approval distribution.
- Categorical feature analysis.
- Applicant and co-applicant income distributions.
- Box plots for detecting potential outliers.
- Credit score and income comparisons.
- Correlation heatmap.

### 4. Feature Encoding

Applied encoding techniques to convert categorical data into numerical format:

- **Label Encoding:** Used for `Education_Level` and the target variable.
- **One-Hot Encoding:** Used for nominal categorical features with `drop='first'`.

### 5. Feature Engineering

Created additional features to improve the representation of applicant information:

- `DTI_Ratio_sq` – Squared debt-to-income ratio.
- `Credit_Score_sq` – Squared credit score.
- `Applicant_Income_log` – Log-transformed applicant income.

The original `Credit_Score` and `DTI_Ratio` features were removed after creating their squared versions.

### 6. Feature Scaling

- Used StandardScaler to standardize numerical model inputs.
- Split the dataset into training and testing sets.
- Used an 80:20 train-test split with `random_state=42`.
- Fitted the scaler only on training data to avoid data leakage.

### 7. Model Training

Trained and compared three classification algorithms:

| Algorithm | Description |
|---|---|
| Logistic Regression | Linear classification algorithm |
| K-Nearest Neighbors (KNN) | Distance-based classification algorithm |
| Gaussian Naive Bayes | Probabilistic classification algorithm |

### 8. Model Evaluation

Evaluated the models using:

- Accuracy
- Precision
- Recall
- F1-Score
- Confusion Matrix

The models are compared to understand their classification performance.

## Streamlit Web Application

The project includes an interactive Streamlit application (`app.py`).

### Application Features

- **Automatic Model Training:** Models are trained directly when the application starts.
- **Model Comparison:** Compare Logistic Regression, KNN, and Gaussian Naive Bayes.
- **Performance Metrics:** View accuracy, precision, recall, and F1-score.
- **Confusion Matrices:** Examine classification results for each model.
- **Individual Prediction:** Enter applicant details and get predictions from all three models.
- **Batch Prediction:** Upload a CSV file to generate predictions for multiple applicants.
- **Download Results:** Export batch predictions as a CSV file.
- **Optional Dataset Upload:** Upload another compatible training dataset through the sidebar.

**Note:** The application does not require pre-trained `.pkl` files. It performs preprocessing and model training when launched, and caches the trained models during the Streamlit session.

## Project Structure

```text
CreditWise/
│
├── app.py
│
├── credit_wise.ipynb
│
├── loan_approval_data.csv
│
├── README.md
│
└── requirements.txt
```

## Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/your-username/your-repository-name.git
```

### 2. Navigate to the Project Directory

```bash
cd your-repository-name
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

If you do not have a `requirements.txt` file, install the packages manually:

```bash
pip install streamlit pandas numpy scikit-learn matplotlib seaborn
```

### 4. Run the Streamlit Application

```bash
streamlit run app.py
```

The application will open in your default web browser.

**Important:** Keep `app.py` and `loan_approval_data.csv` in the same directory when using the default dataset option.

## Batch Prediction Input

For batch predictions, upload a CSV containing the applicant feature columns used during training.

The uploaded file should contain the required applicant information, such as income, credit score, employment status, loan amount, and other relevant features.

The `Loan_Approved` target column is not required.

The application generates predictions from all three models and allows you to download the results.

## Future Improvements

- Hyperparameter tuning for improved model performance.
- Cross-validation for more reliable model evaluation.
- Advanced feature selection techniques.
- Improved model interpretability using SHAP.
- Deployment on a cloud hosting platform.
- More comprehensive validation and fairness analysis.

## Disclaimer

This project is developed for educational and learning purposes. Its predictions are based on the supplied dataset and trained machine learning models.

**The predictions should not be used as actual financial or lending decisions.**

## Author

**Keshav Kumar**

B.Tech – Computer Science and Engineering (Data Science)

---

If you find this project useful, consider giving the repository a ⭐.

