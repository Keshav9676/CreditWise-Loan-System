import streamlit as st
import pandas as pd
import numpy as np

from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

st.set_page_config(page_title="CreditWise | Loan Approval", page_icon="💳", layout="wide")

st.title("CreditWise — Loan Approval Prediction")
st.caption("Compare three machine-learning models trained using the feature-engineering workflow from the notebook.")

DATA_PATH = "loan_approval_data.csv"
TARGET = "Loan_Approved"
NUMERIC_COLS = [
    "Applicant_Income", "Coapplicant_Income", "Age", "Dependents",
    "Credit_Score", "Existing_Loans", "DTI_Ratio", "Savings",
    "Collateral_Value", "Loan_Amount", "Loan_Term"
]
CATEGORICAL_COLS = [
    "Employment_Status", "Marital_Status", "Loan_Purpose",
    "Property_Area", "Gender", "Employer_Category"
]
REQUIRED_FEATURES = NUMERIC_COLS + ["Education_Level"] + CATEGORICAL_COLS

@st.cache_resource(show_spinner="Training the models from your dataset...")
def train_models(csv_bytes):
    from io import BytesIO
    raw = pd.read_csv(BytesIO(csv_bytes))

    missing = [c for c in REQUIRED_FEATURES + [TARGET] if c not in raw.columns]
    if missing:
        raise ValueError("Dataset is missing required columns: " + ", ".join(missing))

    # Match the notebook's preprocessing: mean imputation for numeric data,
    # most-frequent imputation for categorical data, and drop Applicant_ID.
    data = raw.copy()
    y_raw = data[TARGET].copy()
    data = data.drop(columns=[TARGET, "Applicant_ID"], errors="ignore")

    numeric_imputer = SimpleImputer(strategy="mean")
    data[NUMERIC_COLS] = numeric_imputer.fit_transform(data[NUMERIC_COLS])

    cat_imputer = SimpleImputer(strategy="most_frequent")
    data[CATEGORICAL_COLS + ["Education_Level"]] = cat_imputer.fit_transform(
        data[CATEGORICAL_COLS + ["Education_Level"]]
    )

    # The notebook uses LabelEncoder for Education_Level and OneHotEncoder
    # (drop='first') for the nominal categorical columns.
    education_encoder = LabelEncoder()
    data["Education_Level"] = education_encoder.fit_transform(
        data["Education_Level"].astype(str)
    )

    onehot = OneHotEncoder(
        drop="first", sparse_output=False, handle_unknown="ignore"
    )
    encoded = onehot.fit_transform(data[CATEGORICAL_COLS].astype(str))
    encoded_df = pd.DataFrame(
        encoded,
        columns=onehot.get_feature_names_out(CATEGORICAL_COLS),
        index=data.index
    )
    X = pd.concat(
        [data.drop(columns=CATEGORICAL_COLS), encoded_df],
        axis=1
    )

    # Notebook feature engineering.
    X["DTI_Ratio_sq"] = X["DTI_Ratio"] ** 2
    X["Credit_Score_sq"] = X["Credit_Score"] ** 2
    X["Applicant_Income_log"] = np.log1p(X["Applicant_Income"])
    X = X.drop(columns=["Credit_Score", "DTI_Ratio"])

    # Keep rows with a known target; target values are No/Yes in this dataset.
    valid_target = y_raw.notna()
    X = X.loc[valid_target].copy()
    y_raw = y_raw.loc[valid_target].astype(str)

    target_encoder = LabelEncoder()
    y = target_encoder.fit_transform(y_raw)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    models = {
        "Logistic Regression": LogisticRegression(),
        "KNN": KNeighborsClassifier(n_neighbors=5),
        "Gaussian Naive Bayes": GaussianNB()
    }

    metrics = {}
    fitted_models = {}
    for name, model in models.items():
        model.fit(X_train_scaled, y_train)
        pred = model.predict(X_test_scaled)
        fitted_models[name] = model
        metrics[name] = {
            "Accuracy": accuracy_score(y_test, pred),
            "Precision": precision_score(y_test, pred, zero_division=0),
            "Recall": recall_score(y_test, pred, zero_division=0),
            "F1-score": f1_score(y_test, pred, zero_division=0),
            "Confusion matrix": confusion_matrix(y_test, pred)
        }

    artifacts = {
        "models": fitted_models,
        "metrics": metrics,
        "numeric_imputer": numeric_imputer,
        "cat_imputer": cat_imputer,
        "education_encoder": education_encoder,
        "onehot": onehot,
        "scaler": scaler,
        "feature_columns": X.columns.tolist(),
        "target_encoder": target_encoder,
        "training_rows": len(X),
        "test_rows": len(X_test),
        "raw": raw
    }
    return artifacts


def prepare_input(input_df, artifacts):
    """Apply the exact fitted preprocessing and feature engineering to new rows."""
    data = input_df.copy()

    missing = [c for c in REQUIRED_FEATURES if c not in data.columns]
    if missing:
        raise ValueError("Input is missing columns: " + ", ".join(missing))

    data = data[REQUIRED_FEATURES].copy()
    data[NUMERIC_COLS] = artifacts["numeric_imputer"].transform(data[NUMERIC_COLS])
    data[CATEGORICAL_COLS + ["Education_Level"]] = artifacts["cat_imputer"].transform(
        data[CATEGORICAL_COLS + ["Education_Level"]]
    )

    known_education = set(artifacts["education_encoder"].classes_)
    data["Education_Level"] = data["Education_Level"].astype(str).where(
        data["Education_Level"].astype(str).isin(known_education),
        artifacts["education_encoder"].classes_[0]
    )
    data["Education_Level"] = artifacts["education_encoder"].transform(
        data["Education_Level"].astype(str)
    )

    encoded = artifacts["onehot"].transform(data[CATEGORICAL_COLS].astype(str))
    encoded_df = pd.DataFrame(
        encoded,
        columns=artifacts["onehot"].get_feature_names_out(CATEGORICAL_COLS),
        index=data.index
    )
    X_new = pd.concat([data.drop(columns=CATEGORICAL_COLS), encoded_df], axis=1)

    X_new["DTI_Ratio_sq"] = X_new["DTI_Ratio"] ** 2
    X_new["Credit_Score_sq"] = X_new["Credit_Score"] ** 2
    X_new["Applicant_Income_log"] = np.log1p(X_new["Applicant_Income"])
    X_new = X_new.drop(columns=["Credit_Score", "DTI_Ratio"])

    X_new = X_new.reindex(columns=artifacts["feature_columns"], fill_value=0)
    return artifacts["scaler"].transform(X_new)


# Dataset selection
with st.sidebar:
    st.header("Dataset")
    uploaded_training_file = st.file_uploader(
        "Upload training CSV (optional)", type=["csv"], key="training_csv"
    )
    st.caption(
        "By default, the app reads loan_approval_data.csv from the same folder as app.py."
    )

try:
    if uploaded_training_file is not None:
        csv_bytes = uploaded_training_file.getvalue()
    else:
        with open(DATA_PATH, "rb") as f:
            csv_bytes = f.read()

    artifacts = train_models(csv_bytes)
except FileNotFoundError:
    st.error("Could not find loan_approval_data.csv. Keep it in the same folder as app.py or upload it in the sidebar.")
    st.stop()
except Exception as exc:
    st.error(f"Could not prepare the dataset or train the models: {exc}")
    st.stop()

st.success(
    f"Models trained successfully on {artifacts['training_rows']:,} records "
    f"({artifacts['test_rows']:,} test records)."
)

# Model comparison
st.subheader("Model Performance Comparison")
comparison = pd.DataFrame({
    name: {metric: values[metric] for metric in ["Accuracy", "Precision", "Recall", "F1-score"]}
    for name, values in artifacts["metrics"].items()
}).T
st.dataframe(
    comparison.style.format("{:.2%}"),
    use_container_width=True
)

best_model = max(
    artifacts["metrics"],
    key=lambda name: artifacts["metrics"][name]["Accuracy"]
)
c1, c2, c3 = st.columns(3)
for col, (name, values) in zip([c1, c2, c3], artifacts["metrics"].items()):
    col.metric(name, f"{values['Accuracy']:.1%} accuracy")
st.info(f"Best model on this train/test split by accuracy: **{best_model}**")

with st.expander("View confusion matrices"):
    cols = st.columns(3)
    for col, (name, values) in zip(cols, artifacts["metrics"].items()):
        with col:
            st.markdown(f"**{name}**")
            cm = pd.DataFrame(
                values["Confusion matrix"],
                index=["Actual No", "Actual Yes"],
                columns=["Predicted No", "Predicted Yes"]
            )
            st.dataframe(cm, use_container_width=True)

st.divider()
st.subheader("Predict for a New Applicant")
st.write("Enter applicant details below. All three models will return a prediction.")

raw_df = artifacts["raw"]
numeric_defaults = raw_df[NUMERIC_COLS].median(numeric_only=True)
category_options = {}
for col in CATEGORICAL_COLS + ["Education_Level"]:
    vals = raw_df[col].dropna().astype(str).unique().tolist()
    category_options[col] = sorted(vals)

with st.form("applicant_form"):
    st.markdown("**Financial details**")
    a, b, c = st.columns(3)
    with a:
        applicant_income = st.number_input("Applicant income", min_value=0.0, value=float(numeric_defaults["Applicant_Income"]), step=500.0)
        coapplicant_income = st.number_input("Co-applicant income", min_value=0.0, value=float(numeric_defaults["Coapplicant_Income"]), step=500.0)
        savings = st.number_input("Savings", min_value=0.0, value=float(numeric_defaults["Savings"]), step=500.0)
        collateral_value = st.number_input("Collateral value", min_value=0.0, value=float(numeric_defaults["Collateral_Value"]), step=500.0)
    with b:
        loan_amount = st.number_input("Loan amount", min_value=0.0, value=float(numeric_defaults["Loan_Amount"]), step=500.0)
        loan_term = st.selectbox("Loan term (months)", options=[12, 24, 36, 48, 60, 72, 84], index=3)
        credit_score = st.number_input("Credit score", min_value=300.0, max_value=900.0, value=float(numeric_defaults["Credit_Score"]), step=1.0)
        dti_ratio = st.number_input("DTI ratio", min_value=0.0, max_value=1.0, value=float(numeric_defaults["DTI_Ratio"]), step=0.01, format="%.2f")
    with c:
        age = st.number_input("Age", min_value=18, max_value=100, value=int(numeric_defaults["Age"]), step=1)
        dependents = st.number_input("Dependents", min_value=0, max_value=20, value=int(numeric_defaults["Dependents"]), step=1)
        existing_loans = st.number_input("Existing loans", min_value=0, max_value=20, value=int(numeric_defaults["Existing_Loans"]), step=1)

    st.markdown("**Applicant profile**")
    d, e, f = st.columns(3)
    with d:
        employment = st.selectbox("Employment status", category_options["Employment_Status"])
        marital = st.selectbox("Marital status", category_options["Marital_Status"])
        education = st.selectbox("Education level", category_options["Education_Level"])
    with e:
        purpose = st.selectbox("Loan purpose", category_options["Loan_Purpose"])
        property_area = st.selectbox("Property area", category_options["Property_Area"])
    with f:
        gender = st.selectbox("Gender", category_options["Gender"])
        employer = st.selectbox("Employer category", category_options["Employer_Category"])

    submitted = st.form_submit_button("Predict Loan Approval", type="primary", use_container_width=True)

if submitted:
    applicant = pd.DataFrame([{
        "Applicant_Income": applicant_income,
        "Coapplicant_Income": coapplicant_income,
        "Employment_Status": employment,
        "Age": age,
        "Marital_Status": marital,
        "Dependents": dependents,
        "Credit_Score": credit_score,
        "Existing_Loans": existing_loans,
        "DTI_Ratio": dti_ratio,
        "Savings": savings,
        "Collateral_Value": collateral_value,
        "Loan_Amount": loan_amount,
        "Loan_Term": loan_term,
        "Loan_Purpose": purpose,
        "Property_Area": property_area,
        "Education_Level": education,
        "Gender": gender,
        "Employer_Category": employer
    }])
    try:
        transformed = prepare_input(applicant, artifacts)
        result_cols = st.columns(3)
        for col, (name, model) in zip(result_cols, artifacts["models"].items()):
            pred = model.predict(transformed)[0]
            label = artifacts["target_encoder"].inverse_transform([pred])[0]
            with col:
                if label.lower() == "yes":
                    st.success(f"**{name}**\n\nLoan Approved")
                else:
                    st.error(f"**{name}**\n\nLoan Not Approved")
    except Exception as exc:
        st.error(f"Prediction failed: {exc}")

st.divider()
st.subheader("Batch Prediction (Optional)")
st.caption("Upload a CSV containing the applicant feature columns used in the training dataset. The target column is not required.")
batch_file = st.file_uploader("Upload applicant CSV", type=["csv"], key="batch_csv")
if batch_file is not None:
    try:
        batch_df = pd.read_csv(batch_file)
        transformed_batch = prepare_input(batch_df, artifacts)
        output = batch_df.copy()
        for name, model in artifacts["models"].items():
            preds = model.predict(transformed_batch)
            output[f"{name}_Prediction"] = artifacts["target_encoder"].inverse_transform(preds)
        st.dataframe(output.head(20), use_container_width=True)
        st.download_button(
            "Download predictions CSV",
            data=output.to_csv(index=False).encode("utf-8"),
            file_name="loan_approval_predictions.csv",
            mime="text/csv"
        )
    except Exception as exc:
        st.error(f"Batch prediction failed: {exc}")

st.caption("Note: This is an educational machine-learning demo. Predictions are not actual lending decisions.")
