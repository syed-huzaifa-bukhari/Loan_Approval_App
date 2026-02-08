######################################################################################################
# Importing Libraries
######################################################################################################
import pandas as pd
import numpy as np
import streamlit as st

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

######################################################################################################
# Streamlit Page Setup
######################################################################################################
st.set_page_config(page_title="💵 Loan Approval App", layout="wide")
st.title("💵 Loan Approval Prediction")
st.caption("Machine Learning Classification App (Practice Project)")

######################################################################################################
# Load Dataset (Cached)
######################################################################################################
@st.cache_data
def load_data(path):
    return pd.read_csv(path)

######################################################################################################
# Train Model (Cached Resource)
######################################################################################################
@st.cache_resource
def train_model(df):

    target = "approved"
    drop_cols = [target]

    if "applicant_name" in df.columns:
        drop_cols.append("applicant_name")

    X = df.drop(columns=drop_cols)
    y = df[target]

    cat_cols = ["gender", "city", "employment_type", "bank"]
    num_cols = [c for c in X.columns if c not in cat_cols]

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore"))
    ])

    preprocessor = ColumnTransformer([
        ("num", numeric_pipeline, num_cols),
        ("cat", categorical_pipeline, cat_cols)
    ])

    model = LogisticRegression(max_iter=2000)

    clf = Pipeline([
        ("preprocess", preprocessor),
        ("model", model)
    ])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_test)

    metrics = {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred, zero_division=0),
        "recall": recall_score(y_test, y_pred, zero_division=0),
        "f1": f1_score(y_test, y_pred, zero_division=0),
        "confusion_matrix": confusion_matrix(y_test, y_pred).tolist()
    }

    return clf, metrics, X.columns.tolist()

######################################################################################################
# Sidebar – Load Dataset
######################################################################################################
st.sidebar.header("1️⃣ Load Dataset")

csv_path = st.sidebar.text_input("CSV Path", "loan_dataset.csv")

try:
    df = load_data(csv_path)
    st.sidebar.success(f"Loaded {len(df)} rows")
except:
    st.error("Dataset not found")
    st.stop()

######################################################################################################
# Sidebar – Train Model
######################################################################################################
st.sidebar.header("2️⃣ Train Model")

if st.sidebar.button("Train / Re-Train Model"):
    st.cache_resource.clear()

clf, metrics, feature_order = train_model(df)

######################################################################################################
# Main Layout
######################################################################################################
col1, col2 = st.columns(2)

with col1:
    st.subheader("Dataset Preview")
    st.dataframe(df.head(10), use_container_width=True)

with col2:
    st.subheader("Model Performance")

    st.metric("Accuracy", round(metrics["accuracy"], 3))
    st.metric("Precision", round(metrics["precision"], 3))
    st.metric("Recall", round(metrics["recall"], 3))
    st.metric("F1 Score", round(metrics["f1"], 3))

    cm = np.array(metrics["confusion_matrix"])
    st.write("Confusion Matrix")

    st.dataframe(
        pd.DataFrame(cm, columns=["Predicted 0", "Predicted 1"],
                     index=["Actual 0", "Actual 1"]),
        use_container_width=True
    )

st.divider()

######################################################################################################
# User Input Section
######################################################################################################
st.subheader("🔍 Try Loan Approval Prediction")

c1, c2, c3, c4 = st.columns(4)

with c1:
    name = st.text_input("Applicant Name", "Muhammad Ali")
    gender = st.selectbox("Gender", ["M", "F"])
    age = st.slider("Age", 21, 60, 30)

with c2:
    city = st.selectbox("City", sorted(df["city"].unique()))
    employment_type = st.selectbox("Employment Type", sorted(df["employment_type"].unique()))
    bank = st.selectbox("Bank", sorted(df["bank"].unique()))

with c3:
    monthly_income_pkr = st.number_input("Monthly Income (PKR)", 20000, 500000, 100000)
    credit_score = st.slider("Credit Score", 300, 900, 650)

with c4:
    loan_amount_pkr = st.number_input("Loan Amount (PKR)", 50000, 3000000, 800000)
    loan_tenure_months = st.selectbox("Tenure (Months)", [6, 12, 24, 36, 48, 60])
    existing_loans = st.selectbox("Existing Loans", [0, 1, 2, 3])
    default_history = st.selectbox("Default History", [0, 1])
    has_credit_card = st.selectbox("Has Credit Card", [0, 1])

######################################################################################################
# Prediction
######################################################################################################
input_df = pd.DataFrame([{
    "gender": gender,
    "age": age,
    "city": city,
    "employment_type": employment_type,
    "bank": bank,
    "monthly_income_pkr": monthly_income_pkr,
    "credit_score": credit_score,
    "loan_amount_pkr": loan_amount_pkr,
    "loan_tenure_months": loan_tenure_months,
    "existing_loans": existing_loans,
    "default_history": default_history,
    "has_credit_card": has_credit_card
}])[feature_order]

if st.button("Predict Loan Approval"):
    prob = clf.predict_proba(input_df)[0][1]

    if prob >= 0.5:
        st.success(f"✅ {name} – LOAN APPROVED ({prob:.2%})")
    else:
        st.error(f"❌ {name} – LOAN REJECTED ({prob:.2%})")
