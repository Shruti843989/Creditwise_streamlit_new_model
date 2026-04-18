# import streamlit as st
# import pandas as pd
# import numpy as np
# import pickle

# # LOAD SAVED ARTIFACTS
# model = pickle.load(open("models/loan_model.pkl", "rb"))
# ohe = pickle.load(open("models/ohe.pkl", "rb"))
# scaler = pickle.load(open("models/scaler.pkl", "rb"))
# num_imputer = pickle.load(open("models/num_imputer.pkl", "rb"))
# cat_imputer = pickle.load(open("models/cat_imputer.pkl", "rb"))
# model_columns = pickle.load(open("models/model_columns.pkl", "rb"))
# target_encoder = pickle.load(open("models/target_encoder.pkl", "rb"))
# edu_encoder = pickle.load(open("models/edu_encoder.pkl", "rb"))

# st.title("🏦 Loan Approval Prediction")

# # USER INPUTS

# # Numeric Inputs
# Applicant_Income = st.number_input("Applicant Income", min_value=0.0)
# Coapplicant_Income = st.number_input("Coapplicant Income", min_value=0.0)
# Age = st.number_input("Age", min_value=18.0, max_value=100.0)
# Dependents = st.number_input("Number of Dependents", min_value=0.0)
# Credit_Score = st.number_input("Credit Score", min_value=300.0, max_value=900.0)
# Existing_Loans = st.number_input("Existing Loans", min_value=0.0)
# DTI_Ratio = st.number_input("DTI Ratio", min_value=0.0)
# Savings = st.number_input("Savings Amount", min_value=0.0)
# Collateral_Value = st.number_input("Collateral Value", min_value=0.0)
# Loan_Amount = st.number_input("Loan Amount", min_value=0.0)
# Loan_Term = st.number_input("Loan Term (in months)", min_value=6.0)

# # Categorical Inputs
# Employment_Status = st.selectbox("Employment Status", ["Contract","Self-employed","Unemployed","Salaried"])
# Marital_Status = st.selectbox("Marital Status", ["Married","Single"])
# Loan_Purpose = st.selectbox("Loan Purpose", ["Education","Home","Business","Personal","Car"])
# Property_Area = st.selectbox("Property Area", ["Urban","Semiurban","Rural"])
# Education_Level = st.selectbox("Education Level", ["Graduate","Not Graduate"])
# Gender = st.selectbox("Gender", ["Male","Female"])
# Employer_Category = st.selectbox("Employer Category", ["Private","Government","Unemployed","MNC","Business"])

# # CREATE DATAFRAME
# user_data = pd.DataFrame({
#     "Applicant_Income":[Applicant_Income],
#     "Coapplicant_Income":[Coapplicant_Income],
#     "Age":[Age],
#     "Dependents":[Dependents],
#     "Credit_Score":[Credit_Score],
#     "Existing_Loans":[Existing_Loans],
#     "DTI_Ratio":[DTI_Ratio],
#     "Savings":[Savings],
#     "Collateral_Value":[Collateral_Value],
#     "Loan_Amount":[Loan_Amount],
#     "Loan_Term":[Loan_Term],
#     "Education_Level":[Education_Level],
#     "Employment_Status":[Employment_Status],
#     "Marital_Status":[Marital_Status],
#     "Loan_Purpose":[Loan_Purpose],
#     "Property_Area":[Property_Area],
#     "Gender":[Gender],
#     "Employer_Category":[Employer_Category]
# })

# # IMPUTE MISSING VALUES
# num_cols = ["Applicant_Income","Coapplicant_Income","Age","Dependents","Credit_Score",
#             "Existing_Loans","DTI_Ratio","Savings","Collateral_Value","Loan_Amount","Loan_Term"]

# cat_cols = ["Education_Level","Employment_Status","Marital_Status","Loan_Purpose",
#             "Property_Area","Gender","Employer_Category"]

# # Separate numeric and categorical
# user_num = user_data[num_cols]
# user_cat = user_data[cat_cols]

# # Transform using numpy arrays to avoid feature name check errors
# user_num_imputed = pd.DataFrame(num_imputer.transform(user_num.values), columns=num_cols)
# user_cat_imputed = pd.DataFrame(cat_imputer.transform(user_cat.values), columns=cat_cols)

# # Combine back
# user_data = pd.concat([user_num_imputed, user_cat_imputed], axis=1)

# # ENCODE CATEGORICALS

# # Binary Education_Level
# user_data["Education_Level"] = edu_encoder.transform(user_data["Education_Level"])

# # Multi-class one-hot encoding
# multi_cat_cols = ["Employment_Status","Marital_Status","Loan_Purpose","Property_Area","Gender","Employer_Category"]
# encoded = ohe.transform(user_data[multi_cat_cols])
# encoded_df = pd.DataFrame(encoded, columns=ohe.get_feature_names_out(multi_cat_cols), index=user_data.index)

# # Combine
# final_input = pd.concat([user_data.drop(columns=multi_cat_cols), encoded_df], axis=1)

# # FEATURE ENGINEERING
# final_input["Applicant_Income_log"] = np.log1p(final_input["Applicant_Income"])
# final_input["DTI_Ratio_sq"] = final_input["DTI_Ratio"] ** 2
# final_input["Credit_Score_sq"] = final_input["Credit_Score"] ** 2
# final_input.drop(columns=["Applicant_Income","DTI_Ratio","Credit_Score"], inplace=True)

# # ENSURE SAME COLUMNS AS TRAINING
# for col in model_columns:
#     if col not in final_input.columns:
#         final_input[col] = 0
# final_input = final_input[model_columns]

# # SCALE
# final_input_scaled = scaler.transform(final_input)

# # PREDICTION
# if st.button("Predict Loan Approval"):
#     prediction = model.predict(final_input_scaled)[0]
#     prediction_label = target_encoder.inverse_transform([prediction])[0]  # 'Yes' or 'No'
#     if prediction_label == "Yes":
#         st.success("✅ Congratulations! Your loan is likely to be Approved")
#     else:
#         st.error("❌ Sorry! Your loan is likely to be Not Approved")


# import streamlit as st
# import pandas as pd
# import numpy as np
# import pickle

# # PAGE CONFIG
# st.set_page_config(page_title="Loan Predictor", page_icon="🏦", layout="wide")

# # LOAD MODELS
# model = pickle.load(open("models/loan_model.pkl", "rb"))
# ohe = pickle.load(open("models/ohe.pkl", "rb"))
# scaler = pickle.load(open("models/scaler.pkl", "rb"))
# num_imputer = pickle.load(open("models/num_imputer.pkl", "rb"))
# cat_imputer = pickle.load(open("models/cat_imputer.pkl", "rb"))
# model_columns = pickle.load(open("models/model_columns.pkl", "rb"))
# target_encoder = pickle.load(open("models/target_encoder.pkl", "rb"))
# edu_encoder = pickle.load(open("models/edu_encoder.pkl", "rb"))

# # TITLE
# st.markdown("<h1 style='text-align: center; color: #4CAF50;'>🏦 Loan Approval Predictor</h1>", unsafe_allow_html=True)
# st.markdown("---")

# # SIDEBAR INFO
# st.sidebar.header("ℹ️ Instructions")
# st.sidebar.write("Fill all details carefully to get accurate prediction.")

# # LAYOUT (2 columns)
# col1, col2 = st.columns(2)

# with col1:
#     st.subheader("👤 Personal Details")
#     Applicant_Income = st.number_input("Applicant Income", min_value=0.0)
#     Coapplicant_Income = st.number_input("Coapplicant Income", min_value=0.0)
#     Age = st.slider("Age", 18, 100)
#     Dependents = st.slider("Dependents", 0, 10)

#     st.subheader("📊 Financial Info")
#     Credit_Score = st.slider("Credit Score", 300, 900)
#     Existing_Loans = st.number_input("Existing Loans", min_value=0.0)
#     Savings = st.number_input("Savings", min_value=0.0)

# with col2:
#     st.subheader("🏡 Loan Details")
#     Loan_Amount = st.number_input("Loan Amount", min_value=0.0)
#     Loan_Term = st.selectbox("Loan Term (months)", [6,12,24,36,60,120,180,240,360])
#     DTI_Ratio = st.slider("DTI Ratio", 0.0, 1.0)
#     Collateral_Value = st.number_input("Collateral Value", min_value=0.0)

#     st.subheader("📌 Other Details")
#     Employment_Status = st.selectbox("Employment Status", ["Contract","Self-employed","Unemployed","Salaried"])
#     Marital_Status = st.radio("Marital Status", ["Married","Single"])
#     Loan_Purpose = st.selectbox("Loan Purpose", ["Education","Home","Business","Personal","Car"])
#     Property_Area = st.selectbox("Property Area", ["Urban","Semiurban","Rural"])
#     Education_Level = st.selectbox("Education Level", ["Graduate","Not Graduate"])
#     Gender = st.radio("Gender", ["Male","Female"])
#     Employer_Category = st.selectbox("Employer Category", ["Private","Government","Unemployed","MNC","Business"])

# # CREATE DATAFRAME
# user_data = pd.DataFrame({
#     "Applicant_Income":[Applicant_Income],
#     "Coapplicant_Income":[Coapplicant_Income],
#     "Age":[Age],
#     "Dependents":[Dependents],
#     "Credit_Score":[Credit_Score],
#     "Existing_Loans":[Existing_Loans],
#     "DTI_Ratio":[DTI_Ratio],
#     "Savings":[Savings],
#     "Collateral_Value":[Collateral_Value],
#     "Loan_Amount":[Loan_Amount],
#     "Loan_Term":[Loan_Term],
#     "Education_Level":[Education_Level],
#     "Employment_Status":[Employment_Status],
#     "Marital_Status":[Marital_Status],
#     "Loan_Purpose":[Loan_Purpose],
#     "Property_Area":[Property_Area],
#     "Gender":[Gender],
#     "Employer_Category":[Employer_Category]
# })

# # BUTTON CENTER
# st.markdown("<br>", unsafe_allow_html=True)
# predict_btn = st.button("🔍 Predict Loan Approval", use_container_width=True)

# if predict_btn:

#     # PROCESSING (same as your code)
#     num_cols = ["Applicant_Income","Coapplicant_Income","Age","Dependents","Credit_Score",
#                 "Existing_Loans","DTI_Ratio","Savings","Collateral_Value","Loan_Amount","Loan_Term"]

#     cat_cols = ["Education_Level","Employment_Status","Marital_Status","Loan_Purpose",
#                 "Property_Area","Gender","Employer_Category"]

#     user_num = user_data[num_cols]
#     user_cat = user_data[cat_cols]

#     user_num_imputed = pd.DataFrame(num_imputer.transform(user_num.values), columns=num_cols)
#     user_cat_imputed = pd.DataFrame(cat_imputer.transform(user_cat.values), columns=cat_cols)

#     user_data = pd.concat([user_num_imputed, user_cat_imputed], axis=1)

#     user_data["Education_Level"] = edu_encoder.transform(user_data["Education_Level"])

#     multi_cat_cols = ["Employment_Status","Marital_Status","Loan_Purpose","Property_Area","Gender","Employer_Category"]
#     encoded = ohe.transform(user_data[multi_cat_cols])
#     encoded_df = pd.DataFrame(encoded, columns=ohe.get_feature_names_out(multi_cat_cols), index=user_data.index)

#     final_input = pd.concat([user_data.drop(columns=multi_cat_cols), encoded_df], axis=1)

#     final_input["Applicant_Income_log"] = np.log1p(final_input["Applicant_Income"])
#     final_input["DTI_Ratio_sq"] = final_input["DTI_Ratio"] ** 2
#     final_input["Credit_Score_sq"] = final_input["Credit_Score"] ** 2
#     final_input.drop(columns=["Applicant_Income","DTI_Ratio","Credit_Score"], inplace=True)

#     for col in model_columns:
#         if col not in final_input.columns:
#             final_input[col] = 0
#     final_input = final_input[model_columns]

#     final_input_scaled = scaler.transform(final_input)

#     prediction = model.predict(final_input_scaled)[0]
#     prediction_label = target_encoder.inverse_transform([prediction])[0]

#     # RESULT UI
#     st.markdown("---")
#     if prediction_label == "Yes":
#         st.success("🎉 Loan Approved!")
#         st.balloons()
#     else:
#         st.error("❌ Loan Not Approved")



import streamlit as st
import pandas as pd
import numpy as np
import pickle

# PAGE CONFIG
st.set_page_config(page_title="Loan Predictor", page_icon="🏦", layout="wide")

# CUSTOM CSS (BEAUTIFUL UI)
st.markdown("""
<style>
body {
    background: linear-gradient(135deg, #667eea, #764ba2);
}
.main {
    background-color: rgba(255,255,255,0.95);
    padding: 20px;
    border-radius: 15px;
}
h1 {
    text-align: center;
    color: #4CAF50;
}
.stButton>button {
    background: linear-gradient(90deg, #4CAF50, #2ecc71);
    color: white;
    border-radius: 12px;
    height: 3em;
    font-size: 18px;
    border: none;
}
.stButton>button:hover {
    background: linear-gradient(90deg, #2ecc71, #4CAF50);
    transform: scale(1.05);
    transition: 0.3s;
}
</style>
""", unsafe_allow_html=True)

# LOAD MODELS
model = pickle.load(open("models/loan_model.pkl", "rb"))
ohe = pickle.load(open("models/ohe.pkl", "rb"))
scaler = pickle.load(open("models/scaler.pkl", "rb"))
num_imputer = pickle.load(open("models/num_imputer.pkl", "rb"))
cat_imputer = pickle.load(open("models/cat_imputer.pkl", "rb"))
model_columns = pickle.load(open("models/model_columns.pkl", "rb"))
target_encoder = pickle.load(open("models/target_encoder.pkl", "rb"))
edu_encoder = pickle.load(open("models/edu_encoder.pkl", "rb"))

# TITLE
st.markdown("""
<h1>🏦 Loan Approval Predictor</h1>
<p style='text-align:center;'>💡 Smart AI system to predict your loan approval instantly</p>
""", unsafe_allow_html=True)

st.markdown("---")

# LAYOUT
col1, col2 = st.columns(2)

with col1:
    st.markdown("### 👤 Personal Details")
    Applicant_Income = st.number_input("💰 Applicant Income", 0.0)
    Coapplicant_Income = st.number_input("👥 Coapplicant Income", 0.0)
    Age = st.slider("🎂 Age", 18, 100, 30)
    Dependents = st.slider("👨‍👩‍👧 Dependents", 0, 5, 1)

    st.markdown("### 📊 Financial Info")
    Credit_Score = st.slider("📊 Credit Score", 300, 900, 700)
    Existing_Loans = st.number_input("📂 Existing Loans", 0.0)
    Savings = st.number_input("💵 Savings", 0.0)

with col2:
    st.markdown("### 🏡 Loan Details")
    Loan_Amount = st.number_input("💸 Loan Amount", 0.0)
    Loan_Term = st.selectbox("⏳ Loan Term", [6,12,24,36,60,120])
    DTI_Ratio = st.slider("📉 DTI Ratio", 0.0, 1.0, 0.3)
    Collateral_Value = st.number_input("🏦 Collateral Value", 0.0)

    st.markdown("### 📌 Other Details")
    Employment_Status = st.selectbox("Employment Status", ["Contract","Self-employed","Unemployed","Salaried"])
    Marital_Status = st.radio("Marital Status", ["Married","Single"])
    Loan_Purpose = st.selectbox("Loan Purpose", ["Education","Home","Business","Personal","Car"])
    Property_Area = st.selectbox("Property Area", ["Urban","Semiurban","Rural"])
    Education_Level = st.selectbox("Education Level", ["Graduate","Not Graduate"])
    Gender = st.radio("Gender", ["Male","Female"])
    Employer_Category = st.selectbox("Employer Category", ["Private","Government","Unemployed","MNC","Business"])

# CREATE DATAFRAME
user_data = pd.DataFrame({
    "Applicant_Income":[Applicant_Income],
    "Coapplicant_Income":[Coapplicant_Income],
    "Age":[Age],
    "Dependents":[Dependents],
    "Credit_Score":[Credit_Score],
    "Existing_Loans":[Existing_Loans],
    "DTI_Ratio":[DTI_Ratio],
    "Savings":[Savings],
    "Collateral_Value":[Collateral_Value],
    "Loan_Amount":[Loan_Amount],
    "Loan_Term":[Loan_Term],
    "Education_Level":[Education_Level],
    "Employment_Status":[Employment_Status],
    "Marital_Status":[Marital_Status],
    "Loan_Purpose":[Loan_Purpose],
    "Property_Area":[Property_Area],
    "Gender":[Gender],
    "Employer_Category":[Employer_Category]
})

# BUTTON
st.markdown("<br>", unsafe_allow_html=True)
predict_btn = st.button("🚀 Predict Loan Approval", use_container_width=True)

# PREDICTION
if predict_btn:

    num_cols = ["Applicant_Income","Coapplicant_Income","Age","Dependents","Credit_Score",
                "Existing_Loans","DTI_Ratio","Savings","Collateral_Value","Loan_Amount","Loan_Term"]

    cat_cols = ["Education_Level","Employment_Status","Marital_Status","Loan_Purpose",
                "Property_Area","Gender","Employer_Category"]

    user_num = user_data[num_cols]
    user_cat = user_data[cat_cols]

    user_num_imputed = pd.DataFrame(num_imputer.transform(user_num.values), columns=num_cols)
    user_cat_imputed = pd.DataFrame(cat_imputer.transform(user_cat.values), columns=cat_cols)

    user_data = pd.concat([user_num_imputed, user_cat_imputed], axis=1)

    user_data["Education_Level"] = edu_encoder.transform(user_data["Education_Level"])

    multi_cat_cols = ["Employment_Status","Marital_Status","Loan_Purpose","Property_Area","Gender","Employer_Category"]
    encoded = ohe.transform(user_data[multi_cat_cols])
    encoded_df = pd.DataFrame(encoded, columns=ohe.get_feature_names_out(multi_cat_cols), index=user_data.index)

    final_input = pd.concat([user_data.drop(columns=multi_cat_cols), encoded_df], axis=1)

    final_input["Applicant_Income_log"] = np.log1p(final_input["Applicant_Income"])
    final_input["DTI_Ratio_sq"] = final_input["DTI_Ratio"] ** 2
    final_input["Credit_Score_sq"] = final_input["Credit_Score"] ** 2
    final_input.drop(columns=["Applicant_Income","DTI_Ratio","Credit_Score"], inplace=True)

    for col in model_columns:
        if col not in final_input.columns:
            final_input[col] = 0
    final_input = final_input[model_columns]

    final_input_scaled = scaler.transform(final_input)

    prediction = model.predict(final_input_scaled)[0]
    prediction_label = target_encoder.inverse_transform([prediction])[0]

    st.markdown("---")

    # RESULT UI
    if prediction_label == "Yes":
        st.markdown("""
        <div style='background: linear-gradient(90deg,#00c853,#64dd17);
                    padding:20px;
                    border-radius:12px;
                    text-align:center;
                    color:white;
                    font-size:24px;'>
            🎉 Congratulations! Loan Approved ✅
        </div>
        """, unsafe_allow_html=True)

        st.balloons()
        st.progress(100)

    else:
        st.markdown("""
        <div style='background: linear-gradient(90deg,#d50000,#ff1744);
                    padding:20px;
                    border-radius:12px;
                    text-align:center;
                    color:white;
                    font-size:24px;'>
            ❌ Loan Not Approved
        </div>
        """, unsafe_allow_html=True)

        st.progress(40)

    # PROBABILITY SCORE
    prob = model.predict_proba(final_input_scaled)[0][1] * 100
    st.metric("📊 Approval Probability", f"{prob:.2f}%")