# Loan Approval Prediction System (Streamlit App)



An end-to-end **Machine Learning web application** that predicts whether a loan application will be **Approved** or **Rejected** based on applicant details, financial attributes, and credit history.



The trained ML model is deployed using **Streamlit** for real-time user interaction.



---



## 🚀 Live Demo



🔗 Deployed on **Streamlit Cloud** : https://loan-approval-prediction-app-py.streamlit.app/



---



## 🧠 Machine Learning Details



* **Algorithm:** Logistic Regression

* **Target Variable:** `Loan_Approved` (Yes / No)



### Data Preprocessing & Feature Engineering



* Missing value imputation



&nbsp; * Numerical features → Mean

&nbsp; * Categorical features → Most Frequent

* Encoding techniques



&nbsp; * Binary categorical variables → Label Encoding

&nbsp; * Multi-class categorical variables → One-Hot Encoding

* Feature scaling using **StandardScaler**

* Feature engineering



&nbsp; * Log transformations

&nbsp; * Squared feature transformations



---



## 🛠 Tech Stack



* Python
* Streamlit
* Scikit-learn
* NumPy
* Pandas
* Matlpotlib
* Seaborn



---



## 📁 Project Structure



```text

loan-approval-prediction-streamlit/

│

├── app.py

├── requirements.txt

├── README.md

├── .gitignore

│

├── models/

│   ├── loan_model.pkl

│   ├── scaler.pkl

│   ├── ohe.pkl

│   ├── num_imputer.pkl

│   ├── cat_imputer.pkl

│   ├── edu_encoder.pkl

│   ├── target_encoder.pkl

│   └── model_columns.pkl

│

├── notebooks/

│   ├── loan_model_training.ipynb

│   └── loan-approval-predictor-eda-full-code-end-to-end.ipynb

│

├── data/

│   └── loan_approval_data.csv



```



---



## ▶️ How to Run Locally



1. **Clone the repository**



&nbsp;  ```bash

&nbsp;  git clone https://github.com/Ishitag04/loan-approval-prediction-streamlit.git

&nbsp;  ```



2. **Navigate to the project directory**



&nbsp;  ```bash

&nbsp;  cd loan-approval-prediction-streamlit

&nbsp;  ```



3. **Install dependencies**



&nbsp;  ```bash

&nbsp;  pip install -r requirements.txt

&nbsp;  ```



4. **Run the Streamlit app**



&nbsp;  ```bash

&nbsp;  streamlit run app.py

&nbsp;  ```



---



## 📊 Application Output



* Loan approval prediction (**Approved / Rejected**)

* Prediction probability

* Real-time predictions via Streamlit UI



---



## 👩‍💻 Author



**Ishita Garg**

B.Tech | Machine Learning & Data Science

GitHub: [https://github.com/Ishitag04](https://github.com/Ishitag04)



---



⭐ If you found this project helpful, feel free to star the repository!



