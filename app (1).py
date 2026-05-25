
import streamlit as st
import pickle
import pandas as pd

st.set_page_config(
    page_title="Dashboard Prediksi Diabetes",
    layout="centered"
)

st.title("Dashboard Prediksi Diabetes")
st.write("Aplikasi ini digunakan untuk prediksi Glucose dan klasifikasi Outcome pasien.")

# =========================
# LOAD FILE PKL
# =========================

with open("linear_regression_model.pkl", "rb") as file:
    lr_model = pickle.load(file)

with open("linear_regression_scaler.pkl", "rb") as file:
    lr_scaler = pickle.load(file)

with open("linear_regression_imputer.pkl", "rb") as file:
    lr_imputer = pickle.load(file)

with open("linear_regression_features.pkl", "rb") as file:
    lr_features = pickle.load(file)

with open("naive_bayes_smote_model.pkl", "rb") as file:
    nb_model = pickle.load(file)

with open("naive_bayes_scaler.pkl", "rb") as file:
    nb_scaler = pickle.load(file)

with open("naive_bayes_imputer.pkl", "rb") as file:
    nb_imputer = pickle.load(file)

with open("naive_bayes_features.pkl", "rb") as file:
    nb_features = pickle.load(file)

# =========================
# FUNGSI INPUT
# =========================

def input_form(feature_list):
    data = {}

    for feature in feature_list:
        if feature in ["FamilyHistory", "Hypertension", "MedicationUse"]:
            data[feature] = st.selectbox(feature, [0, 1])

        elif feature == "DietType":
            data[feature] = st.selectbox(feature, [0, 1, 2])

        elif feature == "Age":
            data[feature] = st.number_input(feature, min_value=0, max_value=120, value=45)

        elif feature == "Pregnancies":
            data[feature] = st.number_input(feature, min_value=0, max_value=20, value=2)

        else:
            data[feature] = st.number_input(feature, value=0.0)

    return pd.DataFrame([data], columns=feature_list)

# =========================
# SIDEBAR
# =========================

page = st.sidebar.selectbox(
    "Pilih Halaman",
    ["Prediksi Glucose", "Klasifikasi Outcome"]
)

# =========================
# HALAMAN 1: LINEAR REGRESSION
# =========================

if page == "Prediksi Glucose":
    st.header("Prediksi Kadar Glucose")
    st.write("Masukkan data pasien sesuai fitur yang digunakan saat training model Linear Regression.")

    input_lr = input_form(lr_features)

    if st.button("Prediksi Glucose"):
        input_lr_imputed = lr_imputer.transform(input_lr)
        input_lr_scaled = lr_scaler.transform(input_lr_imputed)

        prediction = lr_model.predict(input_lr_scaled)

        st.success(f"Hasil prediksi Glucose pasien adalah: {prediction[0]:.2f}")

# =========================
# HALAMAN 2: NAIVE BAYES
# =========================

elif page == "Klasifikasi Outcome":
    st.header("Klasifikasi Risiko Diabetes")
    st.write("Masukkan data pasien sesuai fitur yang digunakan saat training model Naive Bayes.")

    input_nb = input_form(nb_features)

    if st.button("Klasifikasi Outcome"):
        input_nb_imputed = nb_imputer.transform(input_nb)
        input_nb_scaled = nb_scaler.transform(input_nb_imputed)

        prediction = nb_model.predict(input_nb_scaled)
        probability = nb_model.predict_proba(input_nb_scaled)

        if prediction[0] == 1:
            st.error("Hasil klasifikasi: Pasien berisiko diabetes / diabetes")
        else:
            st.success("Hasil klasifikasi: Pasien tidak diabetes")

        st.write("Probabilitas Non-Diabetes:", round(probability[0][0], 4))
        st.write("Probabilitas Diabetes:", round(probability[0][1], 4))
