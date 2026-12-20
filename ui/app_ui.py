import os

import requests
import streamlit as st

API_URL = os.getenv("API_URL", "http://127.0.0.1:8000")

st.set_page_config(page_title="Prédiction Churn", page_icon="🏦")
st.title("🏦 Prédiction du départ d'un client")
st.write("Remplis les informations du client puis clique sur **Prédire**.")

col1, col2 = st.columns(2)
with col1:
    credit_score = st.number_input("Score de crédit", 300, 900, 650)
    gender = st.selectbox("Genre", ["Femme", "Homme"])
    age = st.number_input("Âge", 18, 100, 40)
    tenure = st.number_input("Ancienneté (années)", 0, 10, 3)
    balance = st.number_input("Solde du compte", 0.0, 300000.0, 60000.0)
with col2:
    products = st.number_input("Nombre de produits", 1, 4, 1)
    has_card = st.selectbox("A une carte de crédit ?", ["Oui", "Non"])
    active = st.selectbox("Membre actif ?", ["Oui", "Non"])
    salary = st.number_input("Salaire estimé", 0.0, 300000.0, 80000.0)

if st.button("Prédire", type="primary"):
    data = {
        "CreditScore": credit_score,
        "Gender": 1 if gender == "Homme" else 0,
        "Age": age,
        "Tenure": tenure,
        "Balance": balance,
        "NumOfProducts": products,
        "HasCrCard": 1 if has_card == "Oui" else 0,
        "IsActiveMember": 1 if active == "Oui" else 0,
        "EstimatedSalary": salary,
    }
    try:
        reponse = requests.post(f"{API_URL}/predict", json=data, timeout=10)
        resultat = reponse.json()
        if resultat["prediction"] == 1:
            st.error(resultat["message"])
        else:
            st.success(resultat["message"])
    except Exception as e:
        st.warning(f"Impossible de contacter l'API : {e}")
