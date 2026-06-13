import streamlit as st
import pandas as pd
import joblib

model = joblib.load('chemical_model.pkl')

acc_encoder = joblib.load('acc_encoder.pkl')
cause_encoder = joblib.load('cause_encoder.pkl')
chem_encoder = joblib.load('chem_encoder.pkl')

st.title("화학사고 인명피해 예측 시스템")

accident_type = st.selectbox(
    "사고유형",
    acc_encoder.classes_
)

accident_cause = st.selectbox(
    "사고원인",
    cause_encoder.classes_
)

chemical = st.selectbox(
    "사고물질",
    chem_encoder.classes_
)

if st.button("예측하기"):

    new_data = pd.DataFrame([[
        acc_encoder.transform([accident_type])[0],
        cause_encoder.transform([accident_cause])[0],
        chem_encoder.transform([chemical])[0]
    ]], columns=[
        '사고유형',
        '사고원인',
        '제1사고물질'
    ])

    pred = model.predict(new_data)[0]
    prob = model.predict_proba(new_data)[0][1]

    if pred == 1:
        st.error(f"인명피해 발생 가능성 있음 ({prob*100:.1f}%)")
    else:
        st.success(f"인명피해 발생 가능성 낮음 ({(1-prob)*100:.1f}%)")