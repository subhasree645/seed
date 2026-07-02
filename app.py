import streamlit as st
import pickle
import numpy as np

model = pickle.load(open("knn_model.pkl", "rb"))

st.title("Iris Flower Prediction App")

sepal_length = st.number_input("Sepal Length")
sepal_width = st.number_input("Sepal Width")
petal_length = st.number_input("Petal Length")
petal_width = st.number_input("Petal Width")

if st.button("Predict"):
    data = np.array([[sepal_length, sepal_width, petal_length, petal_width]])
    prediction = model.predict(data)

    st.success(f"Predicted Class: {prediction[0]}")