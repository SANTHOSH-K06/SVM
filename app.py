import streamlit as st
import pandas as pd
from sklearn.datasets import load_iris
from sklearn.svm import SVC

st.set_page_config(page_title="Iris Flower Prediction", layout="centered")

st.title("🌸 Iris Flower Prediction using SVM")

# Load dataset
iris = load_iris()

# Prepare DataFrame
df = pd.DataFrame(iris.data, columns=iris.feature_names)
df['target'] = iris.target

# Train model
X = df.drop('target', axis=1)
y = df['target']

model = SVC()
model.fit(X, y)

# User inputs
sepal_length = st.number_input("Sepal Length (cm)", 4.0, 8.0, 5.1)
sepal_width = st.number_input("Sepal Width (cm)", 2.0, 4.5, 3.5)
petal_length = st.number_input("Petal Length (cm)", 1.0, 7.0, 1.4)
petal_width = st.number_input("Petal Width (cm)", 0.1, 2.5, 0.2)

# Prediction button
if st.button("Predict"):
    prediction = model.predict([[sepal_length, sepal_width, petal_length, petal_width]])
    flower_name = iris.target_names[prediction[0]]
    st.success(f"🌼 Predicted Flower: **{flower_name}**")