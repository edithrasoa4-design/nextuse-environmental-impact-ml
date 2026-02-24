# app.py
import streamlit as st
import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression

# -----------------------
# Step 1: Create Sample Data
# -----------------------
st.title("Simple ML Dashboard")

st.write("This dashboard trains a linear regression model on sample data.")

# Generate some sample data
np.random.seed(42)
X = np.random.rand(100, 1) * 10  # feature
y = 2.5 * X.flatten() + np.random.randn(100) * 2  # target

data = pd.DataFrame({"X": X.flatten(), "y": y})
st.subheader("Sample Data")
st.write(data.head())

# -----------------------
# Step 2: Train Linear Regression Model
# -----------------------
model = LinearRegression()
model.fit(X, y)

st.subheader("Model Coefficients")
st.write(f"Coefficient: {model.coef_[0]:.2f}")
st.write(f"Intercept: {model.intercept_:.2f}")

# -----------------------
# Step 3: Make Predictions
# -----------------------
st.subheader("Make a Prediction")
user_input = st.number_input("Enter a value for X:", min_value=0.0, max_value=10.0, value=5.0)
prediction = model.predict([[user_input]])
st.write(f"Predicted y value: {prediction[0]:.2f}")

# -----------------------
# Step 4: Plot Data and Regression Line
# -----------------------
import matplotlib.pyplot as plt

plt.scatter(X, y, label="Data")
plt.plot(X, model.predict(X), color="red", label="Regression Line")
plt.xlabel("X")
plt.ylabel("y")
plt.legend()

st.subheader("Data and Regression Line")
st.pyplot(plt)