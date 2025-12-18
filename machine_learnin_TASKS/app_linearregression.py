import streamlit as st
import pandas as pd
import seaborn as sns
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
import matplotlib.pyplot as plt

st.set_page_config(page_title="Linear Regression App", layout="centered")


def load_css(file):
    with open(file) as f:
        st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

load_css("styles.css")

st.markdown("""
<div class="card">
    <h1>Linear Regression App</h1>
    <p><b>Predicting Tip Amount</b> from <b>Total Bill</b> using Linear Regression</p>
</div>
""", unsafe_allow_html=True)

@st.cache_data
def load_data():
    return sns.load_dataset("tips")

df = load_data()

st.markdown('<div class="card">', unsafe_allow_html=True)
st.subheader("Dataset Preview")
st.dataframe(df.head())
st.markdown('</div>', unsafe_allow_html=True)

X = df[['total_bill']]
y = df['tip']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

model = LinearRegression()
model.fit(X_train_scaled, y_train)

y_pred = model.predict(X_test_scaled)

mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)
mae = mean_absolute_error(y_test, y_pred)
adjusted_r2 = 1 - (1 - r2) * (len(y_test) - 1) / (len(y_test) - X_test.shape[1] - 1)

st.markdown('<div class="card">', unsafe_allow_html=True)
st.subheader("Total Bill vs Tip Amount")

fig, ax = plt.subplots()
ax.scatter(X_test, y_test, label="Actual Tips")
ax.plot(X_test, y_pred, color="red", linewidth=2, label="Predicted Tips")
ax.set_xlabel("Total Bill ($)")
ax.set_ylabel("Tip Amount ($)")
ax.legend()

st.pyplot(fig)
st.markdown('</div>', unsafe_allow_html=True)


st.markdown('<div class="card">', unsafe_allow_html=True)
st.subheader("Model Evaluation")

c1, c2, c3, c4 = st.columns(4)
c1.metric("MSE", f"{mse:.2f}")
c2.metric("R²", f"{r2:.2f}")
c3.metric("MAE", f"{mae:.2f}")
c4.metric("Adjusted R²", f"{adjusted_r2:.2f}")

st.markdown('</div>', unsafe_allow_html=True)


st.markdown(f"""
<div class="card">
    <h3>Model Interception</h3>
    <p><b>Coefficient:</b> {model.coef_[0]:.2f}</p>
    <p><b>Intercept:</b> {model.intercept_:.2f}</p>
</div>
""", unsafe_allow_html=True)
st.markdown('<div class="card">', unsafe_allow_html=True)
st.subheader("Predict Tip Amount")

bill_amount = st.slider(
    "Select Total Bill Amount ($):",
    min_value=float(df.total_bill.min()),
    max_value=float(df.total_bill.max()),
    value=30.0,
    step=1.0
)

bill_scaled = scaler.transform([[bill_amount]])
predicted_tip = model.predict(bill_scaled)[0]

st.success(f"Predicted Tip Amount: ${predicted_tip:.2f}")
st.success(f"Predicted Total Amount (Bill + Tip): ${bill_amount + predicted_tip:.2f}")

st.markdown('</div>', unsafe_allow_html=True)

