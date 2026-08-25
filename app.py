import streamlit as st
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression

# Load and train the model (same as before)
data = pd.read_csv("students.csv")
X = data[["hours_studied", "attendance", "past_score"]]
y = data["passed"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42)

model = LogisticRegression()
model.fit(X_train, y_train)

# --- Visual interface starts here ---
st.title("Student Pass/Fail Predictor")
st.write("Enter your details below to see a prediction:")

hours = st.number_input("Hours studied per week",
                        min_value=0, max_value=50, value=5)
attendance = st.number_input(
    "Attendance percentage", min_value=0, max_value=100, value=70)
past_score = st.number_input(
    "Past test score", min_value=0, max_value=100, value=60)

if st.button("Predict"):
    result = model.predict([[hours, attendance, past_score]])
    if result[0] == 1:
        st.success("This student is likely to PASS ✅")
    else:
        st.error("This student is likely to FAIL ❌")
