import streamlit as st
import numpy as np
from sklearn.preprocessing import StandardScaler
import joblib

scaler = joblib.load("scaler.pkl")

st.title("Restaurant Rating Prediction ")
st.caption("This app to predict restaurant ratings")
st.divider()

averagecost = st.number_input("Please enter average cost for two", min_value=50,max_value=50000,value=1000,step=200)
tablebooking = st.selectbox("Restaurant has table booking?",["Yes","No"])

online = st.selectbox("Has online booking?",["Yes","No"])
pricerange = st.selectbox("What is the price range(1 Cheapest, 4 Most Expensive)",[1,2,3,4])

prediction = st.button("Predict The Review")

st.divider()

model = joblib.load("mlmodel.pkl")

bookingstatus = 1 if tablebooking == "Yes" else 0
onlinestatus  = 1 if online == "Yes" else 0


values = [[averagecost,bookingstatus,onlinestatus,pricerange]]

my_values = np.array(values)
X = scaler.transform(my_values)


if prediction:
     st.snow()
     
     predict = model.predict(X)
     st.write(predict) 