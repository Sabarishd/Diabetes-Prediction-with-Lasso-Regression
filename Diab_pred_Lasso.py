import streamlit as st
import pandas as pd
import numpy as np
import pickle
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge, Lasso


def load_data():
    with open('Lasso_Model.pkl', 'rb') as file:
        model,scaler,le= pickle.load(file)
    return model, scaler,le

def preprocess_data(data,scaler,le):
    data['sex']=le.transform([data['sex']])[0]
    df = pd.DataFrame([data])
    df_transformed = scaler.transform(df)
    return df_transformed

def predict_data(data):
    min_val = 80
    max_val = 500  
    model, scaler,le = load_data()
    processed_data = preprocess_data(data, scaler,le)
    prediction = model.predict(processed_data)
    return prediction

def main():
    print("Application is running")
    st.title("Diabetes Prediction with Lasso Regression")  
    st.write("Enter your data to get a prediction for diabetes risk")
    age=st.number_input("Enter your age here", min_value=0, max_value=100, value=0)
    sex=st.selectbox("Enter your sex here", ['Male','Female'])
    bmi=st.number_input("Enter your BMI here", min_value=-0.5, max_value=3.0, value=0.5)
    bp=st.number_input("Enter your bp here", min_value=-0.5, max_value=500.0, value=80.0)
    s1=st.number_input("Enter your s1 here", min_value=-0.5, max_value=5.0, value=3.0)
    s2=st.number_input("Enter your s2 here", min_value=-0.5, max_value=5.0, value=3.0)
    s3=st.number_input("Enter your s3 here", min_value=-0.5, max_value=5.0, value=3.0)
    s4=st.number_input("Enter your s4 here", min_value=-0.5, max_value=5.0, value=3.0)
    s5=st.number_input("Enter your s5 here", min_value=-0.5, max_value=5.0, value=3.0)
    s6=st.number_input("Enter your s6 here", min_value=-0.5, max_value=5.0, value=3.0)

    if st.button("predict_your_diabetes_risk"):
        user_data = {
            "age": age,
            "sex":sex,
            'bmi': bmi,
            'bp': bp,
            's1': s1,
            's2': s2,
            's3': s3,
            's4': s4,
            's5': s5,
            's6': s6
        }
        pred = predict_data(user_data)
        st.success(f"Your diabetes risk prediction is {pred}")
        user_data['Pred'] = float(pred)
        user_data ={
            key :int(value) if isinstance(value, np.integer)
            else float(value) if isinstance(value,np.floating)
            else value 
            for key, value in user_data.items()
            }







if __name__ == "__main__":
    main()
    