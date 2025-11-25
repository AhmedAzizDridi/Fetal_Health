import streamlit as st 
from keras.models import load_model
import joblib
import numpy as np
st.title("Fetal Health Prediction")
st.write("This is a web application for predicting fetal health using a pre-trained machine learning model.")

model=load_model('fetal_model.h5')

st.write("please put your input here")
input_data1=st.number_input("baseline value of fetal heart rate")
input_data2=st.number_input("accelerations per second") 
input_data3=st.number_input("fetal_movement")
input_data4=st.number_input("uterine_contractions")
input_data5=st.number_input("light_decelerations")
input_data6=st.number_input("severe_decelerations")
input_data7=st.number_input("prolongued_decelerations")
input_data8=st.number_input("abnormal_short_term_variability")
input_data9=st.number_input("mean_value_of_short_term_variability")
input_data10=st.number_input("percentage_of_time_with_abnormal_long_term_variability")
input_data11=st.number_input("mean_value_of_long_term_variability")
input_data12=st.number_input("histogram_width ")
input_data13=st.number_input("histogram_min")
input_data14=st.number_input("histogram_max")
input_data15=st.number_input("histogram_number_of_peaks")
input_data16=st.number_input("histogram_number_of_zeroes")
input_data17=st.number_input("histogram_mode")
input_data18=st.number_input("histogram_mean")
input_data19=st.number_input("histogram_median")
input_data20=st.number_input("histogram_variance")
input_data21=st.number_input("histogram_tendency")

scaler=joblib.load('scaler.pkl')


if st.button("Prediction"):
    scaled_data=scaler.transform([[input_data1, input_data2, input_data3, input_data4, input_data5, input_data6, input_data7, input_data8, input_data9, input_data10, input_data11, input_data12, input_data13, input_data14, input_data15, input_data16, input_data17, input_data18, input_data19, input_data20, input_data21]])
    prediction=model.predict(scaled_data)
    
    prediction=np.argmax(prediction,axis=1)[0]

    labels={0:'Normal',1:'Suspect',2:'Pathological'}
    st.success(f"**predicted fetal health is :**{labels.get(prediction,'Unknown')}")
