import streamlit as st
import pandas as pd
import numpy as np
import joblib

# Konfigurasi Halaman
st.set_page_config(page_title="Rice Climate Dashboard", page_icon="🌾", layout="centered")

st.title("🌾 Climate-Aware Rice Production Early Warning")
st.markdown("""
This interactive dashboard simulates the impact of climate anomalies (Rainfall and ENSO) 
on rice productivity using a Random Forest model trained on historical data (2019-2024).
""")

st.sidebar.header("Input Climate Scenario")

# Slider Input
rain_anomaly = st.sidebar.slider("January-March Rainfall Anomaly (%)", min_value=-50, max_value=50, value=0, step=1)
oni_index = st.sidebar.slider("ONI Index (El Niño / La Niña)", min_value=-2.0, max_value=2.0, value=0.0, step=0.1)
prev_yield = st.sidebar.number_input("Previous Year Productivity (ku/ha)", value=52.0, step=0.5)
prev_area = st.sidebar.number_input("Previous Year Area (ha)", value=10000000, step=100000)
year = st.sidebar.selectbox("Target Year", [2026, 2027, 2028, 2029])

# Load Model (Pastikan file model_rf.pkl ada di folder yang sama)
try:
    model = joblib.load('model_rf.pkl')
    model_loaded = True
except:
    model_loaded = False

if st.button("Predict Productivity", type="primary"):
    if model_loaded:
        # Siapkan data input untuk model
        input_df = pd.DataFrame({
            'tahun': [year], 
            'anomali_pct': [rain_anomaly], 
            'ONI': [oni_index], 
            'prev_area': [prev_area], 
            'prev_yield': [prev_yield]
        })
        
        # Prediksi
        pred_yield = model.predict(input_df)[0]
        
        st.success(f"### Predicted Productivity for {year}: **{pred_yield:.2f} ku/ha**")
        
        # Logika Peringatan Dini
        if rain_anomaly > 20 or oni_index < -0.5:
            st.warning("⚠️ **Warning:** Excessive rainfall (La Niña) may reduce yield due to waterlogging and pest outbreaks.")
        elif rain_anomaly < -20 or oni_index > 0.5:
            st.warning("⚠️ **Warning:** Severe drought (El Niño) may cause crop failure, though moderate drying can sometimes be beneficial.")
        else:
            st.info("✅ **Normal conditions.** Expected yield is within the historical range.")
            
        # Tampilkan data input
        st.write("---")
        st.write("**Input Summary:**")
        st.dataframe(input_df)
    else:
        st.error("Model file 'model_rf.pkl' not found. Please upload it to the repository.")