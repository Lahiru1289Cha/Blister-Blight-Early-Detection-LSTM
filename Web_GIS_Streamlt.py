import streamlit as st
import pandas as pd
import numpy as np
import folium
from streamlit_folium import st_folium
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout, BatchNormalization
import joblib
import os

# 1. PAGE SETUP
st.set_page_config(page_title="Kabaragalla Risk AI V2", layout="wide")
st.title("🛰️ Kabaragalla Tea Estate: Disease Risk AI")

# ArcGIS risk score thresholds (same as the map legend)
ARCGIS_RED_THRESHOLD = 0.296201

# Status rule: share of red pixels above this = High Risk
HIGH_RISK_PCT = 15

# 2. LOAD ASSETS
@st.cache_resource
def load_smart_assets():
    scaler_path = 'tea_scaler.pkl'
    weights_path = 'Kabaragalla_Weights_V2.weights.h5'
    model = Sequential([
        LSTM(128, input_shape=(7, 13), return_sequences=True),
        BatchNormalization(),
        Dropout(0.3),
        LSTM(64, return_sequences=False),
        BatchNormalization(),
        Dropout(0.3),
        Dense(32, activation='relu'),
        Dense(3, activation='softmax')
    ])
    if os.path.exists(weights_path):
        model.load_weights(weights_path)
    else:
        model = None
    scaler = joblib.load(scaler_path) if os.path.exists(scaler_path) else None
    return model, scaler

model, scaler = load_smart_assets()

# 3. SIDEBAR Settings
st.sidebar.header("🛠️ Dashboard Settings")
uploaded_file = st.sidebar.file_uploader("Upload April 2025 CSV", type="csv")
sensitivity = st.sidebar.slider("AI Disease Sensitivity", 0.50, 0.99, 0.94, 0.01)
map_view = st.sidebar.radio("Select Map View", ["AI Classification", "ArcGIS Risk Score"])

if uploaded_file and model and scaler:
    df = pd.read_csv(uploaded_file)

    # 4. PREDICTION LOGIC
    feature_cols = ['NDVI', 'NDVI_Zscore', 'RENDVI', 'RENDVI_Zscore', 'CIRE',
                    'CIRE_Zscore', 'REIP', 'REIP_Zscore', 'DSI', 'DSI_Zscore',
                    'NDMI_Zscore', 'LST', 'LST_Zscore']
    for col in feature_cols:
        if col not in df.columns:
            df[col] = 0.0

    try:
        data_scaled = scaler.transform(df[feature_cols])
        X_input = np.repeat(data_scaled[:, np.newaxis, :], 7, axis=1)
        probs = model.predict(X_input)

        final_risks = []
        for p in probs:
            if p[2] > sensitivity:
                final_risks.append(2)
            elif p[1] > 0.40:
                final_risks.append(1)
            else:
                final_risks.append(0)
        df['Anomalous_Risk_Score_AI'] = final_risks

        # 5. RED PIXEL COUNT (AI + ArcGIS)
        total_pixels = len(df)
        has_arcgis = 'Anomalous_Risk_Score' in df.columns

        ai_red = df['Anomalous_Risk_Score_AI'] == 2
        if has_arcgis:
            arcgis_red = df['Anomalous_Risk_Score'] <= ARCGIS_RED_THRESHOLD
        else:
            arcgis_red = pd.Series(False, index=df.index)

        # A pixel is red if either method flags it
        red_mask = ai_red | arcgis_red
        red_count = int(red_mask.sum())
        red_pct = (red_count / total_pixels) * 100 if total_pixels else 0.0

        avg_ndvi = round(df['NDVI'].mean(), 3)

        # Healthy ONLY when there are no red pixels at all
        if red_count == 0:
            overall_status = "Healthy Area: Disease free"
        elif red_pct > HIGH_RISK_PCT:
            overall_status = "High Risk Disease"
        else:
            overall_status = "Medium Risk (Should Apply Fungicide)"

        # 6. HEADER METRICS
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Total Pixels", total_pixels)
        col2.metric("Red (High Risk) Pixels", f"{red_count} ({round(red_pct, 2)}%)")
        col3.metric("Avg NDVI", avg_ndvi)
        col4.metric("Status", overall_status)

        # 7. ESTATE RISK MAP
        st.write(f"### 🗺️ Estate Risk Map ({map_view})")

        if map_view == "ArcGIS Risk Score" and not has_arcgis:
            st.warning("Column 'Anomalous_Risk_Score' not found in the CSV. "
                       "Showing AI Classification instead.")
            map_mode = "AI Classification"
        else:
            map_mode = map_view

        m = folium.Map(location=[df['Y'].mean(), df['X'].mean()], zoom_start=16)

        for _, row in df.iterrows():
            if map_mode == "AI Classification":
                if row['Anomalous_Risk_Score_AI'] == 2:
                    color, status_text = 'red', "High Risk Disease"
                elif row['Anomalous_Risk_Score_AI'] == 1:
                    color, status_text = 'yellow', "Medium Risk (Should Apply Fungicide)"
                else:
                    color, status_text = 'green', "Healthy Area: Disease free"
                popup_content = f"<b>Status:</b> {status_text}"
            else:
                score = row['Anomalous_Risk_Score']
                if score <= 0.296201:
                    color, label = '#d7191c', 'High Risk'
                elif score <= 0.407164:
                    color, label = '#fdae61', 'Risk'
                elif score <= 0.520261:
                    color, label = '#ffffbf', 'Moderate'
                elif score <= 0.682783:
                    color, label = '#a6d96a', 'Low Risk'
                else:
                    color, label = '#1a9641', 'Healthy'
                popup_content = f"<b>ArcGIS Label:</b> {label}"

            folium.CircleMarker(
                location=[row['Y'], row['X']],
                radius=3.5, color=color, fill=True, fill_opacity=0.8, weight=0.5,
                popup=folium.Popup(popup_content, max_width=300)
            ).add_to(m)

        st_folium(m, width=1200, height=600)

    except Exception as e:
        st.error(f"Error: {e}")
else:
    st.info("👋 Upload CSV to begin.")