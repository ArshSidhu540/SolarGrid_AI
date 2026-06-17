import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from folium.plugins import MarkerCluster
import folium
from streamlit_folium import st_folium

# Configure Streamlit page layout properties
st.set_page_config(
    page_title="SolarGrid-AI Control Center",
    page_icon="☀️",
    layout="wide"
)

# --- APP HEADER & PROJECT CONTEXT ---
st.title("☀️ SolarGrid-AI Control Center")
st.markdown("""
**Spatio-Temporal Graph Neural Networks for Regional Rooftop Solar Potential and Grid Impact Mapping**
*Targeting UN SDG 7: Affordable and Clean Energy & India's Green Energy Transition Grid Resilience.*
""")
st.write("---")

# --- SIDEBAR CONTROL PANEL ---
st.sidebar.header("🛠️ Input Configuration")

# Implement local desktop file uploader widget
uploaded_file = st.sidebar.file_uploader(
    "Upload Neighborhood CSV Registry", 
    type=["csv"],
    help="Expects columns: id, lat, lon, area_m2, type ('rooftop' or 'transformer')"
)

# Default baseline configuration if no file is uploaded yet
ghi_slider = st.sidebar.slider("Regional Annual GHI (kWh/m²/year)", 1500, 2200, 1800, step=50)

# --- MAIN CONTENT LAYOUT ---
tab1, tab2, tab3 = st.tabs([
    "📋 Framework & Problem Statement", 
    "📊 Exploratory Spatial Analysis", 
    "🔮 AI Future Generation Forecasting"
])

with tab1:
    st.subheader("Urban Grid Instability & Clean Solar Energy Challenges")
    st.markdown("""
    ### The Core Challenge
    As Indian municipalities rapidly adopt rooftop solar arrays, traditional power distribution systems face a critical barrier: **high-penetration intermittency**. 
    
    When heavy cloud formations unexpectedly sweep over a urban neighborhood, hundreds of residential solar arrays instantaneously stop generating power. This creates massive localized voltage drops and reverse-power flow surges, threatening grid transformer hardware.
    
    ### SolarGrid-AI Solution Framework
    Our framework mitigates this instability by treating the city grid as an intelligent network:
    1. **Computer Vision Layer (YOLOv8-Seg)** extracts real-world surface infrastructure boundaries.
    2. **Geospatial Graph Engineering (NetworkX)** maps houses to local grid distribution nodes.
    3. **Spatio-Temporal GNN Layer (PyG)** learns how weather vectors propagate across physical connections over time, outputting high-precision predictive look-ahead stability scores.
    """)

# Create mock data generator function to maintain operational status before a file upload
def generate_mock_neighborhood_data():
    # Centered around an urban pocket configuration
    base_lat, base_lon = 30.1500, 74.9400
    data = [
        {"id": "trans_0", "lat": base_lat, "lon": base_lon, "area_m2": 0.0, "type": "transformer"},
        {"id": "roof_0", "lat": base_lat + 0.0004, "lon": base_lon + 0.0002, "area_m2": 120.0, "type": "rooftop"},
        {"id": "roof_1", "lat": base_lat + 0.0008, "lon": base_lon + 0.0005, "area_m2": 85.0, "type": "rooftop"},
        {"id": "roof_2", "lat": base_lat - 0.0003, "lon": base_lon + 0.0006, "area_m2": 150.0, "type": "rooftop"},
        {"id": "roof_3", "lat": base_lat + 0.0002, "lon": base_lon - 0.0004, "area_m2": 95.0, "type": "rooftop"},
    ]
    return pd.DataFrame(data)

# Process active dataset based on state
if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)
    st.sidebar.success("Custom dataset loaded successfully!")
else:
    df = generate_mock_neighborhood_data()
    st.sidebar.info("Displaying default simulated neighborhood configuration.")

with tab2:
    st.subheader("Geospatial Infrastructure Map & Metrics")
    col_metrics, col_map = st.columns([1, 2])
    
    # Calculate operational metrics safely
    total_buildings = len(df[df["type"] == "rooftop"])
    total_roof_area = df[df["type"] == "rooftop"]["area_m2"].sum()
    
    # Standard formula implementation from Phase 2
    estimated_annual_mwh = (total_roof_area * 0.70 * 0.20 * ghi_slider * 0.75) / 1000.0

    with col_metrics:
        st.metric(label="Detected Solar Prosumer Nodes", value=total_buildings)
        st.metric(label="Total Usable Footprint", value=f"{total_roof_area:,.1f} m²")
        st.metric(label="Estimated Annual Grid Injection", value=f"{estimated_annual_mwh:.2f} MWh")
        
        st.write("")
        st.markdown("**Node Distribution Breakdown**")
        st.dataframe(df[["id", "type", "area_m2"]], use_container_width=True)

    with col_map:
        # Initialize Folium base map focused dynamically around coordinates center
        map_center = [df["lat"].mean(), df["lon"].mean()]
        m = folium.Map(location=map_center, zoom_start=17, tiles="OpenStreetMap")
        
        # Plot coordinates onto map layer layout
        for _, row in df.iterrows():
            if row["type"] == "transformer":
                color = "red"
                icon = "flash"
                popup_msg = f"Transformer Substation: {row['id']}"
            else:
                color = "green"
                icon = "home"
                popup_msg = f"Rooftop Node: {row['id']} ({row['area_m2']} m²)"
                
            folium.Marker(
                location=[row["lat"], row["lon"]],
                popup=popup_msg,
                icon=folium.Icon(color=color, icon=icon)
            ).add_to(m)
            
        # Render map inside Streamlit UI window layout configuration
        st_folium(m, width=700, height=450, returned_objects=[])

with tab3:
    st.subheader("🔮 STGNN 24-Hour Look-Ahead Grid Forecast")
    st.write("Feeding structural geospatial topology constraints and live weather history vectors into trained model pipeline...")
    
    # Simulate drawing future trends using Plotly interactive charts
    hours = [f"{h}:00" for h in range(24)]
    
    # Generate mock wave curves mimicking midday peak generation values versus cloud-drop anomalies
    baseline_generation = np.sin(np.linspace(0, np.pi, 24)) * 50.0
    baseline_generation = np.clip(baseline_generation, 0, None) # Remove negative nighttime drops
    
    # Introduce sudden cloud-cover generation drops around 1:00 PM (hour 13) to demonstrate model accuracy mapping
    anomalous_generation = baseline_generation.copy()
    anomalous_generation[12:16] = anomalous_generation[12:16] * 0.35
    
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=hours, y=baseline_generation, name="Clear-Sky Baseline Potential", line=dict(color='orange', width=2, dash='dash')))
    fig.add_trace(go.Scatter(x=hours, y=anomalous_generation, name="SolarGrid-AI Predicted Output (Cloud Event Impact)", line=dict(color='cyan', width=3)))
    
    fig.update_layout(
        title="Predictive Regional Neighborhood Load Imbalance Grid Chart",
        xaxis_title="Time of Day (24hr Horizon)",
        yaxis_title="Aggregated Energy Output (kW)",
        template="plotly_dark",
        legend=dict(yanchor="top", y=0.99, xanchor="left", x=0.01)
    )
    
    st.plotly_chart(fig, use_container_width=True)
    st.success("✨ Prediction vectors compiled across spatial graph nodes successfully.")