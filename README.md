# SolarGrid-AI: Spatio-Temporal Graph Neural Networks for Regional Rooftop Solar Potential and Grid Impact Mapping

## 🌍 Project Overview
**SolarGrid-AI** is an advanced AI and Geospatial Data Engineering framework designed to accelerate decentralized solar energy adoption in developing urban ecosystems. By fusing Computer Vision with Graph Machine Learning, the system automatically detects regional rooftop solar potential from high-resolution satellite imagery, maps the physical electrical grid layout, and uses Spatio-Temporal Graph Neural Networks (STGNNs) to predict localized grid instability caused by cloud-cover intermittency.

This project directly aligns with **United Nations Sustainable Development Goal 7 (Affordable and Clean Energy)** and serves as an engineering blueprint for managing high-penetration distributed solar grids during India's green energy transition.

## 🏗️ Technical Architecture (Planned)
The system is divided into four main operational pipelines:
1. **Rooftop Segmentation Pipeline**: Uses `YOLOv8-Seg` to run instance segmentation on aerial imagery, converting pixels to geometric polygons using mathematical coordinate transformation to calculate accurate surface areas.
2. **Geospatial Graph Engineering**: Constructs a physical network graph using `NetworkX` where buildings/transformers act as nodes, and edges represent optimal localized electrical distribution links based on spatial constraints.
3. **Spatio-Temporal Forecasting Engine**: A custom `PyTorch Geometric` architecture combining Graph Convolutional Networks (GCN) for spatial dependencies with Recurrent Units (GRU/LSTM) to ingest historical time-series weather and solar irradiance telemetry.
4. **Interactive MLOps Control Center**: A production-ready dashboard built via `Streamlit` and `Folium` allowing urban planners to upload imagery/GeoJSON configurations and view real-time grid impact assessments.

## 📊 Dataset Citations & Methodology
* **Imagery**: Open-source high-resolution urban satellite imagery datasets (e.g., Google Earth / OpenStreetMap building footprints).
* **Solar Telemetry**: NASA Prediction Of Worldwide Energy Resources (POWER) API / National Renewable Energy Laboratory (NREL) historical solar data.

## ⚙️ Installation & Setup
To set up this project locally using VS Code:

1. Clone the repository:
   ```bash
   git clone [https://github.com/your-username/SolarGrid-AI.git](https://github.com/your-username/SolarGrid-AI.git)
   cd SolarGrid-AI


2.Create and activate a virtual environment:
Bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS/Linux
source .venv/bin/activate

3.Install dependencies:
Bash
pip install -r requirements.txt