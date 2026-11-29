# FDM 3D Print Quality Predictor

A B.Tech Mechanical Engineering Major Project (IIEST Shibpur) for predicting six mechanical and physical properties of Fused Deposition Modelling (FDM) parts across 10 polymer materials and 14 normalised infill patterns using a Stacking Ensemble (`GBR + RF → Ridge`).

## Features
- **Overview:** Custom Excel file upload, dynamic KPIs, full-width Statistical Summary, pre-trained model performance (`Mean R² = 0.856`), and correlation matrix.
- **Data Visualisation:** Interactive 5-tab explorer (Distributions, Parameter Effects with material isolation, Material Comparison, Infill Analysis, and Scatter Explorer).
- **Predict Properties:** Continuous numerical inputs, non-blocking progress bar, physical bounds, extrapolation warnings, and analytical mechanics consistency check ($\sigma = F / A$).

## Run Locally
```bash
pip install -r requirements.txt
streamlit run dashboard.py
```

## Dataset Citation
Aktepe, E., & Ergün, U. (2026). *HMQ-ES-Stack-GBR: A Hybrid Ensemble Learning Model for Mechanical and Physical Quality Prediction in FDM 3D Printing*. Micromachines.
