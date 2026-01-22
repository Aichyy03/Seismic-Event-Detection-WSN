# 🌋 Seismic Event Detection via WSN
An end-to-end Machine Learning pipeline and RESTful API for real-time seismic monitoring using MEMS-based Wireless Sensor Network data.

### 🚀 Technical Highlights
* **Signal Processing:** Engineered 27 time-domain statistical features (RMS, Peak-to-Peak, Energy, etc.) from high-dimensional 3-axis accelerometer traces.
* **Machine Learning:** Optimized a **Random Forest** classifier achieving **88% accuracy** in earthquake vs. noise discrimination.
* **API Architecture:** Developed a **FastAPI** backend supporting full CRUD operations and a high-performance `/predict` endpoint.
* **Data Persistence:** Integrated **SQLite** with SQLAlchemy for persistent record-keeping and model prediction logs.

### 🛠 Tech Stack
* **Python Ecosystem:** Scikit-learn, Pandas, NumPy.
* **Deployment:** FastAPI, Uvicorn, SQLite.
