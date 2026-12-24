# 🌋 Seismic Event Detection via WSN
A machine learning pipeline and REST API that classify recordings from MEMS accelerometers in a wireless sensor network as **earthquake** or **noise**.

### 🚀 How it works
* **Features:** Each three-axis recording becomes 27 statistics: eight per axis (RMS, peak-to-peak, energy and others) and three correlations between axes.
* **Model:** A class-weighted **Random Forest** (Scikit-learn), trained on 371 labeled recordings.
* **API:** **FastAPI** with a `/predict` endpoint and create, read, update and delete endpoints for records.
* **Storage:** Records and predictions are kept in **SQLite** through SQLAlchemy.

### 📊 Results
The data set has 328 earthquakes and only 43 noise recordings. Always answering "earthquake" would already be 88% accurate, so accuracy alone says little here. The first version of the model did almost exactly that.

Giving both classes equal weight fixed it. Averages over 5-fold cross-validation, repeated 5 times:

| | Always "earthquake" | First version | Current model |
| --- | --- | --- | --- |
| Balanced accuracy | 0.50 | 0.50 | **0.69** |
| Noise recognized | 0% | 1% | **63%** |
| Earthquakes found | 100% | 99% | 76% |
| Accuracy | 88% | 87% | 74% |

Choosing the model settings with nested cross-validation gives the same balanced accuracy, 0.69. With only 43 noise recordings the figures are rough. More noise data is the clearest way to improve the model.

### ▶️ Run
```bash
pip install -r requirements.txt
python ml_train.py          # evaluates and retrains the model from records.csv
uvicorn main:app --reload   # API docs at http://localhost:8000/docs
```

### 🛠 Tech Stack
Python, Scikit-learn, Pandas, NumPy, FastAPI, Uvicorn, SQLAlchemy, SQLite
