from fastapi import FastAPI, HTTPException, Depends
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Optional

from sqlalchemy import create_engine, Column, Integer, Float, String
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker, Session

import joblib
import numpy as np

# ------------------------------------
# DB AYARLARI
# ------------------------------------
SQLALCHEMY_DATABASE_URL = "sqlite:///./quake.db"

engine = create_engine(
    SQLALCHEMY_DATABASE_URL,
    connect_args={"check_same_thread": False}  # SQLite için gerekli
)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

Base = declarative_base()

# ------------------------------------
# ML MODEL & SCALER YÜKLEME
# ------------------------------------
MODEL_PATH = "model.joblib"
SCALER_PATH = "scaler.joblib"

try:
    model = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
    print("Model and scaler loaded.")
except Exception as e:
    print("WARNING: Could not load model/scaler:", e)
    model = None
    scaler = None

# ------------------------------------
# FEATURE LİSTESİ
# ------------------------------------
FEATURE_COLUMNS = [
    "x_mean", "x_std", "x_max", "x_min", "x_ptp", "x_rms", "x_abs_mean", "x_energy",
    "y_mean", "y_std", "y_max", "y_min", "y_ptp", "y_rms", "y_abs_mean", "y_energy",
    "z_mean", "z_std", "z_max", "z_min", "z_ptp", "z_rms", "z_abs_mean", "z_energy",
    "xy_corr", "xz_corr", "yz_corr"
]

# ------------------------------------
# SQLALCHEMY MODEL
# ------------------------------------
class Record(Base):
    __tablename__ = "records"

    id = Column(Integer, primary_key=True, index=True)
    trace_key = Column(String, nullable=True)

    x_mean = Column(Float)
    x_std = Column(Float)
    x_max = Column(Float)
    x_min = Column(Float)
    x_ptp = Column(Float)
    x_rms = Column(Float)
    x_abs_mean = Column(Float)
    x_energy = Column(Float)

    y_mean = Column(Float)
    y_std = Column(Float)
    y_max = Column(Float)
    y_min = Column(Float)
    y_ptp = Column(Float)
    y_rms = Column(Float)
    y_abs_mean = Column(Float)
    y_energy = Column(Float)

    z_mean = Column(Float)
    z_std = Column(Float)
    z_max = Column(Float)
    z_min = Column(Float)
    z_ptp = Column(Float)
    z_rms = Column(Float)
    z_abs_mean = Column(Float)
    z_energy = Column(Float)

    xy_corr = Column(Float)
    xz_corr = Column(Float)
    yz_corr = Column(Float)

    label = Column(Integer, nullable=True)           # gerçek etiket (0/1)
    predicted_label = Column(Integer, nullable=True) # model tahmini
    probability = Column(Float, nullable=True)       # earthquake olasılığı


# DB tablolarını oluştur
Base.metadata.create_all(bind=engine)

# ------------------------------------
# Pydantic Şemalar
# ------------------------------------
class RecordBase(BaseModel):
    trace_key: Optional[str] = None

    x_mean: float
    x_std: float
    x_max: float
    x_min: float
    x_ptp: float
    x_rms: float
    x_abs_mean: float
    x_energy: float

    y_mean: float
    y_std: float
    y_max: float
    y_min: float
    y_ptp: float
    y_rms: float
    y_abs_mean: float
    y_energy: float

    z_mean: float
    z_std: float
    z_max: float
    z_min: float
    z_ptp: float
    z_rms: float
    z_abs_mean: float
    z_energy: float

    xy_corr: float
    xz_corr: float
    yz_corr: float

    label: Optional[int] = None


class RecordCreate(RecordBase):
    pass


class RecordUpdate(BaseModel):
    trace_key: Optional[str] = None

    x_mean: Optional[float] = None
    x_std: Optional[float] = None
    x_max: Optional[float] = None
    x_min: Optional[float] = None
    x_ptp: Optional[float] = None
    x_rms: Optional[float] = None
    x_abs_mean: Optional[float] = None
    x_energy: Optional[float] = None

    y_mean: Optional[float] = None
    y_std: Optional[float] = None
    y_max: Optional[float] = None
    y_min: Optional[float] = None
    y_ptp: Optional[float] = None
    y_rms: Optional[float] = None
    y_abs_mean: Optional[float] = None
    y_energy: Optional[float] = None

    z_mean: Optional[float] = None
    z_std: Optional[float] = None
    z_max: Optional[float] = None
    z_min: Optional[float] = None
    z_ptp: Optional[float] = None
    z_rms: Optional[float] = None
    z_abs_mean: Optional[float] = None
    z_energy: Optional[float] = None

    xy_corr: Optional[float] = None
    xz_corr: Optional[float] = None
    yz_corr: Optional[float] = None

    label: Optional[int] = None
    predicted_label: Optional[int] = None
    probability: Optional[float] = None


class RecordOut(RecordBase):
    id: int
    predicted_label: Optional[int] = None
    probability: Optional[float] = None

    class Config:
        orm_mode = True


class PredictInput(BaseModel):
    x_mean: float
    x_std: float
    x_max: float
    x_min: float
    x_ptp: float
    x_rms: float
    x_abs_mean: float
    x_energy: float

    y_mean: float
    y_std: float
    y_max: float
    y_min: float
    y_ptp: float
    y_rms: float
    y_abs_mean: float
    y_energy: float

    z_mean: float
    z_std: float
    z_max: float
    z_min: float
    z_ptp: float
    z_rms: float
    z_abs_mean: float
    z_energy: float

    xy_corr: float
    xz_corr: float
    yz_corr: float


class PredictOutput(BaseModel):
    predicted_label: int   # 1: earthquake, 0: noise
    probability: float


# ------------------------------------
# FastAPI APP
# ------------------------------------
app = FastAPI(
    title="WSN Seismic Event Detection API",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# DB session dependency
def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


# ------------------------------------
# Helper: ML tahmini
# ------------------------------------
def predict_proba_from_features(features: dict) -> (int, float):
    if model is None or scaler is None:
        raise RuntimeError("Model or scaler not loaded.")

    x_list = [features[col] for col in FEATURE_COLUMNS]
    x_arr = np.array(x_list).reshape(1, -1)

    x_scaled = scaler.transform(x_arr)
    proba = model.predict_proba(x_scaled)[0]  # [noise_prob, earthquake_prob]

    predicted_label = int(np.argmax(proba))
    prob_earthquake = float(proba[1])

    return predicted_label, prob_earthquake


# ------------------------------------
# CRUD ENDPOINTLERİ
# ------------------------------------
@app.get("/records", response_model=List[RecordOut])
def read_records(skip: int = 0, limit: int = 100, db: Session = Depends(get_db)):
    records = db.query(Record).offset(skip).limit(limit).all()
    return records


@app.get("/records/{record_id}", response_model=RecordOut)
def read_record(record_id: int, db: Session = Depends(get_db)):
    record = db.query(Record).filter(Record.id == record_id).first()
    if not record:
        raise HTTPException(status_code=404, detail="Record not found")
    return record


@app.post("/records", response_model=RecordOut)
def create_record(record_in: RecordCreate, db: Session = Depends(get_db)):
    record = Record(**record_in.dict())

    # İstersen yeni kayıt eklenirken otomatik tahmin yapsın
    try:
        feats = {col: getattr(record_in, col) for col in FEATURE_COLUMNS}
        pred_label, prob = predict_proba_from_features(feats)
        record.predicted_label = pred_label
        record.probability = prob
    except Exception as e:
        print("Prediction error in POST /records:", e)

    db.add(record)
    db.commit()
    db.refresh(record)
    return record


@app.put("/records/{record_id}", response_model=RecordOut)
def update_record(record_id: int, record_in: RecordUpdate, db: Session = Depends(get_db)):
    record = db.query(Record).filter(Record.id == record_id).first()
    if not record:
        raise HTTPException(status_code=404, detail="Record not found")

    update_data = record_in.dict(exclude_unset=True)
    for field, value in update_data.items():
        setattr(record, field, value)

    db.commit()
    db.refresh(record)
    return record


@app.delete("/records/{record_id}")
def delete_record(record_id: int, db: Session = Depends(get_db)):
    record = db.query(Record).filter(Record.id == record_id).first()
    if not record:
        raise HTTPException(status_code=404, detail="Record not found")

    db.delete(record)
    db.commit()
    return {"detail": "Record deleted"}


# ------------------------------------
# PREDICT ENDPOINT
# ------------------------------------
@app.post("/predict", response_model=PredictOutput)
def predict(input_data: PredictInput):
    feats = input_data.dict()
    try:
        pred_label, prob = predict_proba_from_features(feats)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

    return PredictOutput(predicted_label=pred_label, probability=prob)
