import os
import h5py
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix
import joblib

# -------------------------------------------------
# AYARLAR
# -------------------------------------------------
DATA_DIR = "data"
EARTHQUAKE_DIR = os.path.join(DATA_DIR, "dataset_earthquakes")
NOISE_DIR = os.path.join(DATA_DIR, "dataset_noise")

EARTHQUAKE_H5 = os.path.join(EARTHQUAKE_DIR, "waveforms.hdf5")
EARTHQUAKE_META = os.path.join(EARTHQUAKE_DIR, "metadata.csv")  # Şimdilik kullanmıyoruz

NOISE_H5 = os.path.join(NOISE_DIR, "waveforms.hdf5")
NOISE_META = os.path.join(NOISE_DIR, "metadata.csv")

MODEL_PATH = "model.joblib"
SCALER_PATH = "scaler.joblib"
RECORDS_CSV = "records.csv"


# -------------------------------------------------
# FEATURE EXTRACTION
# trace: numpy array, shape = (3, n_samples)
# -------------------------------------------------
def extract_features_from_trace(trace: np.ndarray) -> dict:
    """
    3 eksenli (X, Y, Z) ivme sinyalinden istatistiksel özellikler çıkarır.
    trace shape: (3, n_samples)
    """
    if trace.shape[0] != 3:
        raise ValueError(f"Trace first dimension must be 3 axes, got {trace.shape}")

    feats = {}
    axis_names = ["x", "y", "z"]

    for i, axis in enumerate(axis_names):
        signal = trace[i, :]

        feats[f"{axis}_mean"] = float(np.mean(signal))
        feats[f"{axis}_std"] = float(np.std(signal))
        feats[f"{axis}_max"] = float(np.max(signal))
        feats[f"{axis}_min"] = float(np.min(signal))
        feats[f"{axis}_ptp"] = float(np.ptp(signal))  # max - min
        feats[f"{axis}_rms"] = float(np.sqrt(np.mean(signal**2)))
        feats[f"{axis}_abs_mean"] = float(np.mean(np.abs(signal)))
        feats[f"{axis}_energy"] = float(np.sum(signal**2))

    # Eksenler arası korelasyonlar
    x = trace[0, :]
    y = trace[1, :]
    z = trace[2, :]

    feats["xy_corr"] = float(np.corrcoef(x, y)[0, 1])
    feats["xz_corr"] = float(np.corrcoef(x, z)[0, 1])
    feats["yz_corr"] = float(np.corrcoef(y, z)[0, 1])

    return feats


# -------------------------------------------------
# DATASET YÜKLEME
# -------------------------------------------------
def load_dataset(h5_path: str, meta_path: str, label: int) -> pd.DataFrame:
    """
    Bu dataset yapısında waveforms.hdf5 içinde:
        /data/bucket0  şeklinde bir dataset var:
        shape = (N_traces, 3, N_samples)

    Her trace için feature çıkarıp, label ekleyerek
    çok satırlı bir DataFrame döndürür.
    """
    print(f"Loading dataset from: {h5_path}")

    with h5py.File(h5_path, "r") as f:
        if "data" not in f.keys():
            raise ValueError("Expected 'data' group in HDF5 file.")

        data_group = f["data"]
        keys = list(data_group.keys())
        if len(keys) == 0:
            raise ValueError("No dataset found inside '/data' group.")

        key = keys[0]  # örn. 'bucket0'
        print(f"  Using dataset key: {key}")

        data = data_group[key][()]  # shape: (N_traces, 3, N_samples)
        print(f"  Dataset shape: {data.shape}")

        n_traces = data.shape[0]
        features_list = []

        for i in range(n_traces):
            trace = data[i, :, :]  # shape: (3, N_samples)
            feats = extract_features_from_trace(trace)
            feats["trace_key"] = f"{key}_{i}"
            feats["label"] = label
            features_list.append(feats)

        df = pd.DataFrame(features_list)
        return df


# -------------------------------------------------
# MAIN
# -------------------------------------------------
def main():
    # Earthquake (label=1) ve Noise (label=0) datasetlerini yükle
    df_eq = load_dataset(EARTHQUAKE_H5, EARTHQUAKE_META, label=1)
    df_noise = load_dataset(NOISE_H5, NOISE_META, label=0)

    # Tek DataFrame'de birleştir
    df_all = pd.concat([df_eq, df_noise], ignore_index=True)
    print("\nCombined dataset shape:", df_all.shape)
    print(df_all[["trace_key", "label"]].head())

    # Feature ve label ayır
    feature_cols = [c for c in df_all.columns if c not in ["label", "trace_key"]]
    X = df_all[feature_cols].values
    y = df_all["label"].values

    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=y
    )

    # Ölçekleme
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Model
    clf = RandomForestClassifier(
        n_estimators=200,
        random_state=42,
        n_jobs=-1
    )
    clf.fit(X_train_scaled, y_train)

    # Değerlendirme
    y_pred = clf.predict(X_test_scaled)
    print("\n=== Classification Report ===")
    print(classification_report(y_test, y_pred, zero_division=0))
    print("=== Confusion Matrix ===")
    print(confusion_matrix(y_test, y_pred))

    # Model ve scaler kaydet
    joblib.dump(clf, MODEL_PATH)
    joblib.dump(scaler, SCALER_PATH)
    print(f"\nModel saved to {MODEL_PATH}")
    print(f"Scaler saved to {SCALER_PATH}")

    # FastAPI CRUD için tüm kayıtları CSV'ye yaz
    df_all.to_csv(RECORDS_CSV, index=False)
    print(f"All records saved to {RECORDS_CSV}")
    print("\nDone.")


if __name__ == "__main__":
    main()
