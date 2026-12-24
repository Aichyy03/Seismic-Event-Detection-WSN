import os
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import make_scorer, recall_score
from sklearn.model_selection import RepeatedStratifiedKFold, cross_validate
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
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
    import h5py  # yalnızca ham veriden özellik çıkarırken gerekir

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
# MODEL
# -------------------------------------------------
def build_model():
    """
    Veride deprem kayıtları gürültüden yaklaşık 8 kat fazla. Ağırlıklandırma
    olmadan model her kayda "deprem" diyerek %88 doğruluk alıyor ama hiçbir
    gürültüyü tanımıyor. class_weight="balanced" iki sınıfa eşit önem verir,
    sığ ağaçlar da az sayıdaki gürültü kaydının ezberlenmesini önler.
    """
    return make_pipeline(
        StandardScaler(),
        RandomForestClassifier(
            n_estimators=300,
            max_depth=3,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1,
        ),
    )


def evaluate(X, y):
    """5 katlı çapraz doğrulamayı 5 kez tekrarlar ve ortalamaları yazar."""
    scoring = {
        "Balanced accuracy": "balanced_accuracy",
        "Earthquakes found": "recall",
        "Noise recognized": make_scorer(recall_score, pos_label=0),
        "ROC AUC": "roc_auc",
        "Accuracy": "accuracy",
    }
    folds = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=42)
    result = cross_validate(build_model(), X, y, cv=folds, scoring=scoring)

    print(f"\nAlways answering 'earthquake' gives accuracy {y.mean():.2f}, balanced accuracy 0.50")
    for name in scoring:
        print(f"{name:<18} {result['test_' + name].mean():.2f}")


# -------------------------------------------------
# MAIN
# -------------------------------------------------
def load_records() -> pd.DataFrame:
    """Ham dalga formları varsa özellikleri yeniden çıkarır, yoksa records.csv'yi okur."""
    if not os.path.exists(EARTHQUAKE_H5):
        print(f"Raw waveforms not found, using {RECORDS_CSV}")
        return pd.read_csv(RECORDS_CSV)

    df_eq = load_dataset(EARTHQUAKE_H5, EARTHQUAKE_META, label=1)
    df_noise = load_dataset(NOISE_H5, NOISE_META, label=0)
    df = pd.concat([df_eq, df_noise], ignore_index=True)
    df.to_csv(RECORDS_CSV, index=False)
    return df


def main():
    df = load_records()
    print("Records:", len(df), "| earthquake:", (df.label == 1).sum(), "| noise:", (df.label == 0).sum())

    X = df.drop(columns=["label", "trace_key"]).values
    y = df["label"].values

    evaluate(X, y)

    # Yayınlanan model tüm kayıtlarla eğitilir
    scaler, classifier = build_model().fit(X, y)
    joblib.dump(classifier, MODEL_PATH)
    joblib.dump(scaler, SCALER_PATH)
    print(f"\nSaved {MODEL_PATH} and {SCALER_PATH}")


if __name__ == "__main__":
    main()
