"""Local ML: preprocessing, training, prediction — no external APIs."""
import json
import os
import pickle
import warnings
from datetime import datetime

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

warnings.filterwarnings("ignore")

# Agronomic + weather inputs users actually provide on prediction forms (matches crop_recommendation-style CSVs).
CORE_NUMERIC_FEATURES = ["N", "P", "K", "temperature", "humidity", "rainfall", "ph"]
# Targets / leakage: do not use as inputs when training a different head (user cannot know these at recommendation time).
LEAKAGE_OR_OTHER_TARGET_COLS = frozenset({"yield_kg_per_ha", "risk_level"})


def _data_folder_from_config(config):
    """Resolve data directory from Flask/config; default matches config.BASE_DIR/data."""
    if hasattr(config, "get"):
        folder = config.get("DATA_FOLDER")
    else:
        folder = getattr(config, "DATA_FOLDER", None)
    if folder:
        return folder
    return os.path.join(os.path.abspath(os.path.dirname(__file__)), "data")


def get_active_csv_path(dataset_model, config):
    """Resolve path to CSV for training: selected dataset or default data folder."""
    from models import DatasetFile

    selected = DatasetFile.query.filter_by(is_training_selected=True, is_active=True).first()
    if selected and os.path.isfile(selected.stored_path):
        return selected.stored_path
    default = os.path.join(_data_folder_from_config(config), "crop_recommendation.csv")
    if os.path.isfile(default):
        return default
    return None


def load_csv(path):
    df = pd.read_csv(path)
    return df


def align_core_feature_names(df):
    """Rename columns that differ only by case (e.g. n → N) so training matches form field names."""
    df = df.copy()
    rename = {}
    for want in CORE_NUMERIC_FEATURES:
        if want in df.columns:
            continue
        wl = want.lower()
        for c in df.columns:
            if str(c).lower() == wl and c != want:
                rename[c] = want
                break
    if rename:
        df = df.rename(columns=rename)
    return df


def preprocess_dataframe(df, target_col, drop_duplicates=True):
    df = df.copy()
    df = df.dropna(how="all")
    if drop_duplicates:
        df = df.drop_duplicates()
    if target_col not in df.columns:
        raise ValueError(f"Target column '{target_col}' not found in dataset.")
    df = df.dropna(subset=[target_col])
    y_raw = df[target_col]
    X = df.drop(columns=[target_col])
    numeric_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = [c for c in X.columns if c not in numeric_cols]
    for c in numeric_cols:
        X[c] = pd.to_numeric(X[c], errors="coerce")
    X = X.replace([np.inf, -np.inf], np.nan)
    num_imputer = SimpleImputer(strategy="median")
    if numeric_cols:
        X[numeric_cols] = num_imputer.fit_transform(X[numeric_cols])
    label_encoders = {}
    for c in cat_cols:
        le = LabelEncoder()
        X[c] = X[c].astype(str).fillna("unknown")
        X[c] = le.fit_transform(X[c])
        label_encoders[c] = le.classes_.tolist()
    # category / string dtypes are not object; without this, crop labels like "rice" hit astype(float).
    if pd.api.types.is_numeric_dtype(y_raw):
        y = pd.to_numeric(y_raw, errors="coerce").values.astype(float)
        le_y = None
    else:
        le_y = LabelEncoder()
        y = le_y.fit_transform(y_raw.astype(str))
        label_encoders["__target__"] = le_y.classes_.tolist()
    return X, y, numeric_cols, cat_cols, label_encoders, le_y


def build_preprocess_inspection(df):
    """Admin inspection: missing, duplicates, dtypes."""
    missing = df.isnull().sum().to_dict()
    dup_count = int(df.duplicated().sum())
    dtypes = {c: str(t) for c, t in df.dtypes.items()}
    return {"missing": missing, "duplicate_rows": dup_count, "dtypes": dtypes, "rows": len(df)}


def _feature_columns_for_crop(df, target_col):
    """Use only fields available at inference time; never treat yield/risk as crop inputs."""
    present_core = [c for c in CORE_NUMERIC_FEATURES if c in df.columns]
    if len(present_core) >= 3:
        return present_core
    return [
        c
        for c in df.columns
        if c != target_col and c not in LEAKAGE_OR_OTHER_TARGET_COLS
    ]


def _feature_columns_for_yield(df, target_col):
    """Predict yield from soil/weather and optional crop name — not from risk band or target."""
    cols = [c for c in CORE_NUMERIC_FEATURES if c in df.columns]
    if "label" in df.columns and "label" != target_col:
        cols.append("label")
    if len(cols) >= 3:
        return cols
    return [
        c
        for c in df.columns
        if c != target_col and c not in LEAKAGE_OR_OTHER_TARGET_COLS
    ]


def _feature_columns_for_risk(df, target_col):
    """Predict risk from soil/weather and optional crop — not from yield (often unknown pre-harvest)."""
    cols = [c for c in CORE_NUMERIC_FEATURES if c in df.columns]
    if "label" in df.columns and "label" != target_col:
        cols.append("label")
    if len(cols) >= 3:
        return cols
    return [
        c
        for c in df.columns
        if c != target_col and c not in LEAKAGE_OR_OTHER_TARGET_COLS
    ]


def preprocess_dataframe_subset(df, feature_cols, target_col, drop_duplicates=True):
    """Like preprocess_dataframe but only uses ``feature_cols`` + ``target_col``."""
    missing = [c for c in feature_cols if c not in df.columns]
    if missing:
        raise ValueError(f"Missing feature columns: {missing}")
    sub = df[feature_cols + [target_col]].copy()
    return preprocess_dataframe(sub, target_col, drop_duplicates=drop_duplicates)


def train_crop_classifier(csv_path, model_dir, algorithm="RandomForest", test_size=0.2):
    """Train crop recommendation classifier. Expects target column 'label' or last column."""
    df = align_core_feature_names(load_csv(csv_path))
    target = "label" if "label" in df.columns else df.columns[-1]
    feat_cols = _feature_columns_for_crop(df, target)
    X, y, num_cols, cat_cols, encoders, le_y = preprocess_dataframe_subset(df, feat_cols, target)
    stratify = y if len(np.unique(y)) > 1 and len(y) > 10 else None
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=42, stratify=stratify
    )
    clf = RandomForestClassifier(n_estimators=120, max_depth=20, random_state=42, class_weight="balanced")
    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_test)
    acc = float(accuracy_score(y_test, y_pred))
    prec = float(precision_score(y_test, y_pred, average="weighted", zero_division=0))
    rec = float(recall_score(y_test, y_pred, average="weighted", zero_division=0))
    f1 = float(f1_score(y_test, y_pred, average="weighted", zero_division=0))
    cm = confusion_matrix(y_test, y_pred)
    os.makedirs(model_dir, exist_ok=True)
    ts = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
    path = os.path.join(model_dir, f"crop_model_{ts}.pkl")
    payload = {
        "type": "classification",
        "model": clf,
        "feature_columns": list(X.columns),
        "target_name": target,
        "label_encoder_classes": encoders.get("__target__"),
        "encoders_meta": {k: v for k, v in encoders.items() if k != "__target__"},
    }
    with open(path, "wb") as f:
        pickle.dump(payload, f)
    return {
        "path": path,
        "accuracy": acc,
        "precision": prec,
        "recall": rec,
        "f1": f1,
        "confusion_matrix": cm.tolist(),
        "algorithm": algorithm,
        "feature_columns": list(X.columns),
        "label_classes": encoders.get("__target__"),
    }


def train_yield_regressor(csv_path, model_dir, yield_col="yield_kg_per_ha"):
    df = align_core_feature_names(load_csv(csv_path))
    if yield_col not in df.columns:
        return None
    df[yield_col] = pd.to_numeric(df[yield_col], errors="coerce")
    df = df.dropna(subset=[yield_col])
    feat_cols = _feature_columns_for_yield(df, yield_col)
    X, y, _, _, encoders, _ = preprocess_dataframe_subset(df, feat_cols, yield_col)
    if len(y) < 20:
        return None
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    reg = RandomForestRegressor(n_estimators=100, max_depth=15, random_state=42)
    reg.fit(X_train, y_train)
    from sklearn.metrics import mean_absolute_error, r2_score

    y_pred = reg.predict(X_test)
    r2 = float(r2_score(y_test, y_pred))
    mae = float(mean_absolute_error(y_test, y_pred))
    os.makedirs(model_dir, exist_ok=True)
    ts = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
    path = os.path.join(model_dir, f"yield_model_{ts}.pkl")
    payload = {
        "type": "regression",
        "model": reg,
        "feature_columns": list(X.columns),
        "target_name": yield_col,
        "encoders_meta": encoders,
    }
    with open(path, "wb") as f:
        pickle.dump(payload, f)
    return {
        "path": path,
        "accuracy": r2,
        "precision": None,
        "recall": None,
        "f1": None,
        "confusion_matrix": None,
        "algorithm": "RandomForestRegressor",
        "feature_columns": list(X.columns),
        "extra_metrics": {"r2": r2, "mae": mae},
    }


def train_risk_classifier(csv_path, model_dir):
    """Risk categories from column risk_level if present."""
    df = align_core_feature_names(load_csv(csv_path))
    if "risk_level" not in df.columns:
        return None
    target = "risk_level"
    feat_cols = _feature_columns_for_risk(df, target)
    X, y, _, _, encoders, _ = preprocess_dataframe_subset(df, feat_cols, target)
    stratify = y if len(np.unique(y)) > 1 else None
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=stratify
    )
    clf = RandomForestClassifier(n_estimators=80, random_state=42, class_weight="balanced")
    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_test)
    acc = float(accuracy_score(y_test, y_pred))
    prec = float(precision_score(y_test, y_pred, average="weighted", zero_division=0))
    rec = float(recall_score(y_test, y_pred, average="weighted", zero_division=0))
    f1 = float(f1_score(y_test, y_pred, average="weighted", zero_division=0))
    cm = confusion_matrix(y_test, y_pred)
    os.makedirs(model_dir, exist_ok=True)
    ts = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
    path = os.path.join(model_dir, f"risk_model_{ts}.pkl")
    payload = {
        "type": "classification",
        "model": clf,
        "feature_columns": list(X.columns),
        "target_name": target,
        "label_encoder_classes": encoders.get("__target__"),
        "encoders_meta": {k: v for k, v in encoders.items() if k != "__target__"},
    }
    with open(path, "wb") as f:
        pickle.dump(payload, f)
    return {
        "path": path,
        "accuracy": acc,
        "precision": prec,
        "recall": rec,
        "f1": f1,
        "confusion_matrix": cm.tolist(),
        "algorithm": "RandomForest (risk)",
        "feature_columns": list(X.columns),
        "label_classes": encoders.get("__target__"),
    }


def load_model(path):
    with open(path, "rb") as f:
        return pickle.load(f)


def _encode_categorical(classes, val):
    """Map a raw value to LabelEncoder-style integer; unknown → middle class to reduce first-class bias."""
    if not classes:
        return 0
    sval = str(val).strip()
    if sval in classes:
        return classes.index(sval)
    return min(len(classes) // 2, len(classes) - 1)


def predict_crop(payload, feature_vector_dict):
    """feature_vector_dict keys must match training feature columns."""
    model = payload["model"]
    cols = payload["feature_columns"]
    row = []
    enc_meta = payload.get("encoders_meta") or {}
    for c in cols:
        val = feature_vector_dict.get(c)
        if val is None:
            val = 0
        if c in enc_meta:
            row.append(_encode_categorical(enc_meta[c], val))
        else:
            try:
                row.append(float(val))
            except (TypeError, ValueError):
                row.append(0.0)
    x = np.array(row, dtype=float).reshape(1, -1)
    pred = model.predict(x)[0]
    classes = payload.get("label_encoder_classes")
    if classes is not None and int(pred) < len(classes):
        return str(classes[int(pred)])
    return str(pred)


def predict_regression(payload, feature_vector_dict):
    model = payload["model"]
    cols = payload["feature_columns"]
    enc_meta = payload.get("encoders_meta") or {}
    row = []
    for c in cols:
        val = feature_vector_dict.get(c)
        if val is None:
            val = 0
        if c in enc_meta:
            row.append(_encode_categorical(enc_meta[c], val))
        else:
            try:
                row.append(float(val))
            except (TypeError, ValueError):
                row.append(0.0)
    x = np.array(row, dtype=float).reshape(1, -1)
    return float(model.predict(x)[0])


def soil_condition_rule_based(n, p, k, ph, moisture):
    """Map NPK + pH + moisture to Suitable / Moderate / Poor."""
    score = 0
    if 250 <= n <= 400:
        score += 2
    elif 150 <= n <= 500:
        score += 1
    if 20 <= p <= 60:
        score += 2
    elif 10 <= p <= 80:
        score += 1
    if 150 <= k <= 350:
        score += 2
    elif 100 <= k <= 400:
        score += 1
    if 6.0 <= ph <= 7.5:
        score += 2
    elif 5.5 <= ph <= 8.0:
        score += 1
    if 25 <= moisture <= 60:
        score += 2
    elif 15 <= moisture <= 75:
        score += 1
    if score >= 8:
        return "Suitable"
    if score >= 5:
        return "Moderate"
    return "Poor"


def save_cleaned_csv(df, out_dir, basename="cleaned.csv"):
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, basename)
    df.to_csv(path, index=False)
    return path
