"""
One-off / repeatable enrichment: add yield_kg_per_ha and risk_level to crop_recommendation.csv
Run from project root: python data/_enrich_crop_csv.py
"""
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
CSV_PATH = os.path.join(HERE, "crop_recommendation.csv")

# Approximate typical kg/ha bands per crop (midpoint used as base; row jitter applied)
YIELD_BASE = {
    "rice": 3800,
    "maize": 5500,
    "jute": 2200,
    "cotton": 650,
    "coconut": 10000,
    "papaya": 45000,
    "orange": 28000,
    "apple": 22000,
    "muskmelon": 19000,
    "watermelon": 26000,
    "grapes": 20000,
    "mango": 16000,
    "banana": 42000,
    "pomegranate": 18000,
    "lentil": 1200,
    "blackgram": 1100,
    "mungbean": 1000,
    "mothbeans": 700,
    "pigeonpeas": 1700,
    "kidneybeans": 1600,
    "chickpea": 1800,
    "coffee": 1500,
}


def risk_level_for_row(r: pd.Series) -> str:
    """Rule-based risk from soil/climate extremes (matches training intuition)."""
    stress = 0
    ph = float(r["ph"])
    if ph < 5.5 or ph > 8.2:
        stress += 2
    elif ph < 6.0 or ph > 8.0:
        stress += 1
    h = float(r["humidity"])
    if h < 35 or h > 92:
        stress += 2
    elif h < 45 or h > 88:
        stress += 1
    rf = float(r["rainfall"])
    if rf < 45 or rf > 290:
        stress += 2
    elif rf < 80 or rf > 260:
        stress += 1
    t = float(r["temperature"])
    if t < 12 or t > 38:
        stress += 2
    elif t < 18 or t > 34:
        stress += 1
    n = float(r["N"])
    if n < 25 or n > 140:
        stress += 1
    if stress >= 5:
        return "High"
    if stress >= 2:
        return "Medium"
    return "Low"


def main():
    df = pd.read_csv(CSV_PATH)
    rng = np.random.default_rng(42)

    yields = []
    risks = []
    for _, row in df.iterrows():
        label = str(row["label"])
        base = YIELD_BASE.get(label, 3000)
        # Small multiplicative variation from NPK balance (deterministic noise per row)
        i = row.name
        jitter = 0.85 + 0.3 * rng.random()
        feat = (
            1.0
            + 0.0008 * (float(row["N"]) - 90)
            + 0.0006 * (float(row["P"]) - 42)
            + 0.0006 * (float(row["K"]) - 43)
        )
        feat = max(0.75, min(1.25, feat))
        y = base * jitter * feat
        y = max(300.0, round(y, 1))
        yields.append(y)
        risks.append(risk_level_for_row(row))

    df["yield_kg_per_ha"] = yields
    df["risk_level"] = risks

    orig = [c for c in df.columns if c not in ("yield_kg_per_ha", "risk_level")]
    df = df[orig + ["yield_kg_per_ha", "risk_level"]]

    df.to_csv(CSV_PATH, index=False)
    print(f"Wrote {len(df)} rows to {CSV_PATH}")
    print(df[["label", "yield_kg_per_ha", "risk_level"]].head(3))
    print("risk_level counts:\n", df["risk_level"].value_counts())


if __name__ == "__main__":
    main()
