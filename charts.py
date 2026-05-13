"""Charts using matplotlib only (server-side PNG/base64)."""
import base64
import io
from collections import Counter, defaultdict
from datetime import datetime

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def fig_to_base64(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight", dpi=100)
    plt.close(fig)
    buf.seek(0)
    return base64.b64encode(buf.read()).decode("ascii")


def chart_crop_prediction_counts(prediction_rows):
    """prediction_rows: list of dicts or objects with result_label."""
    labels = []
    for p in prediction_rows:
        lbl = getattr(p, "result_label", None) or (p.get("result_label") if isinstance(p, dict) else None)
        if lbl:
            labels.append(str(lbl)[:40])
    if not labels:
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.text(0.5, 0.5, "No data", ha="center", va="center")
        return fig_to_base64(fig)
    c = Counter(labels)
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(list(c.keys()), list(c.values()), color="#2d6a4f")
    ax.set_xticklabels(list(c.keys()), rotation=45, ha="right")
    ax.set_ylabel("Count")
    ax.set_title("Crop-wise prediction count")
    fig.tight_layout()
    return fig_to_base64(fig)


def chart_monthly_monitoring(monitoring_rows):
    months = defaultdict(int)
    for m in monitoring_rows:
        dt = getattr(m, "created_at", None) or (m.get("created_at") if isinstance(m, dict) else None)
        if dt:
            if isinstance(dt, str):
                dt = datetime.fromisoformat(dt.replace("Z", "+00:00"))
            key = dt.strftime("%Y-%m")
            months[key] += 1
    if not months:
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.text(0.5, 0.5, "No data", ha="center", va="center")
        return fig_to_base64(fig)
    keys = sorted(months.keys())
    vals = [months[k] for k in keys]
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(keys, vals, marker="o", color="#40916c")
    ax.set_title("Monthly monitoring entries")
    ax.tick_params(axis="x", rotation=45)
    fig.tight_layout()
    return fig_to_base64(fig)


def chart_soil_trends(soil_rows, param="soil_ph"):
    vals = []
    dates = []
    for s in soil_rows:
        v = getattr(s, param, None) if hasattr(s, param) else None
        if v is None and isinstance(s, dict):
            v = s.get(param)
        if v is not None:
            vals.append(float(v))
            dt = getattr(s, "created_at", None) or s.get("created_at")
            if dt:
                if isinstance(dt, str):
                    dt = datetime.fromisoformat(dt.replace("Z", "+00:00"))
                dates.append(dt)
    if len(vals) < 2:
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.text(0.5, 0.5, "Need more soil records", ha="center", va="center")
        return fig_to_base64(fig)
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(range(len(vals)), vals, color="#52b788")
    ax.set_title(f"Soil parameter trend ({param})")
    ax.set_xlabel("Record index")
    fig.tight_layout()
    return fig_to_base64(fig)


def chart_yield_comparison(yield_rows):
    labels = []
    vals = []
    for y in yield_rows:
        est = getattr(y, "estimated_yield_kg_ha", None)
        if est is None and isinstance(y, dict):
            est = y.get("estimated_yield_kg_ha")
        if est is None:
            continue
        farm = getattr(y, "farm", None)
        name = farm.farm_name if farm else "Farm"
        if isinstance(y, dict):
            name = "Farm"
        labels.append(name[:20])
        vals.append(float(est))
    if not vals:
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.text(0.5, 0.5, "No yield data", ha="center", va="center")
        return fig_to_base64(fig)
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.barh(labels[-15:], vals[-15:], color="#74c69d")
    ax.set_xlabel("Estimated yield (kg/ha)")
    ax.set_title("Yield estimation comparison (recent)")
    fig.tight_layout()
    return fig_to_base64(fig)
