import json
import os
import shutil
from datetime import datetime

from extensions import db
from models import (
    CropMonitoringEntry,
    DatasetFile,
    Farm,
    Feedback,
    PredictionHistory,
    SoilHealthRecord,
    User,
    YieldEstimateRecord,
)


def ensure_folders(config):
    for p in (
        config.UPLOAD_FOLDER,
        config.DATA_FOLDER,
        config.MODELS_FOLDER,
        config.BACKUP_FOLDER,
        os.path.join(config.UPLOAD_FOLDER, "profiles"),
    ):
        os.makedirs(p, exist_ok=True)


def allowed_file(filename, allowed_ext):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in allowed_ext


def export_backup(config):
    """Export key tables to JSON for local backup."""
    data = {
        "exported_at": datetime.utcnow().isoformat(),
        "users": [],
        "farms": [],
        "predictions": [],
        "monitoring": [],
        "feedback": [],
    }
    for u in User.query.all():
        data["users"].append(
            {
                "id": u.id,
                "full_name": u.full_name,
                "email": u.email,
                "phone": u.phone,
                "username": u.username,
                "password_hash": u.password_hash,
                "address": u.address,
                "profile_photo": u.profile_photo,
                "is_active": u.is_active,
                "role": u.role,
                "security_question": u.security_question,
                "security_answer_hash": u.security_answer_hash,
                "created_at": u.created_at.isoformat() if u.created_at else None,
            }
        )
    for f in Farm.query.all():
        data["farms"].append(
            {
                "id": f.id,
                "user_id": f.user_id,
                "farm_name": f.farm_name,
                "location_name": f.location_name,
                "total_area_ha": f.total_area_ha,
                "soil_type": f.soil_type,
                "irrigation_type": f.irrigation_type,
                "main_crop": f.main_crop,
                "created_at": f.created_at.isoformat() if f.created_at else None,
            }
        )
    for p in PredictionHistory.query.all():
        data["predictions"].append(
            {
                "id": p.id,
                "user_id": p.user_id,
                "farm_id": p.farm_id,
                "prediction_type": p.prediction_type,
                "input_json": p.input_json,
                "result_label": p.result_label,
                "result_detail": p.result_detail,
                "created_at": p.created_at.isoformat() if p.created_at else None,
            }
        )
    for m in CropMonitoringEntry.query.all():
        data["monitoring"].append(
            {
                "id": m.id,
                "user_id": m.user_id,
                "farm_id": m.farm_id,
                "temperature": m.temperature,
                "humidity": m.humidity,
                "rainfall": m.rainfall,
                "soil_moisture": m.soil_moisture,
                "soil_ph": m.soil_ph,
                "nitrogen": m.nitrogen,
                "phosphorus": m.phosphorus,
                "potassium": m.potassium,
                "crop_season": m.crop_season,
                "crop_name": m.crop_name,
                "previous_yield": m.previous_yield,
                "is_final": m.is_final,
                "created_at": m.created_at.isoformat() if m.created_at else None,
            }
        )
    for fb in Feedback.query.all():
        data["feedback"].append(
            {
                "id": fb.id,
                "user_id": fb.user_id,
                "subject": fb.subject,
                "message": fb.message,
                "status": fb.status,
                "admin_response": fb.admin_response,
                "created_at": fb.created_at.isoformat() if fb.created_at else None,
            }
        )
    ts = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
    path = os.path.join(config.BACKUP_FOLDER, f"backup_{ts}.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    return path


def restore_backup(config, filepath):
    """Restore from JSON backup (merge by recreating missing rows)."""
    with open(filepath, encoding="utf-8") as f:
        data = json.load(f)
    if "users" in data:
        for row in data["users"]:
            if User.query.get(row.get("id")):
                continue
            u = User(
                id=row["id"],
                full_name=row["full_name"],
                email=row["email"],
                phone=row.get("phone"),
                username=row["username"],
                password_hash=row["password_hash"],
                address=row.get("address"),
                profile_photo=row.get("profile_photo"),
                is_active=row.get("is_active", True),
                role=row.get("role", "user"),
                security_question=row.get("security_question"),
                security_answer_hash=row.get("security_answer_hash"),
            )
            db.session.add(u)
        db.session.commit()
    # Simplified: farms and others similar — full restore may need ID reset
    return True


def copy_sqlite_backup(config):
    """Copy SQLite file as binary backup."""
    db_uri = config.SQLALCHEMY_DATABASE_URI
    if not db_uri.startswith("sqlite:///"):
        return None
    path = db_uri.replace("sqlite:///", "")
    if not os.path.isfile(path):
        return None
    ts = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
    dest = os.path.join(config.BACKUP_FOLDER, f"db_{ts}.sqlite3")
    shutil.copy2(path, dest)
    return dest
