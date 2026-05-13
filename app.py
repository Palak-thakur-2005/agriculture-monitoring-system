import os

from flask import Flask, redirect, request, url_for

from config import Config
from extensions import db, login_manager
from models import DatasetFile, ParameterRange, User


def seed_parameter_ranges():
    defaults = [
        ("temperature", "Temperature (°C)", -5, 55),
        ("humidity", "Humidity (%)", 0, 100),
        ("rainfall", "Rainfall (mm)", 0, 600),
        ("soil_moisture", "Soil moisture (%)", 0, 100),
        ("soil_ph", "Soil pH", 3, 11),
        ("nitrogen", "Nitrogen", 0, 500),
        ("phosphorus", "Phosphorus", 0, 200),
        ("potassium", "Potassium", 0, 500),
    ]
    for key, label, lo, hi in defaults:
        if not ParameterRange.query.filter_by(parameter_key=key).first():
            db.session.add(
                ParameterRange(parameter_key=key, label=label, min_value=lo, max_value=hi)
            )
    db.session.commit()


def ensure_default_dataset_record(app):
    default_csv = os.path.join(app.config["DATA_FOLDER"], "crop_recommendation.csv")
    if not os.path.isfile(default_csv):
        return
    existing = DatasetFile.query.filter(DatasetFile.stored_path == default_csv).first()
    if existing:
        return
    try:
        import pandas as pd

        df = pd.read_csv(default_csv)
        ds = DatasetFile(
            original_filename="crop_recommendation.csv",
            stored_path=default_csv,
            records_count=len(df),
            columns_count=len(df.columns),
            is_training_selected=True,
        )
        db.session.add(ds)
        db.session.commit()
    except Exception:
        db.session.rollback()


def ensure_admin_user(app):
    if User.query.filter_by(role="admin").first():
        return
    existing = User.query.filter_by(username="admin").first()
    if existing:
        existing.role = "admin"
        if not existing.security_question:
            existing.security_question = "What is the system name?"
            existing.set_security_answer("agriculture monitoring")
        db.session.commit()
        return
    admin = User(
        full_name="System Administrator",
        email="admin@agrimonitor.local",
        phone="0000000000",
        username="admin",
        role="admin",
    )
    admin.set_password(os.environ.get("ADMIN_PASSWORD", "admin123"))
    admin.security_question = "What is the system name?"
    admin.set_security_answer("agriculture monitoring")
    db.session.add(admin)
    db.session.commit()


def create_app(config_class=Config):
    app = Flask(__name__)
    app.config.from_object(config_class)

    os.makedirs(app.instance_path, exist_ok=True)
    os.makedirs(app.config["UPLOAD_FOLDER"], exist_ok=True)
    os.makedirs(os.path.join(app.config["UPLOAD_FOLDER"], "profiles"), exist_ok=True)
    os.makedirs(app.config["DATA_FOLDER"], exist_ok=True)
    os.makedirs(app.config["MODELS_FOLDER"], exist_ok=True)
    os.makedirs(app.config["BACKUP_FOLDER"], exist_ok=True)

    db.init_app(app)
    login_manager.init_app(app)

    from routes_main import bp as main_bp
    from routes_auth import bp as auth_bp
    from routes_user import bp as user_bp
    from routes_admin import bp as admin_bp

    app.register_blueprint(main_bp)
    app.register_blueprint(auth_bp)
    app.register_blueprint(user_bp)
    app.register_blueprint(admin_bp)

    @app.route("/favicon.ico")
    def favicon():
        return ("", 204)

    @app.context_processor
    def inject_endpoint():
        return {"ep": request.endpoint}

    with app.app_context():
        import models  # noqa: F401

        db.create_all()
        seed_parameter_ranges()
        ensure_default_dataset_record(app)
        ensure_admin_user(app)

    return app


app = create_app()

if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=5000)
