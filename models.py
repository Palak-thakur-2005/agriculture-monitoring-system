from datetime import datetime
from flask_login import UserMixin
from werkzeug.security import generate_password_hash, check_password_hash

from extensions import db, login_manager


class User(UserMixin, db.Model):
    __tablename__ = "users"
    id = db.Column(db.Integer, primary_key=True)
    full_name = db.Column(db.String(120), nullable=False)
    email = db.Column(db.String(120), unique=True, nullable=False, index=True)
    phone = db.Column(db.String(32))
    username = db.Column(db.String(64), unique=True, nullable=False, index=True)
    password_hash = db.Column(db.String(256), nullable=False)
    address = db.Column(db.String(500))
    profile_photo = db.Column(db.String(255))
    is_active = db.Column(db.Boolean, default=True)
    role = db.Column(db.String(20), default="user")  # user | admin
    security_question = db.Column(db.String(255))
    security_answer_hash = db.Column(db.String(256))
    created_at = db.Column(db.DateTime, default=datetime.utcnow)

    farms = db.relationship("Farm", backref="owner", lazy="dynamic", cascade="all, delete-orphan")
    feedbacks = db.relationship("Feedback", backref="user", lazy="dynamic")

    def set_password(self, password):
        self.password_hash = generate_password_hash(password)

    def check_password(self, password):
        return check_password_hash(self.password_hash, password)

    def set_security_answer(self, answer):
        self.security_answer_hash = generate_password_hash(answer.strip().lower())

    def check_security_answer(self, answer):
        if not self.security_answer_hash:
            return False
        return check_password_hash(self.security_answer_hash, answer.strip().lower())


@login_manager.user_loader
def load_user(user_id):
    return User.query.get(int(user_id))


class Farm(db.Model):
    __tablename__ = "farms"
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey("users.id"), nullable=False)
    farm_name = db.Column(db.String(120), nullable=False)
    location_name = db.Column(db.String(200))
    total_area_ha = db.Column(db.Float)
    soil_type = db.Column(db.String(80))
    irrigation_type = db.Column(db.String(80))
    main_crop = db.Column(db.String(80))
    created_at = db.Column(db.DateTime, default=datetime.utcnow)


class CropMonitoringEntry(db.Model):
    """Single form submission of crop/soil monitoring values."""
    __tablename__ = "crop_monitoring_entries"
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey("users.id"), nullable=False)
    farm_id = db.Column(db.Integer, db.ForeignKey("farms.id"))
    temperature = db.Column(db.Float)
    humidity = db.Column(db.Float)
    rainfall = db.Column(db.Float)
    soil_moisture = db.Column(db.Float)
    soil_ph = db.Column(db.Float)
    nitrogen = db.Column(db.Float)
    phosphorus = db.Column(db.Float)
    potassium = db.Column(db.Float)
    crop_season = db.Column(db.String(64))
    crop_name = db.Column(db.String(80))
    previous_yield = db.Column(db.Float)
    is_final = db.Column(db.Boolean, default=True)
    created_at = db.Column(db.DateTime, default=datetime.utcnow)

    user = db.relationship("User", backref=db.backref("monitoring_entries", lazy="dynamic"))
    farm = db.relationship("Farm", backref=db.backref("monitoring_entries", lazy="dynamic"))


class PredictionHistory(db.Model):
    __tablename__ = "prediction_history"
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey("users.id"), nullable=False)
    farm_id = db.Column(db.Integer, db.ForeignKey("farms.id"))
    prediction_type = db.Column(db.String(40), nullable=False)  # crop, soil, yield, risk
    input_json = db.Column(db.Text)
    result_label = db.Column(db.String(255))
    result_detail = db.Column(db.Text)
    created_at = db.Column(db.DateTime, default=datetime.utcnow)

    user = db.relationship("User", backref=db.backref("predictions", lazy="dynamic"))
    farm = db.relationship("Farm", backref=db.backref("predictions", lazy="dynamic"))


class SoilHealthRecord(db.Model):
    __tablename__ = "soil_health_records"
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey("users.id"), nullable=False)
    farm_id = db.Column(db.Integer, db.ForeignKey("farms.id"))
    nitrogen = db.Column(db.Float)
    phosphorus = db.Column(db.Float)
    potassium = db.Column(db.Float)
    soil_ph = db.Column(db.Float)
    soil_moisture = db.Column(db.Float)
    condition_label = db.Column(db.String(40))  # Suitable, Moderate, Poor
    notes = db.Column(db.String(500))
    created_at = db.Column(db.DateTime, default=datetime.utcnow)

    user = db.relationship("User", backref=db.backref("soil_records", lazy="dynamic"))
    farm = db.relationship("Farm", backref=db.backref("soil_records", lazy="dynamic"))


class YieldEstimateRecord(db.Model):
    __tablename__ = "yield_estimates"
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey("users.id"), nullable=False)
    farm_id = db.Column(db.Integer, db.ForeignKey("farms.id"))
    input_json = db.Column(db.Text)
    estimated_yield_kg_ha = db.Column(db.Float)
    created_at = db.Column(db.DateTime, default=datetime.utcnow)

    user = db.relationship("User", backref=db.backref("yield_estimates", lazy="dynamic"))
    farm = db.relationship("Farm", backref=db.backref("yield_estimates", lazy="dynamic"))


class DiseaseRiskRecord(db.Model):
    __tablename__ = "disease_risk_records"
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey("users.id"), nullable=False)
    farm_id = db.Column(db.Integer, db.ForeignKey("farms.id"))
    input_json = db.Column(db.Text)
    risk_category = db.Column(db.String(80))
    status_label = db.Column(db.String(120))
    created_at = db.Column(db.DateTime, default=datetime.utcnow)

    user = db.relationship("User", backref=db.backref("risk_records", lazy="dynamic"))
    farm = db.relationship("Farm", backref=db.backref("risk_records", lazy="dynamic"))


class Feedback(db.Model):
    __tablename__ = "feedback"
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey("users.id"), nullable=False)
    subject = db.Column(db.String(200))
    message = db.Column(db.Text, nullable=False)
    status = db.Column(db.String(40), default="pending")  # pending, resolved
    admin_response = db.Column(db.Text)
    created_at = db.Column(db.DateTime, default=datetime.utcnow)


class Notification(db.Model):
    __tablename__ = "notifications"
    id = db.Column(db.Integer, primary_key=True)
    title = db.Column(db.String(200), nullable=False)
    body = db.Column(db.Text)
    is_active = db.Column(db.Boolean, default=True)
    created_at = db.Column(db.DateTime, default=datetime.utcnow)


class DatasetFile(db.Model):
    __tablename__ = "dataset_files"
    id = db.Column(db.Integer, primary_key=True)
    original_filename = db.Column(db.String(255))
    stored_path = db.Column(db.String(500), nullable=False)
    records_count = db.Column(db.Integer, default=0)
    columns_count = db.Column(db.Integer, default=0)
    upload_date = db.Column(db.DateTime, default=datetime.utcnow)
    is_active = db.Column(db.Boolean, default=True)
    is_training_selected = db.Column(db.Boolean, default=False)


class TrainedModel(db.Model):
    __tablename__ = "trained_models"
    id = db.Column(db.Integer, primary_key=True)
    name = db.Column(db.String(120))
    algorithm = db.Column(db.String(80))
    model_path = db.Column(db.String(500))
    target_column = db.Column(db.String(80))
    accuracy = db.Column(db.Float)
    precision_score = db.Column(db.Float)
    recall_score = db.Column(db.Float)
    f1_score = db.Column(db.Float)
    confusion_matrix_json = db.Column(db.Text)
    feature_columns_json = db.Column(db.Text)
    label_encoder_json = db.Column(db.Text)
    is_default_crop = db.Column(db.Boolean, default=False)
    is_default_yield = db.Column(db.Boolean, default=False)
    is_default_risk = db.Column(db.Boolean, default=False)
    created_at = db.Column(db.DateTime, default=datetime.utcnow)


class ParameterRange(db.Model):
    __tablename__ = "parameter_ranges"
    id = db.Column(db.Integer, primary_key=True)
    parameter_key = db.Column(db.String(64), unique=True, nullable=False)
    min_value = db.Column(db.Float)
    max_value = db.Column(db.Float)
    label = db.Column(db.String(120))


class CleanedDataset(db.Model):
    __tablename__ = "cleaned_datasets"
    id = db.Column(db.Integer, primary_key=True)
    source_dataset_id = db.Column(db.Integer, db.ForeignKey("dataset_files.id"))
    stored_path = db.Column(db.String(500))
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
