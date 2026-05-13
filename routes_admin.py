import json
import os
from collections import Counter
from datetime import datetime

import pandas as pd
from flask import (
    Blueprint,
    Response,
    current_app,
    flash,
    redirect,
    render_template,
    request,
    url_for,
)
from flask_login import current_user, login_required
from werkzeug.utils import secure_filename

from extensions import db
from ml_service import (
    build_preprocess_inspection,
    get_active_csv_path,
    load_csv,
    save_cleaned_csv,
    train_crop_classifier,
    train_risk_classifier,
    train_yield_regressor,
)
from models import (
    CropMonitoringEntry,
    DatasetFile,
    DiseaseRiskRecord,
    Farm,
    Feedback,
    Notification,
    ParameterRange,
    PredictionHistory,
    SoilHealthRecord,
    TrainedModel,
    User,
    YieldEstimateRecord,
)
from reports import build_csv_report, build_pdf_report
from utils import allowed_file, copy_sqlite_backup, export_backup, restore_backup

bp = Blueprint("admin", __name__, url_prefix="/admin")


def require_admin():
    if not current_user.is_authenticated or current_user.role != "admin":
        flash("Admin access only.", "danger")
        return False
    return True


@bp.route("/login", methods=["GET", "POST"])
def login():
    if current_user.is_authenticated and current_user.role == "admin":
        return redirect(url_for("admin.dashboard"))
    if request.method == "POST":
        identifier = (request.form.get("username") or "").strip()
        password = request.form.get("password") or ""
        user = User.query.filter(
            ((User.username == identifier) | (User.email == identifier)) & (User.role == "admin")
        ).first()
        if not user or not user.check_password(password):
            flash("Invalid admin credentials.", "danger")
            return render_template("admin/login.html")
        from flask_login import login_user

        login_user(user, remember=True)
        return redirect(url_for("admin.dashboard"))
    return render_template("admin/login.html")


@bp.route("/dashboard")
@login_required
def dashboard():
    if not require_admin():
        return redirect(url_for("auth.login"))
    nu = User.query.filter_by(role="user").count()
    nf = Farm.query.count()
    nm = CropMonitoringEntry.query.count()
    np = PredictionHistory.query.count()
    nd = DatasetFile.query.filter_by(is_active=True).count()
    nfback = Feedback.query.count()
    nnotify = Notification.query.filter_by(is_active=True).count()
    recent_preds = PredictionHistory.query.order_by(PredictionHistory.created_at.desc()).limit(12).all()
    recent_fb = Feedback.query.order_by(Feedback.created_at.desc()).limit(8).all()
    return render_template(
        "admin/dashboard.html",
        total_users=nu,
        total_farms=nf,
        total_monitoring=nm,
        total_predictions=np,
        total_datasets=nd,
        total_feedback=nfback,
        active_notices=nnotify,
        recent_preds=recent_preds,
        recent_fb=recent_fb,
    )


# ——— Users CRUD ———


@bp.route("/users")
@login_required
def users():
    if not require_admin():
        return redirect(url_for("main.landing"))
    search = (request.args.get("q") or "").strip()
    q = User.query.filter_by(role="user")
    if search:
        q = q.filter(
            (User.full_name.ilike(f"%{search}%"))
            | (User.username.ilike(f"%{search}%"))
            | (User.email.ilike(f"%{search}%"))
        )
    rows = q.order_by(User.id.asc()).limit(200).all()
    return render_template("admin/users.html", users=rows, search=search)


@bp.route("/users/create", methods=["GET", "POST"])
@login_required
def user_create():
    if not require_admin():
        return redirect(url_for("main.landing"))
    if request.method == "POST":
        full_name = (request.form.get("full_name") or "").strip()
        email = (request.form.get("email") or "").strip().lower()
        username = (request.form.get("username") or "").strip()
        phone = (request.form.get("phone") or "").strip()
        address = (request.form.get("address") or "").strip()
        password = request.form.get("password") or ""
        confirm = request.form.get("confirm_password") or ""
        sq = (request.form.get("security_question") or "").strip()
        sa = (request.form.get("security_answer") or "").strip()
        if not all([full_name, email, username, password]):
            flash("Name, email, username, and password are required.", "danger")
            return render_template("admin/user_create.html")
        if User.query.filter_by(username=username).first():
            flash("Username already exists.", "danger")
            return render_template("admin/user_create.html")
        if User.query.filter_by(email=email).first():
            flash("Email already registered.", "danger")
            return render_template("admin/user_create.html")
        if password != confirm:
            flash("Password confirmation mismatch.", "danger")
            return render_template("admin/user_create.html")
        if len(password) < 6:
            flash("Password must be at least 6 characters.", "danger")
            return render_template("admin/user_create.html")
        u = User(
            full_name=full_name,
            email=email,
            username=username,
            phone=phone,
            address=address,
            role="user",
            is_active=request.form.get("is_active") == "1",
        )
        u.set_password(password)
        if sq:
            u.security_question = sq
        if sa:
            u.set_security_answer(sa)
        db.session.add(u)
        db.session.commit()
        flash("User created.", "success")
        return redirect(url_for("admin.users"))
    return render_template("admin/user_create.html")


@bp.route("/users/<int:uid>")
@login_required
def user_detail(uid):
    if not require_admin():
        return redirect(url_for("main.landing"))
    u = User.query.get_or_404(uid)
    if u.role == "admin":
        flash("Use system tools for admin accounts.", "info")
        return redirect(url_for("admin.users"))
    return render_template(
        "admin/user_detail.html",
        user=u,
        farm_count=u.farms.count(),
        monitoring_count=u.monitoring_entries.count(),
        pred_count=u.predictions.count(),
    )


@bp.route("/users/<int:uid>/toggle", methods=["POST"])
@login_required
def user_toggle(uid):
    if not require_admin():
        return redirect(url_for("main.landing"))
    u = User.query.get_or_404(uid)
    if u.role == "admin":
        flash("Cannot deactivate admin.", "warning")
        return redirect(url_for("admin.users"))
    u.is_active = not u.is_active
    db.session.commit()
    flash("User status updated.", "success")
    return redirect(url_for("admin.users"))


@bp.route("/users/<int:uid>/edit", methods=["GET", "POST"])
@login_required
def user_edit(uid):
    if not require_admin():
        return redirect(url_for("main.landing"))
    u = User.query.get_or_404(uid)
    if u.role == "admin":
        flash("Cannot edit admin profile here.", "warning")
        return redirect(url_for("admin.users"))
    if request.method == "POST":
        new_email = (request.form.get("email") or u.email).strip().lower()
        if new_email != u.email and User.query.filter(User.email == new_email, User.id != u.id).first():
            flash("Email already in use.", "danger")
            return render_template("admin/user_edit.html", user=u)
        u.full_name = (request.form.get("full_name") or u.full_name).strip()
        u.email = new_email
        u.phone = (request.form.get("phone") or "").strip()
        u.address = (request.form.get("address") or "").strip()
        u.is_active = request.form.get("is_active") == "1"
        new_pw = request.form.get("new_password")
        if new_pw:
            u.set_password(new_pw)
        sq = (request.form.get("security_question") or "").strip()
        if sq:
            u.security_question = sq
        sa = (request.form.get("security_answer") or "").strip()
        if sa:
            u.set_security_answer(sa)
        db.session.commit()
        flash("User updated.", "success")
        return redirect(url_for("admin.users"))
    return render_template("admin/user_edit.html", user=u)


@bp.route("/users/<int:uid>/delete", methods=["POST"])
@login_required
def user_delete(uid):
    if not require_admin():
        return redirect(url_for("main.landing"))
    u = User.query.get_or_404(uid)
    if u.role == "admin":
        flash("Cannot delete admin.", "danger")
        return redirect(url_for("admin.users"))
    db.session.delete(u)
    db.session.commit()
    flash("User deleted.", "info")
    return redirect(url_for("admin.users"))


# ——— Farms CRUD ———


@bp.route("/farms")
@login_required
def farms():
    if not require_admin():
        return redirect(url_for("main.landing"))
    search = (request.args.get("q") or "").strip()
    q = Farm.query.join(User)
    if search:
        q = q.filter(
            (Farm.farm_name.ilike(f"%{search}%"))
            | (Farm.location_name.ilike(f"%{search}%"))
            | (Farm.main_crop.ilike(f"%{search}%"))
            | (User.username.ilike(f"%{search}%"))
        )
    rows = q.order_by(Farm.id.desc()).limit(200).all()
    return render_template("admin/farms.html", farms=rows, search=search)


@bp.route("/farms/create", methods=["GET", "POST"])
@login_required
def farm_create():
    if not require_admin():
        return redirect(url_for("main.landing"))
    users_list = User.query.filter_by(role="user").order_by(User.username).all()
    if request.method == "POST":
        uid = int(request.form.get("user_id") or 0)
        owner = User.query.filter_by(id=uid, role="user").first()
        if not owner:
            flash("Select a valid user.", "danger")
            return render_template("admin/farm_form.html", farm=None, users_list=users_list)
        farm = Farm(
            user_id=owner.id,
            farm_name=(request.form.get("farm_name") or "").strip() or "Unnamed",
            location_name=(request.form.get("location_name") or "").strip(),
            total_area_ha=_float_or_none(request.form.get("total_area_ha")),
            soil_type=(request.form.get("soil_type") or "").strip(),
            irrigation_type=(request.form.get("irrigation_type") or "").strip(),
            main_crop=(request.form.get("main_crop") or "").strip(),
        )
        db.session.add(farm)
        db.session.commit()
        flash("Farm created.", "success")
        return redirect(url_for("admin.farms"))
    return render_template("admin/farm_form.html", farm=None, users_list=users_list)


@bp.route("/farms/<int:fid>/edit", methods=["GET", "POST"])
@login_required
def farm_edit(fid):
    if not require_admin():
        return redirect(url_for("main.landing"))
    farm = Farm.query.get_or_404(fid)
    users_list = User.query.filter_by(role="user").order_by(User.username).all()
    if request.method == "POST":
        uid = int(request.form.get("user_id") or farm.user_id)
        owner = User.query.filter_by(id=uid, role="user").first()
        if not owner:
            flash("Invalid owner.", "danger")
            return render_template("admin/farm_form.html", farm=farm, users_list=users_list)
        farm.user_id = owner.id
        farm.farm_name = (request.form.get("farm_name") or farm.farm_name).strip()
        farm.location_name = (request.form.get("location_name") or "").strip()
        farm.total_area_ha = _float_or_none(request.form.get("total_area_ha"))
        farm.soil_type = (request.form.get("soil_type") or "").strip()
        farm.irrigation_type = (request.form.get("irrigation_type") or "").strip()
        farm.main_crop = (request.form.get("main_crop") or "").strip()
        db.session.commit()
        flash("Farm updated.", "success")
        return redirect(url_for("admin.farms"))
    return render_template("admin/farm_form.html", farm=farm, users_list=users_list)


@bp.route("/farms/<int:fid>/delete", methods=["POST"])
@login_required
def farm_delete(fid):
    if not require_admin():
        return redirect(url_for("main.landing"))
    f = Farm.query.get_or_404(fid)
    db.session.delete(f)
    db.session.commit()
    flash("Farm deleted.", "info")
    return redirect(url_for("admin.farms"))


def _float_or_none(x):
    try:
        if x is None or str(x).strip() == "":
            return None
        return float(x)
    except (TypeError, ValueError):
        return None


# ——— Datasets ———


@bp.route("/datasets", methods=["GET", "POST"])
@login_required
def datasets():
    if not require_admin():
        return redirect(url_for("main.landing"))
    if request.method == "POST":
        f = request.files.get("file")
        if f and f.filename and allowed_file(f.filename, current_app.config["ALLOWED_CSV_EXT"]):
            fn = secure_filename(f.filename)
            ts = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
            path = os.path.join(current_app.config["DATA_FOLDER"], f"upload_{ts}_{fn}")
            f.save(path)
            df = pd.read_csv(path)
            ds = DatasetFile(
                original_filename=fn,
                stored_path=path,
                records_count=len(df),
                columns_count=len(df.columns),
                is_training_selected=False,
            )
            db.session.add(ds)
            db.session.commit()
            flash("Dataset uploaded.", "success")
        else:
            flash("Invalid CSV file.", "danger")
        return redirect(url_for("admin.datasets"))
    rows = DatasetFile.query.filter_by(is_active=True).order_by(DatasetFile.upload_date.desc()).all()
    archived = DatasetFile.query.filter_by(is_active=False).order_by(DatasetFile.upload_date.desc()).limit(40).all()
    return render_template("admin/datasets.html", datasets=rows, archived=archived)


@bp.route("/datasets/<int:did>")
@login_required
def dataset_detail(did):
    if not require_admin():
        return redirect(url_for("main.landing"))
    d = DatasetFile.query.get_or_404(did)
    preview_rows = None
    columns = []
    err = None
    if os.path.isfile(d.stored_path):
        try:
            df = pd.read_csv(d.stored_path, nrows=12)
            columns = list(df.columns)
            preview_rows = df.fillna("").values.tolist()
        except Exception as e:
            err = str(e)
    return render_template(
        "admin/dataset_detail.html",
        dataset=d,
        columns=columns,
        preview_rows=preview_rows,
        preview_error=err,
    )


@bp.route("/datasets/<int:did>/select", methods=["POST"])
@login_required
def dataset_select(did):
    if not require_admin():
        return redirect(url_for("main.landing"))
    for row in DatasetFile.query.filter_by(is_active=True):
        row.is_training_selected = False
    d = DatasetFile.query.get_or_404(did)
    if not d.is_active:
        flash("Restore dataset before selecting.", "warning")
        return redirect(url_for("admin.datasets"))
    d.is_training_selected = True
    db.session.commit()
    flash("Active training dataset updated.", "success")
    return redirect(url_for("admin.datasets"))


@bp.route("/datasets/<int:did>/delete", methods=["POST"])
@login_required
def dataset_delete(did):
    if not require_admin():
        return redirect(url_for("main.landing"))
    d = DatasetFile.query.get_or_404(did)
    d.is_active = False
    d.is_training_selected = False
    db.session.commit()
    flash("Dataset archived.", "info")
    return redirect(url_for("admin.datasets"))


@bp.route("/datasets/<int:did>/restore", methods=["POST"])
@login_required
def dataset_restore(did):
    if not require_admin():
        return redirect(url_for("main.landing"))
    d = DatasetFile.query.get_or_404(did)
    d.is_active = True
    db.session.commit()
    flash("Dataset restored to list.", "success")
    return redirect(url_for("admin.dataset_detail", did=d.id))


@bp.route("/preprocess", methods=["GET", "POST"])
@login_required
def preprocess():
    if not require_admin():
        return redirect(url_for("main.landing"))
    inspection = None
    cleaned_path = None
    csv_path = get_active_csv_path(DatasetFile, current_app.config)
    if request.method == "POST" and csv_path:
        df = load_csv(csv_path)
        inspection = build_preprocess_inspection(df)
        df = df.dropna(how="all").drop_duplicates()
        out_dir = os.path.join(current_app.config["DATA_FOLDER"], "cleaned")
        cleaned_path = save_cleaned_csv(df, out_dir, f"cleaned_{datetime.utcnow().strftime('%Y%m%d_%H%M%S')}.csv")
        flash(f"Cleaned dataset saved to {cleaned_path}", "success")
    elif request.method == "POST":
        flash("No CSV path.", "danger")
    elif csv_path:
        inspection = build_preprocess_inspection(load_csv(csv_path))
    return render_template("admin/preprocess.html", inspection=inspection, csv_path=csv_path, cleaned_path=cleaned_path)


# ——— Models ———


@bp.route("/models")
@login_required
def models():
    if not require_admin():
        return redirect(url_for("main.landing"))
    rows = TrainedModel.query.order_by(TrainedModel.created_at.desc()).all()
    return render_template("admin/models.html", models=rows)


@bp.route("/models/train", methods=["POST"])
@login_required
def models_train():
    if not require_admin():
        return redirect(url_for("main.landing"))
    algo = request.form.get("algorithm") or "RandomForest"
    csv_path = get_active_csv_path(DatasetFile, current_app.config)
    if not csv_path:
        flash("No dataset.", "danger")
        return redirect(url_for("admin.models"))
    try:
        crop_res = train_crop_classifier(csv_path, current_app.config["MODELS_FOLDER"], algorithm=algo)
        for tm in TrainedModel.query.filter_by(is_default_crop=True):
            tm.is_default_crop = False
        db.session.add(
            TrainedModel(
                name="Crop (admin)",
                algorithm=crop_res["algorithm"],
                model_path=crop_res["path"],
                target_column="label",
                accuracy=crop_res["accuracy"],
                precision_score=crop_res["precision"],
                recall_score=crop_res["recall"],
                f1_score=crop_res["f1"],
                confusion_matrix_json=json.dumps(crop_res["confusion_matrix"]),
                feature_columns_json=json.dumps(crop_res["feature_columns"]),
                label_encoder_json=json.dumps(crop_res.get("label_classes")),
                is_default_crop=True,
            )
        )
        yres = train_yield_regressor(csv_path, current_app.config["MODELS_FOLDER"])
        if yres:
            for tm in TrainedModel.query.filter_by(is_default_yield=True):
                tm.is_default_yield = False
            db.session.add(
                TrainedModel(
                    name="Yield (admin)",
                    algorithm=yres["algorithm"],
                    model_path=yres["path"],
                    target_column="yield_kg_per_ha",
                    accuracy=yres.get("accuracy"),
                    feature_columns_json=json.dumps(yres["feature_columns"]),
                    is_default_yield=True,
                )
            )
        rres = train_risk_classifier(csv_path, current_app.config["MODELS_FOLDER"])
        if rres:
            for tm in TrainedModel.query.filter_by(is_default_risk=True):
                tm.is_default_risk = False
            db.session.add(
                TrainedModel(
                    name="Risk (admin)",
                    algorithm=rres["algorithm"],
                    model_path=rres["path"],
                    target_column="risk_level",
                    accuracy=rres["accuracy"],
                    precision_score=rres["precision"],
                    recall_score=rres["recall"],
                    f1_score=rres["f1"],
                    confusion_matrix_json=json.dumps(rres["confusion_matrix"]),
                    feature_columns_json=json.dumps(rres["feature_columns"]),
                    label_encoder_json=json.dumps(rres.get("label_classes")),
                    is_default_risk=True,
                )
            )
        db.session.commit()
        flash("Training finished.", "success")
    except Exception as e:
        flash(str(e), "danger")
    return redirect(url_for("admin.models"))


@bp.route("/models/<int:mid>/set-default", methods=["POST"])
@login_required
def model_set_default(mid):
    if not require_admin():
        return redirect(url_for("main.landing"))
    kind = (request.form.get("kind") or "").strip()
    m = TrainedModel.query.get_or_404(mid)
    if kind == "crop":
        for tm in TrainedModel.query.all():
            tm.is_default_crop = False
        m.is_default_crop = True
    elif kind == "yield":
        for tm in TrainedModel.query.all():
            tm.is_default_yield = False
        m.is_default_yield = True
    elif kind == "risk":
        for tm in TrainedModel.query.all():
            tm.is_default_risk = False
        m.is_default_risk = True
    else:
        flash("Invalid default type.", "danger")
        return redirect(url_for("admin.models"))
    db.session.commit()
    flash("Default model updated.", "success")
    return redirect(url_for("admin.models"))


@bp.route("/models/<int:mid>/metrics")
@login_required
def model_metrics(mid):
    if not require_admin():
        return redirect(url_for("main.landing"))
    m = TrainedModel.query.get_or_404(mid)
    cm = None
    if m.confusion_matrix_json:
        try:
            cm = json.loads(m.confusion_matrix_json)
        except json.JSONDecodeError:
            cm = None
    return render_template("admin/model_metrics.html", model=m, confusion_matrix=cm)


@bp.route("/models/<int:mid>/delete", methods=["POST"])
@login_required
def model_delete(mid):
    if not require_admin():
        return redirect(url_for("main.landing"))
    m = TrainedModel.query.get_or_404(mid)
    if m.model_path and os.path.isfile(m.model_path):
        try:
            os.remove(m.model_path)
        except OSError:
            pass
    db.session.delete(m)
    db.session.commit()
    flash("Model removed.", "info")
    return redirect(url_for("admin.models"))


# ——— Monitoring (admin) ———


@bp.route("/monitoring")
@login_required
def monitoring_list():
    if not require_admin():
        return redirect(url_for("main.landing"))
    q = CropMonitoringEntry.query.join(User)
    ufilter = (request.args.get("user") or "").strip()
    if ufilter:
        q = q.filter(User.username.ilike(f"%{ufilter}%"))
    crop = (request.args.get("crop") or "").strip()
    if crop:
        q = q.filter(CropMonitoringEntry.crop_name.ilike(f"%{crop}%"))
    rows = q.order_by(CropMonitoringEntry.created_at.desc()).limit(250).all()
    return render_template("admin/monitoring_list.html", rows=rows, ufilter=ufilter, crop=crop)


@bp.route("/monitoring/<int:eid>/edit", methods=["GET", "POST"])
@login_required
def monitoring_edit(eid):
    if not require_admin():
        return redirect(url_for("main.landing"))
    entry = CropMonitoringEntry.query.get_or_404(eid)
    users_list = User.query.filter_by(role="user").order_by(User.username).all()
    farms_all = Farm.query.join(User).order_by(User.username, Farm.farm_name).all()
    if request.method == "POST":
        uid = int(request.form.get("user_id") or entry.user_id)
        if not User.query.filter_by(id=uid, role="user").first():
            flash("Invalid user.", "danger")
            return render_template(
                "admin/monitoring_edit.html",
                entry=entry,
                users_list=users_list,
                farms_all=farms_all,
            )
        entry.user_id = uid
        entry.farm_id = int(request.form.get("farm_id") or 0) or None
        entry.temperature = _float_or_none(request.form.get("temperature"))
        entry.humidity = _float_or_none(request.form.get("humidity"))
        entry.rainfall = _float_or_none(request.form.get("rainfall"))
        entry.soil_moisture = _float_or_none(request.form.get("soil_moisture"))
        entry.soil_ph = _float_or_none(request.form.get("soil_ph"))
        entry.nitrogen = _float_or_none(request.form.get("nitrogen"))
        entry.phosphorus = _float_or_none(request.form.get("phosphorus"))
        entry.potassium = _float_or_none(request.form.get("potassium"))
        entry.crop_season = (request.form.get("crop_season") or "").strip()
        entry.crop_name = (request.form.get("crop_name") or "").strip()
        entry.previous_yield = _float_or_none(request.form.get("previous_yield"))
        entry.is_final = request.form.get("is_final") == "1"
        db.session.commit()
        flash("Monitoring record updated.", "success")
        return redirect(url_for("admin.monitoring_list"))
    return render_template(
        "admin/monitoring_edit.html",
        entry=entry,
        users_list=users_list,
        farms_all=farms_all,
    )


@bp.route("/monitoring/<int:eid>/delete", methods=["POST"])
@login_required
def monitoring_delete(eid):
    if not require_admin():
        return redirect(url_for("main.landing"))
    e = CropMonitoringEntry.query.get_or_404(eid)
    db.session.delete(e)
    db.session.commit()
    flash("Monitoring record deleted.", "info")
    return redirect(url_for("admin.monitoring_list"))


# ——— Soil / Yield / Risk records ———


@bp.route("/records/soil")
@login_required
def soil_records():
    if not require_admin():
        return redirect(url_for("main.landing"))
    rows = SoilHealthRecord.query.join(User).order_by(SoilHealthRecord.created_at.desc()).limit(200).all()
    return render_template("admin/soil_records.html", rows=rows)


@bp.route("/records/soil/<int:sid>/edit", methods=["GET", "POST"])
@login_required
def soil_edit(sid):
    if not require_admin():
        return redirect(url_for("main.landing"))
    rec = SoilHealthRecord.query.get_or_404(sid)
    users_list = User.query.filter_by(role="user").order_by(User.username).all()
    farms_all = Farm.query.join(User).order_by(User.username, Farm.farm_name).all()
    if request.method == "POST":
        rec.user_id = int(request.form.get("user_id") or rec.user_id)
        rec.farm_id = int(request.form.get("farm_id") or 0) or None
        rec.nitrogen = _float_or_none(request.form.get("nitrogen"))
        rec.phosphorus = _float_or_none(request.form.get("phosphorus"))
        rec.potassium = _float_or_none(request.form.get("potassium"))
        rec.soil_ph = _float_or_none(request.form.get("soil_ph"))
        rec.soil_moisture = _float_or_none(request.form.get("soil_moisture"))
        rec.condition_label = (request.form.get("condition_label") or "").strip()
        rec.notes = (request.form.get("notes") or "").strip()[:500]
        db.session.commit()
        flash("Soil record updated.", "success")
        return redirect(url_for("admin.soil_records"))
    return render_template("admin/soil_edit.html", rec=rec, users_list=users_list, farms_all=farms_all)


@bp.route("/records/soil/<int:sid>/delete", methods=["POST"])
@login_required
def soil_delete(sid):
    if not require_admin():
        return redirect(url_for("main.landing"))
    r = SoilHealthRecord.query.get_or_404(sid)
    db.session.delete(r)
    db.session.commit()
    return redirect(url_for("admin.soil_records"))


@bp.route("/records/yield")
@login_required
def yield_records():
    if not require_admin():
        return redirect(url_for("main.landing"))
    rows = YieldEstimateRecord.query.join(User).order_by(YieldEstimateRecord.created_at.desc()).limit(200).all()
    return render_template("admin/yield_records.html", rows=rows)


@bp.route("/records/yield/<int:yid>/edit", methods=["GET", "POST"])
@login_required
def yield_edit(yid):
    if not require_admin():
        return redirect(url_for("main.landing"))
    rec = YieldEstimateRecord.query.get_or_404(yid)
    users_list = User.query.filter_by(role="user").order_by(User.username).all()
    farms_all = Farm.query.join(User).order_by(User.username, Farm.farm_name).all()
    if request.method == "POST":
        rec.user_id = int(request.form.get("user_id") or rec.user_id)
        rec.farm_id = int(request.form.get("farm_id") or 0) or None
        rec.estimated_yield_kg_ha = _float_or_none(request.form.get("estimated_yield_kg_ha"))
        raw = (request.form.get("input_json") or "").strip()
        if raw:
            try:
                json.loads(raw)
                rec.input_json = raw
            except json.JSONDecodeError:
                flash("input_json must be valid JSON.", "danger")
                return render_template("admin/yield_edit.html", rec=rec, users_list=users_list, farms_all=farms_all)
        db.session.commit()
        flash("Yield record updated.", "success")
        return redirect(url_for("admin.yield_records"))
    return render_template("admin/yield_edit.html", rec=rec, users_list=users_list, farms_all=farms_all)


@bp.route("/records/yield/<int:yid>/delete", methods=["POST"])
@login_required
def yield_delete(yid):
    if not require_admin():
        return redirect(url_for("main.landing"))
    r = YieldEstimateRecord.query.get_or_404(yid)
    db.session.delete(r)
    db.session.commit()
    return redirect(url_for("admin.yield_records"))


@bp.route("/records/risk")
@login_required
def risk_records():
    if not require_admin():
        return redirect(url_for("main.landing"))
    rows = DiseaseRiskRecord.query.join(User).order_by(DiseaseRiskRecord.created_at.desc()).limit(200).all()
    return render_template("admin/risk_records.html", rows=rows)


@bp.route("/records/risk/<int:rid>/edit", methods=["GET", "POST"])
@login_required
def risk_edit(rid):
    if not require_admin():
        return redirect(url_for("main.landing"))
    rec = DiseaseRiskRecord.query.get_or_404(rid)
    users_list = User.query.filter_by(role="user").order_by(User.username).all()
    farms_all = Farm.query.join(User).order_by(User.username, Farm.farm_name).all()
    if request.method == "POST":
        rec.user_id = int(request.form.get("user_id") or rec.user_id)
        rec.farm_id = int(request.form.get("farm_id") or 0) or None
        rec.risk_category = (request.form.get("risk_category") or "").strip()
        rec.status_label = (request.form.get("status_label") or "").strip()
        raw = (request.form.get("input_json") or "").strip()
        if raw:
            try:
                json.loads(raw)
                rec.input_json = raw
            except json.JSONDecodeError:
                flash("input_json must be valid JSON.", "danger")
                return render_template("admin/risk_edit.html", rec=rec, users_list=users_list, farms_all=farms_all)
        db.session.commit()
        flash("Risk record updated.", "success")
        return redirect(url_for("admin.risk_records"))
    return render_template("admin/risk_edit.html", rec=rec, users_list=users_list, farms_all=farms_all)


@bp.route("/records/risk/<int:rid>/delete", methods=["POST"])
@login_required
def risk_delete(rid):
    if not require_admin():
        return redirect(url_for("main.landing"))
    r = DiseaseRiskRecord.query.get_or_404(rid)
    db.session.delete(r)
    db.session.commit()
    return redirect(url_for("admin.risk_records"))


# ——— Predictions ———


@bp.route("/predictions")
@login_required
def predictions():
    if not require_admin():
        return redirect(url_for("main.landing"))
    q = PredictionHistory.query.join(User)
    search = (request.args.get("q") or "").strip()
    ptype = (request.args.get("type") or "").strip()
    if search:
        q = q.filter(
            (User.username.ilike(f"%{search}%")) | (PredictionHistory.result_label.ilike(f"%{search}%"))
        )
    if ptype:
        q = q.filter(PredictionHistory.prediction_type == ptype)
    rows = q.order_by(PredictionHistory.created_at.desc()).limit(300).all()
    return render_template("admin/predictions.html", rows=rows, search=search, ptype=ptype)


@bp.route("/predictions/<int:pid>")
@login_required
def prediction_detail(pid):
    if not require_admin():
        return redirect(url_for("main.landing"))
    p = PredictionHistory.query.get_or_404(pid)
    inputs_pretty = None
    input_dict = None
    if p.input_json:
        try:
            parsed = json.loads(p.input_json)
            inputs_pretty = json.dumps(parsed, indent=2)
            input_dict = parsed if isinstance(parsed, dict) else None
        except json.JSONDecodeError:
            inputs_pretty = p.input_json
    return render_template(
        "admin/prediction_detail.html",
        pred=p,
        inputs_pretty=inputs_pretty,
        input_dict=input_dict,
    )


@bp.route("/predictions/<int:pid>/update", methods=["POST"])
@login_required
def prediction_update(pid):
    if not require_admin():
        return redirect(url_for("main.landing"))
    p = PredictionHistory.query.get_or_404(pid)
    p.result_label = (request.form.get("result_label") or "").strip()
    p.result_detail = (request.form.get("result_detail") or "").strip()
    db.session.commit()
    flash("Prediction record updated.", "success")
    return redirect(url_for("admin.prediction_detail", pid=pid))


@bp.route("/predictions/<int:pid>/delete", methods=["POST"])
@login_required
def prediction_delete(pid):
    if not require_admin():
        return redirect(url_for("main.landing"))
    p = PredictionHistory.query.get_or_404(pid)
    db.session.delete(p)
    db.session.commit()
    flash("Prediction removed.", "info")
    return redirect(url_for("admin.predictions"))


# ——— Parameters ———


@bp.route("/parameters", methods=["GET", "POST"])
@login_required
def parameters():
    if not require_admin():
        return redirect(url_for("main.landing"))
    if request.method == "POST":
        key = (request.form.get("parameter_key") or "").strip()
        if key:
            r = ParameterRange.query.filter_by(parameter_key=key).first()
            if not r:
                r = ParameterRange(parameter_key=key)
                db.session.add(r)
            r.min_value = float(request.form.get("min_value") or 0)
            r.max_value = float(request.form.get("max_value") or 0)
            r.label = (request.form.get("label") or key).strip()
            db.session.commit()
            flash("Parameter range saved.", "success")
        return redirect(url_for("admin.parameters"))
    rows = ParameterRange.query.order_by(ParameterRange.parameter_key.asc()).all()
    return render_template("admin/parameters.html", rows=rows)


@bp.route("/parameters/<int:pid>/edit", methods=["GET", "POST"])
@login_required
def parameter_edit(pid):
    if not require_admin():
        return redirect(url_for("main.landing"))
    r = ParameterRange.query.get_or_404(pid)
    if request.method == "POST":
        new_key = (request.form.get("parameter_key") or "").strip()
        if new_key != r.parameter_key and ParameterRange.query.filter_by(parameter_key=new_key).first():
            flash("That key already exists.", "danger")
            return render_template("admin/parameter_edit.html", param=r)
        r.parameter_key = new_key
        r.min_value = float(request.form.get("min_value") or 0)
        r.max_value = float(request.form.get("max_value") or 0)
        r.label = (request.form.get("label") or r.parameter_key).strip()
        db.session.commit()
        flash("Parameter updated.", "success")
        return redirect(url_for("admin.parameters"))
    return render_template("admin/parameter_edit.html", param=r)


@bp.route("/parameters/<int:pid>/delete", methods=["POST"])
@login_required
def parameter_delete(pid):
    if not require_admin():
        return redirect(url_for("main.landing"))
    r = ParameterRange.query.get_or_404(pid)
    db.session.delete(r)
    db.session.commit()
    flash("Parameter rule deleted.", "info")
    return redirect(url_for("admin.parameters"))


# ——— Feedback ———


@bp.route("/feedback")
@login_required
def feedback_list():
    if not require_admin():
        return redirect(url_for("main.landing"))
    status = (request.args.get("status") or "").strip()
    q = Feedback.query.join(User)
    if status in ("pending", "resolved"):
        q = q.filter(Feedback.status == status)
    rows = q.order_by(Feedback.created_at.desc()).all()
    return render_template("admin/feedback.html", items=rows, status=status)


@bp.route("/feedback/<int:fid>/edit", methods=["GET", "POST"])
@login_required
def feedback_edit(fid):
    if not require_admin():
        return redirect(url_for("main.landing"))
    f = Feedback.query.get_or_404(fid)
    if request.method == "POST":
        f.subject = (request.form.get("subject") or "").strip()
        f.message = (request.form.get("message") or "").strip()
        if not f.message:
            flash("Message required.", "danger")
            return render_template("admin/feedback_edit.html", item=f)
        f.status = (request.form.get("status") or "pending").strip()
        f.admin_response = (request.form.get("admin_response") or "").strip()
        db.session.commit()
        flash("Feedback updated.", "success")
        return redirect(url_for("admin.feedback_list"))
    return render_template("admin/feedback_edit.html", item=f)


@bp.route("/feedback/<int:fid>/resolve", methods=["POST"])
@login_required
def feedback_resolve(fid):
    if not require_admin():
        return redirect(url_for("main.landing"))
    f = Feedback.query.get_or_404(fid)
    f.status = "resolved"
    f.admin_response = (request.form.get("response") or "").strip()
    db.session.commit()
    flash("Updated.", "success")
    return redirect(url_for("admin.feedback_list"))


@bp.route("/feedback/<int:fid>/reopen", methods=["POST"])
@login_required
def feedback_reopen(fid):
    if not require_admin():
        return redirect(url_for("main.landing"))
    f = Feedback.query.get_or_404(fid)
    f.status = "pending"
    db.session.commit()
    flash("Marked pending.", "success")
    return redirect(url_for("admin.feedback_list"))


@bp.route("/feedback/<int:fid>/delete", methods=["POST"])
@login_required
def feedback_delete(fid):
    if not require_admin():
        return redirect(url_for("main.landing"))
    f = Feedback.query.get_or_404(fid)
    db.session.delete(f)
    db.session.commit()
    return redirect(url_for("admin.feedback_list"))


# ——— Notifications ———


@bp.route("/notifications", methods=["GET", "POST"])
@login_required
def notifications():
    if not require_admin():
        return redirect(url_for("main.landing"))
    if request.method == "POST":
        n = Notification(
            title=(request.form.get("title") or "Notice").strip(),
            body=(request.form.get("body") or "").strip(),
            is_active=request.form.get("is_active") == "1",
        )
        db.session.add(n)
        db.session.commit()
        flash("Notice posted.", "success")
        return redirect(url_for("admin.notifications"))
    rows = Notification.query.order_by(Notification.created_at.desc()).limit(80).all()
    return render_template("admin/notifications.html", items=rows)


@bp.route("/notifications/<int:nid>/edit", methods=["GET", "POST"])
@login_required
def notification_edit(nid):
    if not require_admin():
        return redirect(url_for("main.landing"))
    n = Notification.query.get_or_404(nid)
    if request.method == "POST":
        n.title = (request.form.get("title") or n.title).strip()
        n.body = (request.form.get("body") or "").strip()
        n.is_active = request.form.get("is_active") == "1"
        db.session.commit()
        flash("Notice updated.", "success")
        return redirect(url_for("admin.notifications"))
    return render_template("admin/notification_edit.html", item=n)


@bp.route("/notifications/<int:nid>/delete", methods=["POST"])
@login_required
def notification_delete(nid):
    if not require_admin():
        return redirect(url_for("main.landing"))
    n = Notification.query.get_or_404(nid)
    db.session.delete(n)
    db.session.commit()
    flash("Notice deleted.", "info")
    return redirect(url_for("admin.notifications"))


@bp.route("/notifications/<int:nid>/toggle", methods=["POST"])
@login_required
def notification_toggle(nid):
    if not require_admin():
        return redirect(url_for("main.landing"))
    n = Notification.query.get_or_404(nid)
    n.is_active = not n.is_active
    db.session.commit()
    flash("Visibility toggled.", "success")
    return redirect(url_for("admin.notifications"))


# ——— Analytics & reports ———


@bp.route("/analytics")
@login_required
def analytics():
    if not require_admin():
        return redirect(url_for("main.landing"))
    preds = PredictionHistory.query.all()
    pred_count = len(preds)
    crops = Counter([p.result_label for p in preds if p.result_label])
    type_counts = Counter([p.prediction_type for p in preds if p.prediction_type])
    users = User.query.filter_by(role="user").count()
    by_month = Counter()
    for p in preds:
        if p.created_at:
            by_month[p.created_at.strftime("%Y-%m")] += 1
    months_sorted = sorted(by_month.keys())[-12:]
    monthly_labels = months_sorted
    monthly_values = [by_month[m] for m in months_sorted]
    top_crop = crops.most_common(15)
    crop_chart_labels = [t[0][:24] + ("…" if len(t[0]) > 24 else "") for t in top_crop]
    crop_chart_values = [t[1] for t in top_crop]
    model_count = TrainedModel.query.count()
    now = datetime.utcnow()
    this_month_key = now.strftime("%Y-%m")
    this_month_preds = by_month.get(this_month_key, 0)
    models = TrainedModel.query.order_by(TrainedModel.created_at.desc()).limit(15).all()
    return render_template(
        "admin/analytics.html",
        this_month_key=this_month_key,
        crop_counts=crops.most_common(15),
        monthly=by_month.most_common(12),
        user_count=users,
        pred_count=pred_count,
        type_counts=type_counts.most_common(),
        monthly_labels=monthly_labels,
        monthly_values=monthly_values,
        crop_chart_labels=crop_chart_labels,
        crop_chart_values=crop_chart_values,
        model_count=model_count,
        this_month_preds=this_month_preds,
        models=models,
    )


@bp.route("/reports")
@login_required
def reports_page():
    if not require_admin():
        return redirect(url_for("main.landing"))
    return render_template(
        "admin/reports.html",
        users=User.query.filter_by(role="user").count(),
        farms=Farm.query.count(),
        preds=PredictionHistory.query.count(),
        datasets=DatasetFile.query.filter_by(is_active=True).count(),
    )


@bp.route("/reports/export")
@login_required
def reports_export():
    if not require_admin():
        return redirect(url_for("main.landing"))
    fmt = (request.args.get("format") or "csv").lower()
    preds = PredictionHistory.query.count()
    users = User.query.filter_by(role="user").count()
    farms = Farm.query.count()
    if fmt == "pdf":
        from types import SimpleNamespace

        dummy = SimpleNamespace(full_name="System", email="admin@local")
        pdf = build_pdf_report(
            dummy,
            None,
            {"users": users, "farms": farms, "predictions": preds},
            "System summary",
            "",
            "sys.pdf",
        )
        return Response(
            pdf,
            mimetype="application/pdf",
            headers={"Content-Disposition": "attachment; filename=admin_report.pdf"},
        )
    rows = [["Metric", "Value"], ["Users", users], ["Farms", farms], ["Predictions", preds]]
    data = build_csv_report(rows[1:], rows[0])
    return Response(data, mimetype="text/csv", headers={"Content-Disposition": "attachment; filename=admin_summary.csv"})


@bp.route("/backup", methods=["GET", "POST"])
@login_required
def backup():
    if not require_admin():
        return redirect(url_for("main.landing"))
    if request.method == "POST":
        action = request.form.get("action")
        if action == "export":
            path = export_backup(current_app.config)
            flash(f"Backup saved: {path}", "success")
        elif action == "sqlite":
            path = copy_sqlite_backup(current_app.config)
            flash(f"DB copy: {path}" if path else "Not SQLite", "info")
        elif action == "restore" and request.files.get("file"):
            f = request.files["file"]
            path = os.path.join(current_app.config["BACKUP_FOLDER"], secure_filename(f.filename))
            f.save(path)
            restore_backup(current_app.config, path)
            flash("Restore attempted (merge users).", "warning")
        return redirect(url_for("admin.backup"))
    return render_template("admin/backup.html")
