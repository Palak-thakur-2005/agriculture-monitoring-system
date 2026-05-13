import json
import os
from datetime import datetime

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

from charts import (
    chart_crop_prediction_counts,
    chart_monthly_monitoring,
    chart_soil_trends,
    chart_yield_comparison,
)
from extensions import db
from ml_service import (
    get_active_csv_path,
    load_model,
    predict_crop,
    predict_regression,
    soil_condition_rule_based,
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
from utils import allowed_file

bp = Blueprint("user", __name__, url_prefix="/user")


@bp.context_processor
def user_portal_context():
    if not current_user.is_authenticated or getattr(current_user, "role", None) != "user":
        return {}
    ranges = {}
    for r in ParameterRange.query.all():
        ranges[r.parameter_key] = {
            "min": r.min_value,
            "max": r.max_value,
            "label": r.label or r.parameter_key,
        }
    return {"user_param_ranges": ranges}


def require_user():
    if not current_user.is_authenticated or current_user.role != "user":
        flash("Access denied.", "danger")
        return False
    return True


def param_bounds(key, dmin, dmax):
    r = ParameterRange.query.filter_by(parameter_key=key).first()
    if r and r.min_value is not None and r.max_value is not None:
        return float(r.min_value), float(r.max_value)
    return dmin, dmax


def float_or_none(x):
    try:
        if x is None or str(x).strip() == "":
            return None
        return float(x)
    except (TypeError, ValueError):
        return None


def _active_dataset_label():
    csv_path = get_active_csv_path(DatasetFile, current_app.config)
    if not csv_path:
        return None, None
    return csv_path, os.path.basename(csv_path)


def _model_status():
    crop_m = TrainedModel.query.filter_by(is_default_crop=True).order_by(TrainedModel.id.desc()).first()
    yield_m = TrainedModel.query.filter_by(is_default_yield=True).order_by(TrainedModel.id.desc()).first()
    risk_m = TrainedModel.query.filter_by(is_default_risk=True).order_by(TrainedModel.id.desc()).first()

    def ok(m):
        return m and m.model_path and os.path.isfile(m.model_path)

    return {
        "crop": crop_m if ok(crop_m) else None,
        "yield": yield_m if ok(yield_m) else None,
        "risk": risk_m if ok(risk_m) else None,
    }


@bp.route("/dashboard")
@login_required
def dashboard():
    if current_user.role == "admin":
        return redirect(url_for("admin.dashboard"))
    uid = current_user.id
    notices = Notification.query.filter_by(is_active=True).order_by(Notification.created_at.desc()).limit(8).all()
    farm_count = Farm.query.filter_by(user_id=uid).count()
    pred_count = PredictionHistory.query.filter_by(user_id=uid).count()
    monitoring_count = CropMonitoringEntry.query.filter_by(user_id=uid).count()
    soil_count = SoilHealthRecord.query.filter_by(user_id=uid).count()
    yield_count = YieldEstimateRecord.query.filter_by(user_id=uid).count()
    risk_count = DiseaseRiskRecord.query.filter_by(user_id=uid).count()
    feedback_open = Feedback.query.filter_by(user_id=uid).filter(Feedback.status != "resolved").count()
    recent_predictions = (
        PredictionHistory.query.filter_by(user_id=uid).order_by(PredictionHistory.created_at.desc()).limit(6).all()
    )
    recent_monitoring = (
        CropMonitoringEntry.query.filter_by(user_id=uid).order_by(CropMonitoringEntry.created_at.desc()).limit(5).all()
    )
    _, dataset_name = _active_dataset_label()
    models = _model_status()
    return render_template(
        "user/dashboard.html",
        notices=notices,
        farm_count=farm_count,
        pred_count=pred_count,
        monitoring_count=monitoring_count,
        soil_count=soil_count,
        yield_count=yield_count,
        risk_count=risk_count,
        feedback_open=feedback_open,
        recent_predictions=recent_predictions,
        recent_monitoring=recent_monitoring,
        dataset_name=dataset_name,
        models=models,
    )


@bp.route("/profile", methods=["GET", "POST"])
@login_required
def profile():
    if not require_user():
        return redirect(url_for("main.landing"))
    u = User.query.get(current_user.id)
    if request.method == "POST":
        u.full_name = (request.form.get("full_name") or u.full_name).strip()
        u.phone = (request.form.get("phone") or "").strip()
        u.address = (request.form.get("address") or "").strip()
        new_pw = request.form.get("new_password")
        if new_pw:
            if new_pw != (request.form.get("confirm_password") or ""):
                flash("Password confirmation mismatch.", "danger")
                return redirect(url_for("user.profile"))
            if len(new_pw) < 6:
                flash("Password too short.", "danger")
                return redirect(url_for("user.profile"))
            u.set_password(new_pw)
        f = request.files.get("profile_photo")
        if f and f.filename and allowed_file(f.filename, current_app.config["ALLOWED_IMAGE_EXT"]):
            fn = secure_filename(f.filename)
            sub = secure_filename(u.username) + "_" + fn
            path = os.path.join(current_app.config["UPLOAD_FOLDER"], "profiles", sub)
            f.save(path)
            u.profile_photo = "uploads/profiles/" + sub
        db.session.commit()
        flash("Profile updated.", "success")
        return redirect(url_for("user.profile"))
    return render_template("user/profile.html", user=u)


@bp.route("/farms", methods=["GET", "POST"])
@login_required
def farms():
    if not require_user():
        return redirect(url_for("main.landing"))
    if request.method == "POST":
        farm = Farm(
            user_id=current_user.id,
            farm_name=(request.form.get("farm_name") or "").strip() or "Unnamed",
            location_name=(request.form.get("location_name") or "").strip(),
            total_area_ha=float_or_none(request.form.get("total_area_ha")),
            soil_type=(request.form.get("soil_type") or "").strip(),
            irrigation_type=(request.form.get("irrigation_type") or "").strip(),
            main_crop=(request.form.get("main_crop") or "").strip(),
        )
        db.session.add(farm)
        db.session.commit()
        flash("Farm added.", "success")
        return redirect(url_for("user.farms"))
    farm_list = Farm.query.filter_by(user_id=current_user.id).order_by(Farm.created_at.desc()).all()
    return render_template("user/farms.html", farms=farm_list)


@bp.route("/farms/<int:fid>/edit", methods=["GET", "POST"])
@login_required
def farm_edit(fid):
    if not require_user():
        return redirect(url_for("main.landing"))
    farm = Farm.query.filter_by(id=fid, user_id=current_user.id).first_or_404()
    if request.method == "POST":
        farm.farm_name = (request.form.get("farm_name") or farm.farm_name).strip()
        farm.location_name = (request.form.get("location_name") or "").strip()
        farm.total_area_ha = float_or_none(request.form.get("total_area_ha"))
        farm.soil_type = (request.form.get("soil_type") or "").strip()
        farm.irrigation_type = (request.form.get("irrigation_type") or "").strip()
        farm.main_crop = (request.form.get("main_crop") or "").strip()
        db.session.commit()
        flash("Farm updated.", "success")
        return redirect(url_for("user.farms"))
    return render_template("user/farm_edit.html", farm=farm)


@bp.route("/farms/<int:fid>/delete", methods=["POST"])
@login_required
def farm_delete(fid):
    if not require_user():
        return redirect(url_for("main.landing"))
    farm = Farm.query.filter_by(id=fid, user_id=current_user.id).first_or_404()
    db.session.delete(farm)
    db.session.commit()
    flash("Farm removed.", "info")
    return redirect(url_for("user.farms"))


@bp.route("/crop-entry", methods=["GET", "POST"])
@login_required
def crop_entry():
    if not require_user():
        return redirect(url_for("main.landing"))
    farms = Farm.query.filter_by(user_id=current_user.id).all()
    if request.method == "POST":
        tmin, tmax = param_bounds("temperature", -5, 55)
        hmin, hmax = param_bounds("humidity", 0, 100)
        rmin, rmax = param_bounds("rainfall", 0, 600)
        smin, smax = param_bounds("soil_moisture", 0, 100)
        phmin, phmax = param_bounds("soil_ph", 3, 11)
        nmin, nmax = param_bounds("nitrogen", 0, 500)
        pmin, pmax = param_bounds("phosphorus", 0, 200)
        kmin, kmax = param_bounds("potassium", 0, 500)
        def chk(v, lo, hi, name):
            if v is None:
                return f"{name} is required."
            if v < lo or v > hi:
                return f"{name} must be between {lo} and {hi}."
            return None

        temp = float_or_none(request.form.get("temperature"))
        hum = float_or_none(request.form.get("humidity"))
        rain = float_or_none(request.form.get("rainfall"))
        moist = float_or_none(request.form.get("soil_moisture"))
        ph = float_or_none(request.form.get("soil_ph"))
        n = float_or_none(request.form.get("nitrogen"))
        p = float_or_none(request.form.get("phosphorus"))
        k = float_or_none(request.form.get("potassium"))
        for err in (
            chk(temp, tmin, tmax, "Temperature"),
            chk(hum, hmin, hmax, "Humidity"),
            chk(rain, rmin, rmax, "Rainfall"),
            chk(moist, smin, smax, "Soil moisture"),
            chk(ph, phmin, phmax, "Soil pH"),
            chk(n, nmin, nmax, "Nitrogen"),
            chk(p, pmin, pmax, "Phosphorus"),
            chk(k, kmin, kmax, "Potassium"),
        ):
            if err:
                flash(err, "danger")
                return render_template("user/crop_entry.html", farms=farms)

        entry = CropMonitoringEntry(
            user_id=current_user.id,
            farm_id=int(request.form.get("farm_id") or 0) or None,
            temperature=temp,
            humidity=hum,
            rainfall=rain,
            soil_moisture=moist,
            soil_ph=ph,
            nitrogen=n,
            phosphorus=p,
            potassium=k,
            crop_season=(request.form.get("crop_season") or "").strip(),
            crop_name=(request.form.get("crop_name") or "").strip(),
            previous_yield=float_or_none(request.form.get("previous_yield")),
            is_final=request.form.get("is_final") == "1",
        )
        db.session.add(entry)
        db.session.commit()
        flash("Crop monitoring data saved.", "success")
        return redirect(url_for("user.crop_entry"))
    return render_template("user/crop_entry.html", farms=farms)


@bp.route("/datasets")
@login_required
def datasets():
    if not require_user():
        return redirect(url_for("main.landing"))
    rows = DatasetFile.query.filter_by(is_active=True).order_by(DatasetFile.upload_date.desc()).all()
    default_path = os.path.join(current_app.config["DATA_FOLDER"], "crop_recommendation.csv")
    has_default = os.path.isfile(default_path)
    full_csv, csv_basename = _active_dataset_label()
    models = _model_status()
    return render_template(
        "user/datasets.html",
        datasets=rows,
        has_default=has_default,
        active_csv_path=full_csv,
        active_csv_name=csv_basename,
        models=models,
    )


@bp.route("/ml/train", methods=["POST"])
@login_required
def ml_train():
    if not require_user():
        return redirect(url_for("main.landing"))
    csv_path = get_active_csv_path(DatasetFile, current_app.config)
    if not csv_path:
        flash("No dataset available. Ask admin to upload CSV or add default file in /data.", "danger")
        return redirect(url_for("user.datasets"))
    try:
        crop_res = train_crop_classifier(csv_path, current_app.config["MODELS_FOLDER"])
        TrainedModel.query.filter_by(is_default_crop=True).update({"is_default_crop": False})
        tm = TrainedModel(
            name="Crop recommendation",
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
        db.session.add(tm)

        yres = train_yield_regressor(csv_path, current_app.config["MODELS_FOLDER"])
        if yres:
            TrainedModel.query.filter_by(is_default_yield=True).update({"is_default_yield": False})
            ym = TrainedModel(
                name="Yield estimation",
                algorithm=yres["algorithm"],
                model_path=yres["path"],
                target_column="yield_kg_per_ha",
                accuracy=yres.get("accuracy"),
                feature_columns_json=json.dumps(yres["feature_columns"]),
                is_default_yield=True,
            )
            db.session.add(ym)

        rres = train_risk_classifier(csv_path, current_app.config["MODELS_FOLDER"])
        if rres:
            TrainedModel.query.filter_by(is_default_risk=True).update({"is_default_risk": False})
            rm = TrainedModel(
                name="Disease / risk",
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
            db.session.add(rm)
        db.session.commit()
        flash("Training completed. Models saved locally.", "success")
    except Exception as e:
        flash(f"Training error: {e}", "danger")
    return redirect(url_for("user.datasets"))


@bp.route("/predict/crop", methods=["GET", "POST"])
@login_required
def predict_crop_view():
    if not require_user():
        return redirect(url_for("main.landing"))
    farms = Farm.query.filter_by(user_id=current_user.id).all()
    model_row = TrainedModel.query.filter_by(is_default_crop=True).order_by(TrainedModel.id.desc()).first()
    result = None
    if request.method == "POST" and model_row and os.path.isfile(model_row.model_path):
        payload = load_model(model_row.model_path)
        feat = {
            "N": float_or_none(request.form.get("N")),
            "P": float_or_none(request.form.get("P")),
            "K": float_or_none(request.form.get("K")),
            "temperature": float_or_none(request.form.get("temperature")),
            "humidity": float_or_none(request.form.get("humidity")),
            "rainfall": float_or_none(request.form.get("rainfall")),
            "ph": float_or_none(request.form.get("ph")),
        }
        cols = payload.get("feature_columns") or []
        vec = {}
        for c in cols:
            if c in feat and feat[c] is not None:
                vec[c] = feat[c]
            else:
                vec[c] = 0
        try:
            result = predict_crop(payload, vec)
            fid = int(request.form.get("farm_id") or 0) or None
            ph = PredictionHistory(
                user_id=current_user.id,
                farm_id=fid,
                prediction_type="crop",
                input_json=json.dumps(vec),
                result_label=result,
                result_detail="Recommended crop",
            )
            db.session.add(ph)
            db.session.commit()
            flash("Prediction saved to history.", "success")
        except Exception as e:
            flash(f"Prediction error: {e}", "danger")
    elif request.method == "POST":
        flash("Train a crop model first (Datasets page).", "warning")
    return render_template("user/predict_crop.html", farms=farms, model=model_row, result=result)


@bp.route("/soil-monitor", methods=["GET", "POST"])
@login_required
def soil_monitor():
    if not require_user():
        return redirect(url_for("main.landing"))
    farms = Farm.query.filter_by(user_id=current_user.id).all()
    result = None
    if request.method == "POST":
        n = float_or_none(request.form.get("nitrogen"))
        p = float_or_none(request.form.get("phosphorus"))
        k = float_or_none(request.form.get("potassium"))
        ph = float_or_none(request.form.get("soil_ph"))
        moist = float_or_none(request.form.get("soil_moisture"))
        if None in (n, p, k, ph, moist):
            flash("All soil fields are required.", "danger")
        else:
            result = soil_condition_rule_based(n, p, k, ph, moist)
            rec = SoilHealthRecord(
                user_id=current_user.id,
                farm_id=int(request.form.get("farm_id") or 0) or None,
                nitrogen=n,
                phosphorus=p,
                potassium=k,
                soil_ph=ph,
                soil_moisture=moist,
                condition_label=result,
            )
            db.session.add(rec)
            phist = PredictionHistory(
                user_id=current_user.id,
                farm_id=rec.farm_id,
                prediction_type="soil",
                input_json=json.dumps({"N": n, "P": p, "K": k, "ph": ph, "moisture": moist}),
                result_label=result,
                result_detail="Rule-based soil condition",
            )
            db.session.add(phist)
            db.session.commit()
            flash("Soil assessment saved.", "success")
    return render_template("user/soil_monitor.html", farms=farms, result=result)


@bp.route("/yield-estimate", methods=["GET", "POST"])
@login_required
def yield_estimate():
    if not require_user():
        return redirect(url_for("main.landing"))
    farms = Farm.query.filter_by(user_id=current_user.id).all()
    model_row = TrainedModel.query.filter_by(is_default_yield=True).order_by(TrainedModel.id.desc()).first()
    est = None
    if request.method == "POST" and model_row and os.path.isfile(model_row.model_path):
        payload = load_model(model_row.model_path)
        if payload.get("type") != "regression":
            flash("Yield model not available. Retrain with dataset containing yield_kg_per_ha.", "warning")
        else:
            enc_meta = payload.get("encoders_meta") or {}
            vec = {}
            for c in payload.get("feature_columns") or []:
                if c == "yield_kg_per_ha":
                    continue
                v = request.form.get(c)
                if c in enc_meta:
                    vec[c] = str(v).strip() if v is not None and str(v).strip() != "" else (enc_meta[c][0] if enc_meta[c] else "")
                else:
                    vec[c] = float_or_none(v) if v is not None and str(v).strip() != "" else 0
            try:
                est = predict_regression(payload, vec)
                fid = int(request.form.get("farm_id") or 0) or None
                yr = YieldEstimateRecord(
                    user_id=current_user.id,
                    farm_id=fid,
                    input_json=json.dumps(vec),
                    estimated_yield_kg_ha=est,
                )
                db.session.add(yr)
                db.session.add(
                    PredictionHistory(
                        user_id=current_user.id,
                        farm_id=fid,
                        prediction_type="yield",
                        input_json=json.dumps(vec),
                        result_label=f"{est:.1f} kg/ha",
                        result_detail="Yield regression",
                    )
                )
                db.session.commit()
                flash("Yield estimate saved.", "success")
            except Exception as e:
                flash(f"Error: {e}", "danger")
    elif request.method == "POST":
        flash("Train yield model first.", "warning")
    feature_cols = []
    if model_row and model_row.feature_columns_json:
        feature_cols = [c for c in json.loads(model_row.feature_columns_json) if c != "yield_kg_per_ha"]
    return render_template(
        "user/yield_estimate.html",
        farms=farms,
        model=model_row,
        estimate=est,
        feature_cols=feature_cols,
    )


@bp.route("/risk-check", methods=["GET", "POST"])
@login_required
def risk_check():
    if not require_user():
        return redirect(url_for("main.landing"))
    farms = Farm.query.filter_by(user_id=current_user.id).all()
    model_row = TrainedModel.query.filter_by(is_default_risk=True).order_by(TrainedModel.id.desc()).first()
    result = None
    if request.method == "POST" and model_row and os.path.isfile(model_row.model_path):
        payload = load_model(model_row.model_path)
        enc_meta = payload.get("encoders_meta") or {}
        vec = {}
        for c in payload.get("feature_columns") or []:
            v = request.form.get(c)
            if c in enc_meta:
                vec[c] = str(v).strip() if v is not None and str(v).strip() != "" else (enc_meta[c][0] if enc_meta[c] else "")
            else:
                vec[c] = float_or_none(v) if v is not None and str(v).strip() != "" else 0
        try:
            result = predict_crop(payload, vec)
            fid = int(request.form.get("farm_id") or 0) or None
            dr = DiseaseRiskRecord(
                user_id=current_user.id,
                farm_id=fid,
                input_json=json.dumps(vec),
                risk_category=result,
                status_label=f"Risk level: {result}",
            )
            db.session.add(dr)
            db.session.add(
                PredictionHistory(
                    user_id=current_user.id,
                    farm_id=fid,
                    prediction_type="risk",
                    input_json=json.dumps(vec),
                    result_label=result,
                    result_detail="Risk classification",
                )
            )
            db.session.commit()
            flash("Risk check saved.", "success")
        except Exception as e:
            flash(f"Error: {e}", "danger")
    elif request.method == "POST":
        flash("Train risk model first.", "warning")
    feature_cols = []
    if model_row and model_row.feature_columns_json:
        feature_cols = [c for c in json.loads(model_row.feature_columns_json) if c != "risk_level"]
    return render_template(
        "user/risk_check.html",
        farms=farms,
        model=model_row,
        result=result,
        feature_cols=feature_cols,
    )


@bp.route("/monitoring")
@login_required
def monitoring_list():
    if not require_user():
        return redirect(url_for("main.landing"))
    q = CropMonitoringEntry.query.filter_by(user_id=current_user.id)
    date_from = request.args.get("date_from")
    date_to = request.args.get("date_to")
    crop = request.args.get("crop")
    farm_name = request.args.get("farm")
    if date_from:
        q = q.filter(CropMonitoringEntry.created_at >= datetime.fromisoformat(date_from))
    if date_to:
        q = q.filter(CropMonitoringEntry.created_at <= datetime.fromisoformat(date_to + "T23:59:59"))
    if crop:
        q = q.filter(CropMonitoringEntry.crop_name.ilike(f"%{crop}%"))
    if farm_name:
        q = q.join(Farm, CropMonitoringEntry.farm_id == Farm.id).filter(
            Farm.farm_name.ilike(f"%{farm_name}%")
        )
    rows = q.order_by(CropMonitoringEntry.created_at.desc()).limit(200).all()
    return render_template("user/monitoring_list.html", rows=rows)


@bp.route("/monitoring/<int:eid>/delete", methods=["POST"])
@login_required
def monitoring_delete(eid):
    if not require_user():
        return redirect(url_for("main.landing"))
    e = CropMonitoringEntry.query.filter_by(id=eid, user_id=current_user.id).first_or_404()
    db.session.delete(e)
    db.session.commit()
    flash("Record deleted.", "info")
    return redirect(url_for("user.monitoring_list"))


@bp.route("/history")
@login_required
def prediction_history():
    if not require_user():
        return redirect(url_for("main.landing"))
    q = PredictionHistory.query.filter_by(user_id=current_user.id)
    ptype = request.args.get("type")
    farm = request.args.get("farm")
    sort = request.args.get("sort", "desc")
    if ptype:
        q = q.filter(PredictionHistory.prediction_type == ptype)
    if farm:
        q = q.join(Farm, PredictionHistory.farm_id == Farm.id).filter(Farm.farm_name.ilike(f"%{farm}%"))
    if sort == "asc":
        q = q.order_by(PredictionHistory.created_at.asc())
    else:
        q = q.order_by(PredictionHistory.created_at.desc())
    rows = q.limit(300).all()
    return render_template("user/history.html", rows=rows)


@bp.route("/reports/charts")
@login_required
def reports_charts():
    if not require_user():
        return redirect(url_for("main.landing"))
    preds = PredictionHistory.query.filter_by(user_id=current_user.id).all()
    mon = CropMonitoringEntry.query.filter_by(user_id=current_user.id).all()
    soil = SoilHealthRecord.query.filter_by(user_id=current_user.id).all()
    yields = YieldEstimateRecord.query.filter_by(user_id=current_user.id).all()
    img1 = chart_crop_prediction_counts(preds)
    img2 = chart_monthly_monitoring(mon)
    img3 = chart_soil_trends(soil, "soil_ph")
    img4 = chart_yield_comparison(yields)
    return render_template(
        "user/charts.html",
        img1=img1,
        img2=img2,
        img3=img3,
        img4=img4,
    )


@bp.route("/reports/download")
@login_required
def reports_download():
    if not require_user():
        return redirect(url_for("main.landing"))
    fmt = (request.args.get("format") or "csv").lower()
    preds = PredictionHistory.query.filter_by(user_id=current_user.id).order_by(PredictionHistory.created_at.desc()).all()
    u = User.query.get(current_user.id)
    if fmt == "pdf" and preds:
        last = preds[0]
        inputs = json.loads(last.input_json) if last.input_json else {}
        farm = Farm.query.get(last.farm_id) if last.farm_id else None
        pdf = build_pdf_report(
            u,
            farm,
            inputs,
            last.result_label,
            last.created_at.strftime("%Y-%m-%d %H:%M") if last.created_at else "",
            "report.pdf",
        )
        return Response(
            pdf,
            mimetype="application/pdf",
            headers={"Content-Disposition": "attachment; filename=agri_report.pdf"},
        )
    headers = ["Date", "Type", "Result", "Farm"]
    rows = []
    for p in preds:
        fn = p.farm.farm_name if p.farm_id and p.farm else ""
        rows.append(
            [
                p.created_at.strftime("%Y-%m-%d %H:%M") if p.created_at else "",
                p.prediction_type,
                p.result_label or "",
                fn,
            ]
        )
    data = build_csv_report(rows, headers)
    return Response(
        data,
        mimetype="text/csv",
        headers={"Content-Disposition": "attachment; filename=predictions.csv"},
    )


@bp.route("/feedback", methods=["GET", "POST"])
@login_required
def feedback():
    if not require_user():
        return redirect(url_for("main.landing"))
    if request.method == "POST":
        fb = Feedback(
            user_id=current_user.id,
            subject=(request.form.get("subject") or "").strip(),
            message=(request.form.get("message") or "").strip(),
        )
        if not fb.message:
            flash("Message required.", "danger")
        else:
            db.session.add(fb)
            db.session.commit()
            flash("Feedback submitted.", "success")
            return redirect(url_for("user.feedback"))
    items = Feedback.query.filter_by(user_id=current_user.id).order_by(Feedback.created_at.desc()).all()
    return render_template("user/feedback.html", items=items)
