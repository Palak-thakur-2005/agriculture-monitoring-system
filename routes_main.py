from flask import Blueprint, render_template

from models import Notification

bp = Blueprint("main", __name__)


@bp.route("/")
def landing():
    notices = Notification.query.filter_by(is_active=True).order_by(Notification.created_at.desc()).limit(5).all()
    return render_template("landing.html", notices=notices)


@bp.route("/about")
def about():
    return render_template("about.html")
