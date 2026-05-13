from flask import Blueprint, flash, redirect, render_template, request, url_for
from flask_login import current_user, login_required, login_user, logout_user

from extensions import db
from models import User

bp = Blueprint("auth", __name__, url_prefix="/auth")


@bp.route("/login", methods=["GET", "POST"])
def login():
    if current_user.is_authenticated:
        if current_user.role == "admin":
            return redirect(url_for("admin.dashboard"))
        return redirect(url_for("user.dashboard"))
    if request.method == "POST":
        identifier = (request.form.get("username") or "").strip()
        password = request.form.get("password") or ""
        if not identifier or not password:
            flash("Username/email and password are required.", "danger")
            return render_template("auth/login.html")
        user = User.query.filter(
            (User.username == identifier) | (User.email == identifier)
        ).first()
        if not user or not user.check_password(password):
            flash("Invalid username/email or password.", "danger")
            return render_template("auth/login.html")
        if not user.is_active:
            flash("Your account is deactivated. Contact administrator.", "warning")
            return render_template("auth/login.html")
        login_user(user, remember=True)
        next_url = request.args.get("next")
        if user.role == "admin":
            return redirect(next_url or url_for("admin.dashboard"))
        return redirect(next_url or url_for("user.dashboard"))
    return render_template("auth/login.html")


@bp.route("/signup", methods=["GET", "POST"])
def signup():
    if current_user.is_authenticated:
        return redirect(url_for("user.dashboard"))
    if request.method == "POST":
        full_name = (request.form.get("full_name") or "").strip()
        email = (request.form.get("email") or "").strip().lower()
        phone = (request.form.get("phone") or "").strip()
        username = (request.form.get("username") or "").strip()
        password = request.form.get("password") or ""
        confirm = request.form.get("confirm_password") or ""
        sq = (request.form.get("security_question") or "").strip()
        sa = (request.form.get("security_answer") or "").strip()
        if not all([full_name, email, username, password]):
            flash("Please fill all required fields.", "danger")
            return render_template("auth/signup.html")
        if User.query.filter_by(username=username).first():
            flash("Username already exists.", "danger")
            return render_template("auth/signup.html")
        if User.query.filter_by(email=email).first():
            flash("Email already registered.", "danger")
            return render_template("auth/signup.html")
        if password != confirm:
            flash("Password and confirmation do not match.", "danger")
            return render_template("auth/signup.html")
        if len(password) < 6:
            flash("Password must be at least 6 characters.", "danger")
            return render_template("auth/signup.html")
        u = User(
            full_name=full_name,
            email=email,
            phone=phone,
            username=username,
        )
        u.set_password(password)
        if sq:
            u.security_question = sq
        if sa:
            u.set_security_answer(sa)
        db.session.add(u)
        db.session.commit()
        flash("Account created. You can sign in now.", "success")
        return redirect(url_for("auth.login"))
    return render_template("auth/signup.html")


@bp.route("/logout")
@login_required
def logout():
    logout_user()
    flash("You have been logged out.", "info")
    return redirect(url_for("main.landing"))


@bp.route("/forgot", methods=["GET", "POST"])
def forgot_password():
    if request.method == "POST":
        username = (request.form.get("username") or "").strip()
        answer = (request.form.get("security_answer") or "").strip()
        new_pw = request.form.get("new_password") or ""
        confirm = request.form.get("confirm_password") or ""
        user = User.query.filter_by(username=username).first()
        if not user:
            flash("User not found.", "danger")
            return render_template("auth/forgot_password.html")
        if not user.security_question:
            flash("No security question set. Contact administrator for reset.", "warning")
            return render_template("auth/forgot_password.html")
        if not user.check_security_answer(answer):
            flash("Incorrect security answer.", "danger")
            return render_template("auth/forgot_password.html")
        if new_pw != confirm or len(new_pw) < 6:
            flash("Invalid new password or mismatch.", "danger")
            return render_template("auth/forgot_password.html")
        user.set_password(new_pw)
        db.session.commit()
        flash("Password updated. Please log in.", "success")
        return redirect(url_for("auth.login"))
    return render_template("auth/forgot_password.html")
