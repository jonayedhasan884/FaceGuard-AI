"""Real session-based authentication routes."""

from __future__ import annotations

import re
from app.database.database_service import DuplicateUserError
from functools import wraps

from flask import Blueprint, flash, redirect, render_template, request, session, url_for
from werkzeug.security import check_password_hash, generate_password_hash


auth_blueprint = Blueprint("auth", __name__)

EMAIL_PATTERN = re.compile(r"^[^\s@]+@[^\s@]+\.[^\s@]+$")


def login_required(view):
    @wraps(view)
    def wrapped(*args, **kwargs):
        if session.get("user_id") is None:
            return redirect(url_for("auth.login", next=request.path))
        return view(*args, **kwargs)

    return wrapped


@auth_blueprint.get("/login")
def login():
    if session.get("user_id") is not None:
        return redirect(url_for("pages.dashboard"))
    return render_template("login.html")


@auth_blueprint.post("/login")
def login_post():
    email = request.form.get("email", "").strip().lower()
    password = request.form.get("password", "")
    remember = request.form.get("remember") == "on"

    if not email or not password:
        flash("Email and password are required.", "error")
        return render_template("login.html", email=email), 400

    from flask import current_app
    database = current_app.extensions["database"]
    user = database.get_user_by_email(email)

    if user is None or not check_password_hash(user["password_hash"], password):
        flash("Invalid email or password.", "error")
        return render_template("login.html", email=email), 401

    session.clear()
    session["user_id"] = user["id"]
    session["user_name"] = user["full_name"]
    session["user_email"] = user["email"]
    session.permanent = remember

    next_url = request.args.get("next")
    if next_url and next_url.startswith("/") and not next_url.startswith("//"):
        return redirect(next_url)
    return redirect(url_for("pages.dashboard"))


@auth_blueprint.get("/register")
def register():
    if session.get("user_id") is not None:
        return redirect(url_for("pages.dashboard"))
    return render_template("register.html")


@auth_blueprint.post("/register")
def register_post():
    full_name = request.form.get("full_name", "").strip()
    email = request.form.get("email", "").strip().lower()
    password = request.form.get("password", "")
    confirm_password = request.form.get("confirm_password", "")

    errors = []
    if len(full_name) < 2:
        errors.append("Full name must contain at least 2 characters.")
    if not EMAIL_PATTERN.match(email):
        errors.append("Enter a valid email address.")
    if len(password) < 8:
        errors.append("Password must contain at least 8 characters.")
    if password != confirm_password:
        errors.append("Password confirmation does not match.")

    if errors:
        for error in errors:
            flash(error, "error")
        return render_template(
            "register.html",
            full_name=full_name,
            email=email,
        ), 400

    from flask import current_app
    database = current_app.extensions["database"]

    try:
        database.create_user(full_name, email, generate_password_hash(password))
    except DuplicateUserError:
        flash("An account with this email already exists.", "error")
        return render_template("register.html", full_name=full_name, email=email), 409

    flash("Account created successfully. Sign in to continue.", "success")
    return redirect(url_for("auth.login"))


@auth_blueprint.post("/logout")
def logout():
    session.clear()
    flash("You have been signed out.", "success")
    return redirect(url_for("auth.login"))
