"""Server-rendered application page routes."""

from __future__ import annotations

from flask import Blueprint, current_app, render_template, session

from app.routes.auth_routes import login_required


page_blueprint = Blueprint("pages", __name__)


@page_blueprint.get("/")
@login_required
def root():
    from flask import redirect, url_for
    return redirect(url_for("pages.dashboard"))


@page_blueprint.get("/dashboard")
@login_required
def dashboard():
    database = current_app.extensions["database"]
    history = database.list_predictions(
        page=1,
        per_page=100,
        user_id=int(session["user_id"]),
    )
    items = history["items"]

    live_detected = sum(1 for item in items if item["predicted_class"] == 1)
    spoof_detected = sum(1 for item in items if item["predicted_class"] == 0)

    model_ready = current_app.extensions.get("pad_model") is not None
    detector_ready = current_app.extensions.get("face_detector") is not None

    return render_template(
        "dashboard.html",
        active_page="dashboard",
        total_analyses=history["total"] if history["total"] else None,
        live_detected=live_detected if history["total"] else None,
        spoof_detected=spoof_detected if history["total"] else None,
        system_activity="Operational" if model_ready and detector_ready else "Degraded",
        recent_predictions=items[:5],
    )


@page_blueprint.get("/analysis")
@login_required
def analysis():
    return render_template("analysis.html", active_page="analysis")


@page_blueprint.get("/history")
@login_required
def history_page():
    database = current_app.extensions["database"]
    history = database.list_predictions(
        page=1,
        per_page=100,
        user_id=int(session["user_id"]),
    )
    return render_template(
        "history.html",
        active_page="history",
        predictions=history["items"],
    )


@page_blueprint.get("/about")
@login_required
def about():
    return render_template("about.html", active_page="about")
