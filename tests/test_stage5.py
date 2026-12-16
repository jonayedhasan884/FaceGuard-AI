from flask import render_template

from app import create_app


PAGES = (
    ("dashboard.html", {"active_page": "dashboard"}),
    ("analysis.html", {"active_page": "analysis"}),
    ("history.html", {"active_page": "history", "predictions": []}),
    ("about.html", {"active_page": "about"}),
)


def test_stage5_templates_render():
    app = create_app()

    with app.test_request_context("/"):
        for template_name, context in PAGES:
            html = render_template(template_name, **context)
            assert "FaceGuard AI" in html


def test_dashboard_has_exactly_four_metric_cards():
    app = create_app()

    with app.test_request_context("/dashboard"):
        html = render_template("dashboard.html", active_page="dashboard")

    assert html.count('class="metric-card') == 4
    assert "Total Analyses" in html
    assert "Live Detected" in html
    assert "Spoof Detected" in html
    assert "System Activity" in html


def test_stage5_assets_are_served():
    app = create_app()
    client = app.test_client()

    assert client.get("/static/css/theme.css").status_code == 200
    assert client.get("/static/css/style.css").status_code == 200
    assert client.get("/static/js/main.js").status_code == 200
