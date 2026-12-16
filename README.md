# FaceGuard AI

FaceGuard AI — Intelligent Face Anti-Spoofing System is a Flask and PyTorch application for academic face presentation attack detection (PAD) demonstrations. It is designed to classify detected faces as Live or Spoof using a trained EfficientNet-B0 checkpoint.

> This project is a research demonstration. Predictions are not proof of identity and must not be used as a sole security or access-control mechanism.

## Technology Stack

- Python 3.11
- Flask
- PyTorch and torchvision
- timm
- OpenCV
- Pillow
- NumPy
- SQLite
- HTML5, CSS3, Bootstrap 5, JavaScript and Chart.js

## Project Layout

- `app.py`: Flask application entry point
- `config.py`: Environment and project path configuration
- `app/routes/`: Flask route modules
- `app/services/`: Model, face detection and supporting services
- `app/templates/`: HTML templates
- `app/static/`: CSS and JavaScript assets
- `app/database/`: Database implementation and data storage
- `models/`: Trained model checkpoints
- `tests/`: Automated tests

## Installation

Use Python 3.11 for development and deployment.

```bash
cd /path/to/FaceGuard-AI
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Place the existing trained checkpoint at:

```text
models/best_efficientnet_b0.pth
```

The application should not be started until the checkpoint-loading stage is implemented. At this Stage 2 stage, the basic health endpoint can be run.

## Configuration

For development, Flask defaults to the repository's development-only secret key. Set a strong secret in the environment for every deployment outside local development:

```bash
export SECRET_KEY="replace-with-a-random-production-secret"
export FLASK_DEBUG=0
```

Generate a production key, for example:

```bash
python -c "import secrets; print(secrets.token_hex(32))"
```

## Running the Application

```bash
python app.py
```

Open `http://127.0.0.1:5000/api/health`. The health endpoint currently returns:

```json
{"service":"FaceGuard AI","status":"ok"}
```

## Production Deployment

Use Python 3.11 and the provided `wsgi.py` entry point. Set these environment variables on the production service:

- `SECRET_KEY`: a strong random secret
- `DATABASE_URL`: a PostgreSQL connection URL
- `FLASK_ENV=production`
- `PORT`: supplied automatically by Render

Render start command:

```bash
gunicorn --bind 0.0.0.0:$PORT --workers 1 --threads 1 --timeout 120 wsgi:app
```

The production configuration requires PostgreSQL and does not silently fall back to SQLite. Render-style `postgres://` URLs are normalized to `postgresql://` automatically.

## SQLite to PostgreSQL Migration

Before migration, provision an empty PostgreSQL database and set `DATABASE_URL`. The migration helper preserves password hashes and prediction ownership, but requires an explicit confirmation:

```bash
DATABASE_URL="postgresql://..." python scripts/migrate_sqlite_to_postgres.py --confirm-empty-target
```

The helper refuses to migrate if the PostgreSQL `users` or `predictions` tables already contain records. The existing `app/database/faceguard.db` file is never deleted or overwritten.

## Current Stage

Stage 9B provides production configuration, Gunicorn/WSGI support and PostgreSQL selection. The local SQLite database remains the development fallback.

## Testing

After test files are added in later stages:

```bash
pytest
```

## Planned Limitations

- A real trained checkpoint is required for prediction.
- The application has not yet implemented face detection or inference.
- Accuracy must be measured independently on relevant live and spoof datasets.
- Webcam and privacy behavior must comply with applicable institutional and user-consent policies.
