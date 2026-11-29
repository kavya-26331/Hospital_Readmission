# MediPredict — Hospital Readmission Management Prototype

MediPredict wraps the existing saved LightGBM pipeline and Streamlit interface in a persistent hospital-operations workflow. It includes patient registration, admissions and risk assessment, high-risk alerts, clinician review notes, follow-up scheduling, discharge checklists, ward capacity tracking, analytics, a FastAPI API, and WebSocket alert events.

> **Clinical safety:** This is a prototype, not a medical device or a validated clinical decision system. The model's reported validation is weak (ROC-AUC approximately 0.55 and precision approximately 17% at the notebook's reported operating point). Predictions must not be used as diagnoses, sole triage criteria, or autonomous care orders. Require local validation, privacy/security review, governance approval, and clinician oversight before operational use.

## Run locally

Python 3.10+ is recommended. From the project root, install the packages in `requirements.txt`, then start each process in a separate terminal:

1. API: `uvicorn backend.main:app --reload`
2. UI: `streamlit run app.py`

Open the Streamlit URL printed by the second command. The API's interactive documentation is available at `/docs` on the API host.

The API loads `models/lightgbm_model.pkl` and `models/feature_names.json` at startup. Keep these files compatible with the scikit-learn/LightGBM versions used to serialize the pipeline. The operational high-risk cutoff defaults to `0.40` (40%) and can be overridden with `MEDIPREDICT_RISK_THRESHOLD`; it is applied consistently by predictions, admission alerts, and model metadata. Changing the cutoff changes classification and alert volume, not the model's predicted probabilities, and should be validated and approved by the clinical governance team before use.

## Persistence and database

The default database is PostgreSQL at `localhost:5432`, database `Hospital_data`, using the `postgres` role. The API loads credentials from a project-root `.env` file (`DB_HOST`, `DB_PORT`, `DB_NAME`, `DB_USER`, and `DB_PASSWORD`); alternatively, set `PGPASSWORD` and the `PG*` settings in the environment. The database must already exist and the role must have permission to create tables; the application creates its tables at startup. Alternatively, set `DATABASE_URL` to a complete SQLAlchemy connection URL. The psycopg v3 driver is used. Keep database credentials out of source control and use a managed secret store for deployed environments. To use SQLite instead, set `DATABASE_URL` to `sqlite:///data/medipredict.db`.

The database stores patient references (not patient names), optional age/gender, admission model inputs and estimates, alerts/review notes, follow-ups, discharge tasks, and ward capacities. This prototype does not implement authentication, authorization, audit-grade event retention, encryption/key management, backups, or a production PHI security program; do not enter real patient information until those controls are designed and approved.

## API capabilities

- `GET /health`, `GET /schema`, `GET /model-info`, `POST /predict`
- `GET/POST /patients`
- `GET/POST /admissions`, `POST /admissions/{id}/discharge`
- `GET /alerts`, `PATCH /alerts/{id}`; alert review can optionally create a linked, scheduled follow-up in the same database transaction
- `GET/POST /follow-ups`, `PATCH /follow-ups/{id}`
- `GET/POST /discharge-tasks`, `PATCH /discharge-tasks/{id}`
- `GET/POST /wards`, `GET /analytics`
- `WS /ws/alerts` pushes new high-risk alert and alert-review update events

The Streamlit dashboard refreshes its lists every 15 seconds. WebSocket subscribers can connect to `/ws/alerts`; the current broadcaster is in-process, so run a single API worker for this prototype. A multi-worker/production deployment needs a shared broker such as Redis plus authentication, authorization, TLS, rate limits, and durable audit logging.

## Hospital integration boundary

MediPredict runs immediately with its own database and hospital-facing API. It is **not connected to a live EHR/HIS**. An authorized integration requires the hospital's credentials and approved scopes, endpoint and network configuration, patient/admission identifiers, data mapping, and an agreed HL7/FHIR profile and workflow. No live hospital connection is implied or configured here.

## Current model input caveat

The assessment form is generated from the saved model's feature schema. For engineered features (for example visit groups or interaction terms), enter values using the same definitions used during training; the application does not currently reconstruct every engineered field from raw EHR data. Keep the saved training pipeline and schema as the source of truth.
