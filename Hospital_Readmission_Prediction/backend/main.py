"""MediPredict FastAPI backend."""

import json
import os
from datetime import datetime, time, timedelta, timezone
from pathlib import Path
from typing import Optional

import joblib
import numpy as np
import pandas as pd

from fastapi import (
    Depends,
    FastAPI,
    HTTPException,
    WebSocket,
    WebSocketDisconnect,
)
from pydantic import BaseModel, Field
from sqlalchemy import func, select
from sqlalchemy.orm import Session, joinedload

from backend.database import (
    Admission,
    Alert,
    DischargeTask,
    FollowUp,
    Patient,
    SessionLocal,
    Ward,
    get_db,
    utc_now,
)


# ============================================================
# 1. PATH CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = Path(
    os.getenv(
        "MEDIPREDICT_MODEL_PATH",
        str(BASE_DIR / "models" / "lightgbm_model.pkl"),
    )
).expanduser().resolve()

FEATURES_PATH = Path(
    os.getenv(
        "MEDIPREDICT_FEATURES_PATH",
        str(BASE_DIR / "models" / "feature_names.json"),
    )
).expanduser().resolve()

THRESHOLD_PATH = Path(
    os.getenv(
        "MEDIPREDICT_THRESHOLD_PATH",
        str(BASE_DIR / "models" / "threshold.pkl"),
    )
).expanduser().resolve()

THRESHOLD = float(
    os.getenv("MEDIPREDICT_RISK_THRESHOLD", "0.50")
)


# ============================================================
# 2. FASTAPI APPLICATION
# ============================================================

app = FastAPI(
    title="MediPredict API",
    description="Hospital readmission risk and care workflow API",
    version="1.0.0",
)


# ============================================================
# 3. MODEL VARIABLES
# ============================================================

model = None
model_loaded = False
model_error = None

feature_names = []
feature_metadata = []


EXPECTED_FEATURES = [
    "age",
    "gender",
    "insurance_type",
    "diagnosis_code",
    "diagnosis_name",
    "ward",
    "physician_id",
    "length_of_stay",
    "discharge_disposition",
    "severity_score",
    "total_charges",
    "visit_number",
    "frequent_visitor",
    "visit_group",
    "age_group",
    "severity_los_interaction",
    "charges_per_day",
    "admission_month",
    "admission_dayofweek",
]


CATEGORICAL_FEATURES = {
    "gender",
    "insurance_type",
    "diagnosis_code",
    "diagnosis_name",
    "ward",
    "physician_id",
    "discharge_disposition",
    "visit_group",
    "age_group",
}


# ============================================================
# 4. LOAD LIGHTGBM MODEL
# ============================================================

def load_model():

    global model
    global model_loaded
    global model_error
    global feature_names
    global feature_metadata
    global THRESHOLD

    model = None
    model_loaded = False
    model_error = None
    feature_names = []
    feature_metadata = []

    try:

        if not MODEL_PATH.is_file():
            raise FileNotFoundError(
                f"Model file not found: {MODEL_PATH}"
            )

        if not FEATURES_PATH.is_file():
            raise FileNotFoundError(
                f"Feature file not found: {FEATURES_PATH}"
            )

        model = joblib.load(MODEL_PATH)

        with open(
            FEATURES_PATH,
            "r",
            encoding="utf-8",
        ) as file:

            saved_features = json.load(file)

        if isinstance(saved_features, list):

            feature_names = saved_features

        elif isinstance(saved_features, dict):

            feature_names = saved_features.get(
                "features", []
            )

            feature_metadata = saved_features.get(
                "metadata", []
            )

        else:

            raise ValueError(
                "feature_names.json must contain a list "
                "or an object containing a features list."
            )

        if not feature_names:

            feature_names = list(
                getattr(model, "feature_name_", [])
                or getattr(model, "feature_names_in_", [])
            )

        if feature_names != EXPECTED_FEATURES:

            raise ValueError(
                "Model feature names or order do not match "
                "the expected 19 features.\n"
                f"Loaded features: {feature_names}"
            )

        if THRESHOLD_PATH.is_file():

            saved_threshold = joblib.load(
                THRESHOLD_PATH
            )

            if isinstance(saved_threshold, dict):

                saved_threshold = saved_threshold.get(
                    "threshold", THRESHOLD
                )

            THRESHOLD = float(saved_threshold)

        if not 0 <= THRESHOLD <= 1:

            raise ValueError(
                "Threshold must be between 0 and 1."
            )

        if not feature_metadata:

            feature_metadata = []

            for name in feature_names:

                feature_metadata.append({
                    "name": name,
                    "type": (
                        "categorical"
                        if name in CATEGORICAL_FEATURES
                        else "numeric"
                    ),
                    "options": [],
                })

        model_loaded = True
        model_error = None

        print("\n" + "=" * 55)
        print("LIGHTGBM MODEL LOADED SUCCESSFULLY")
        print("=" * 55)
        print("Model:", MODEL_PATH)
        print("Threshold:", THRESHOLD)
        print("Features:", len(feature_names))
        print("=" * 55 + "\n")

    except Exception as exc:

        model = None
        model_loaded = False
        model_error = str(exc)

        print("MODEL LOADING ERROR:", model_error)


load_model()


# ============================================================
# 5. PYDANTIC MODELS
# ============================================================

class PatientCreate(BaseModel):

    patient_ref: str = Field(
        min_length=1,
        max_length=100,
    )

    age: Optional[int] = Field(
        default=None,
        ge=0,
        le=125,
    )

    gender: Optional[str] = None


class AdmissionCreate(BaseModel):

    patient_id: int
    ward: str
    admitted_at: datetime
    features: dict


class AlertUpdate(BaseModel):

    status: Optional[str] = None
    assigned_to: Optional[str] = None
    action_notes: Optional[str] = None
    follow_up: Optional[dict] = None


class FollowUpCreate(BaseModel):

    admission_id: int
    title: str
    assigned_to: Optional[str] = None
    scheduled_for: datetime
    notes: Optional[str] = None


class FollowUpUpdate(BaseModel):

    status: str


class DischargeTaskCreate(BaseModel):

    admission_id: int
    title: str
    assigned_to: Optional[str] = None
    due_at: Optional[datetime] = None
    notes: Optional[str] = None


class DischargeTaskUpdate(BaseModel):

    status: str


class WardCreate(BaseModel):

    name: str
    capacity: int = Field(ge=1)


# ============================================================
# 6. WEBSOCKET CONNECTION MANAGER
# ============================================================

class ConnectionManager:

    def __init__(self):

        self.connections = []

    async def connect(self, websocket: WebSocket):

        await websocket.accept()
        self.connections.append(websocket)

    def disconnect(self, websocket: WebSocket):

        if websocket in self.connections:
            self.connections.remove(websocket)

    async def broadcast(self, message: dict):

        dead = []

        for connection in self.connections:

            try:

                await connection.send_json(message)

            except Exception:

                dead.append(connection)

        for connection in dead:

            self.disconnect(connection)


manager = ConnectionManager()


# ============================================================
# 7. DATETIME HELPERS
# ============================================================

def aware_datetime(value):

    if value is None:
        return None

    if value.tzinfo is None:

        return value.replace(
            tzinfo=timezone.utc
        )

    return value.astimezone(timezone.utc)


# ============================================================
# 8. SERIALIZATION FUNCTIONS
# ============================================================

def serialize_patient(patient):

    return {
        "id": patient.id,
        "patient_ref": patient.patient_ref,
        "age": patient.age,
        "gender": patient.gender,
        "created_at": (
            patient.created_at.isoformat()
            if patient.created_at else None
        ),
        "admission_count": len(patient.admissions),
    }


def serialize_admission(admission):

    patient = admission.patient

    return {
        "id": admission.id,
        "patient_id": admission.patient_id,
        "patient_ref": (
            patient.patient_ref if patient else None
        ),
        "ward": admission.ward,
        "admitted_at": (
            admission.admitted_at.isoformat()
            if admission.admitted_at else None
        ),
        "discharged_at": (
            admission.discharged_at.isoformat()
            if admission.discharged_at else None
        ),
        "status": admission.status,
        "risk_probability": float(
            admission.risk_probability or 0
        ),
        "high_risk": bool(admission.high_risk),
    }


def serialize_alert(alert):

    admission = alert.admission

    patient = (
        admission.patient
        if admission else None
    )

    return {
        "id": alert.id,
        "admission_id": alert.admission_id,
        "patient_ref": (
            patient.patient_ref if patient else None
        ),
        "ward": (
            admission.ward if admission else None
        ),
        "risk_probability": (
            float(admission.risk_probability or 0)
            if admission else 0
        ),
        "status": alert.status,
        "assigned_to": alert.assigned_to,
        "action_notes": alert.action_notes,
        "created_at": (
            alert.created_at.isoformat()
            if alert.created_at else None
        ),
        "updated_at": (
            alert.updated_at.isoformat()
            if alert.updated_at else None
        ),
    }


def serialize_followup(item):

    admission = item.admission

    patient = (
        admission.patient
        if admission else None
    )

    return {
        "id": item.id,
        "admission_id": item.admission_id,
        "patient_ref": (
            patient.patient_ref if patient else None
        ),
        "title": item.title,
        "assigned_to": item.assigned_to,
        "scheduled_for": (
            item.scheduled_for.isoformat()
            if item.scheduled_for else None
        ),
        "status": item.status,
        "notes": item.notes,
        "completed_at": (
            item.completed_at.isoformat()
            if item.completed_at else None
        ),
    }


def serialize_task(item):

    admission = item.admission

    patient = (
        admission.patient
        if admission else None
    )

    return {
        "id": item.id,
        "admission_id": item.admission_id,
        "patient_ref": (
            patient.patient_ref if patient else None
        ),
        "title": item.title,
        "assigned_to": item.assigned_to,
        "due_at": (
            item.due_at.isoformat()
            if item.due_at else None
        ),
        "status": item.status,
        "notes": item.notes,
        "completed_at": (
            item.completed_at.isoformat()
            if item.completed_at else None
        ),
    }


# ============================================================
# 9. MODEL VALIDATION
# ============================================================

def ensure_model():

    if not model_loaded or model is None:

        raise HTTPException(
            status_code=503,
            detail=(
                "Prediction model is unavailable: "
                f"{model_error or 'not loaded'}"
            ),
        )


# ============================================================
# 10. MODEL PREDICTION
# ============================================================

def predict_risk(features: dict):

    ensure_model()

    if not features:

        raise HTTPException(
            status_code=422,
            detail="Model features are required.",
        )

    missing = [
        name for name in EXPECTED_FEATURES
        if name not in features
    ]

    if missing:

        raise HTTPException(
            status_code=422,
            detail=f"Missing model features: {missing}",
        )

    extra = [
        name for name in features
        if name not in EXPECTED_FEATURES
    ]

    if extra:

        raise HTTPException(
            status_code=422,
            detail=f"Unexpected model features: {extra}",
        )

    if list(features.keys()) != EXPECTED_FEATURES:

        raise HTTPException(
            status_code=422,
            detail=(
                "Feature order does not match the "
                "training feature order."
            ),
        )

    try:

        # IMPORTANT:
        # Do not invent category encodings here.
        # The values must use the same preprocessing
        # and encoders used during model training.

        frame = pd.DataFrame(
            [features],
            columns=EXPECTED_FEATURES,
        )

        # Reject missing values.
        if frame.isnull().any().any():

            raise ValueError(
                "One or more model features are missing."
            )

        # Validate numeric fields.
        numeric_features = [
            name for name in EXPECTED_FEATURES
            if name not in CATEGORICAL_FEATURES
        ]

        for name in numeric_features:

            frame[name] = pd.to_numeric(
                frame[name],
                errors="raise",
            )

        # Predict using the saved model.
        if hasattr(model, "predict_proba"):

            probabilities = model.predict_proba(frame)

            probability = float(
                probabilities[0][-1]
            )

        else:

            prediction = model.predict(frame)

            probability = float(prediction[0])

        if not np.isfinite(probability):

            raise ValueError(
                "Model returned an invalid probability."
            )

        if not 0 <= probability <= 1:

            raise ValueError(
                "Model output is not a probability between 0 and 1. "
                "Check whether the saved model supports predict_proba."
            )

        high_risk = probability >= THRESHOLD

        return probability, {
            "probability": probability,
            "threshold": THRESHOLD,
            "high_risk": high_risk,
        }

    except HTTPException:

        raise

    except Exception as exc:

        raise HTTPException(
            status_code=422,
            detail=(
                "Prediction failed. Check training "
                f"preprocessing and feature types: {exc}"
            ),
        )


# ============================================================
# 11. SYNCHRONIZE RISK RECORDS
# ============================================================

def synchronize_risk_records(db: Session):

    admissions = db.scalars(
        select(Admission).options(
            joinedload(Admission.alert)
        )
    ).unique().all()

    for admission in admissions:

        probability = float(
            admission.risk_probability or 0
        )

        admission.high_risk = (
            probability >= THRESHOLD
        )

        if (
            admission.high_risk
            and admission.alert is None
        ):

            db.add(
                Alert(
                    admission_id=admission.id,
                    status="open",
                )
            )

    db.commit()


# ============================================================
# 12. HEALTH ENDPOINT
# ============================================================

@app.get("/health")
def health():

    return {
        "status": "ok",
        "model_loaded": model_loaded,
        "model_error": model_error,
        "threshold": THRESHOLD,
    }


# ============================================================
# 13. MODEL SCHEMA
# ============================================================

@app.get("/schema")
def get_schema():

    return {
        "features": feature_metadata
    }


@app.get("/model-info")
def model_info():

    return {
        "model": (
            type(model).__name__
            if model is not None
            else "Unavailable"
        ),
        "model_loaded": model_loaded,
        "model_error": model_error,
        "threshold": THRESHOLD,
        "total_features": len(feature_names),
        "features": feature_names,
    }


# ============================================================
# 14. PATIENT ENDPOINTS
# ============================================================

@app.post("/patients")
def create_patient(
    payload: PatientCreate,
    db: Session = Depends(get_db),
):

    existing = db.scalar(
        select(Patient).where(
            Patient.patient_ref == payload.patient_ref
        )
    )

    if existing:

        raise HTTPException(
            status_code=409,
            detail="Patient reference already exists.",
        )

    patient = Patient(
        patient_ref=payload.patient_ref.strip(),
        age=payload.age,
        gender=payload.gender,
    )

    db.add(patient)
    db.commit()
    db.refresh(patient)

    return serialize_patient(patient)


@app.get("/patients")
def list_patients(
    limit: int = 100,
    search: Optional[str] = None,
    db: Session = Depends(get_db),
):

    query = select(Patient).options(
        joinedload(Patient.admissions)
    )

    if search:

        query = query.where(
            Patient.patient_ref.ilike(
                f"%{search}%"
            )
        )

    patients = db.scalars(
        query.order_by(
            Patient.created_at.desc()
        ).limit(min(limit, 5000))
    ).unique().all()

    return [
        serialize_patient(patient)
        for patient in patients
    ]


# ============================================================
# 15. ADMISSION ENDPOINTS
# ============================================================

@app.post("/admissions")
async def create_admission(
    payload: AdmissionCreate,
    db: Session = Depends(get_db),
):

    patient = db.get(
        Patient,
        payload.patient_id,
    )

    if not patient:

        raise HTTPException(
            status_code=404,
            detail="Patient not found.",
        )

    probability, prediction = predict_risk(
        payload.features
    )

    high_risk = probability >= THRESHOLD

    admission = Admission(
        patient_id=payload.patient_id,
        ward=payload.ward,
        admitted_at=aware_datetime(
            payload.admitted_at
        ),
        model_features=payload.features,
        risk_probability=probability,
        high_risk=high_risk,
        status="active",
    )

    db.add(admission)
    db.flush()

    if high_risk:

        db.add(
            Alert(
                admission_id=admission.id,
                status="open",
            )
        )

    db.commit()
    db.refresh(admission)

    await manager.broadcast({
        "event": "admission_created",
        "admission_id": admission.id,
        "high_risk": high_risk,
    })

    result = serialize_admission(admission)

    result["prediction"] = prediction

    return result


@app.get("/admissions")
def list_admissions(
    limit: int = 100,
    db: Session = Depends(get_db),
):

    synchronize_risk_records(db)

    admissions = db.scalars(
        select(Admission)
        .options(
            joinedload(Admission.patient)
        )
        .order_by(
            Admission.created_at.desc()
        )
        .limit(min(limit, 5000))
    ).unique().all()

    return [
        serialize_admission(item)
        for item in admissions
    ]


@app.post("/admissions/{admission_id}/discharge")
def discharge_admission(
    admission_id: int,
    db: Session = Depends(get_db),
):

    admission = db.get(
        Admission,
        admission_id,
    )

    if not admission:

        raise HTTPException(
            status_code=404,
            detail="Admission not found.",
        )

    admission.status = "discharged"
    admission.discharged_at = utc_now()

    db.commit()
    db.refresh(admission)

    return serialize_admission(admission)


# ============================================================
# 16. RISK ALERT ENDPOINTS
# ============================================================

@app.get("/alerts")
def list_alerts(
    status: Optional[str] = None,
    db: Session = Depends(get_db),
):

    synchronize_risk_records(db)

    query = (
        select(Alert)
        .options(
            joinedload(
                Alert.admission
            ).joinedload(
                Admission.patient
            )
        )
        .order_by(
            Alert.created_at.desc()
        )
    )

    if status:

        query = query.where(
            Alert.status == status
        )

    alerts = db.scalars(
        query
    ).unique().all()

    return [
        serialize_alert(item)
        for item in alerts
    ]


@app.patch("/alerts/{alert_id}")
async def update_alert(
    alert_id: int,
    payload: AlertUpdate,
    db: Session = Depends(get_db),
):

    alert = db.scalar(
        select(Alert)
        .options(
            joinedload(
                Alert.admission
            ).joinedload(
                Admission.patient
            )
        )
        .where(Alert.id == alert_id)
    )

    if not alert:

        raise HTTPException(
            status_code=404,
            detail="Alert not found.",
        )

    if payload.status is not None:

        if payload.status not in {
            "open",
            "in_review",
            "closed",
        }:

            raise HTTPException(
                status_code=422,
                detail="Invalid alert status.",
            )

        alert.status = payload.status

    if payload.assigned_to is not None:

        alert.assigned_to = payload.assigned_to

    if payload.action_notes is not None:

        alert.action_notes = payload.action_notes

    created_followup = None

    if payload.follow_up:

        data = payload.follow_up

        try:

            scheduled = datetime.fromisoformat(
                data["scheduled_for"]
            )

            scheduled = aware_datetime(scheduled)

            followup = FollowUp(
                admission_id=alert.admission_id,
                title=data["title"],
                assigned_to=data.get("assigned_to"),
                scheduled_for=scheduled,
                status="pending",
            )

            db.add(followup)
            db.flush()

            created_followup = serialize_followup(
                followup
            )

        except (
            KeyError,
            TypeError,
            ValueError,
        ) as exc:

            raise HTTPException(
                status_code=422,
                detail=f"Invalid follow-up details: {exc}",
            )

    alert.updated_at = utc_now()

    db.commit()
    db.refresh(alert)

    await manager.broadcast({
        "event": "alert_updated",
        "alert_id": alert.id,
        "status": alert.status,
    })

    result = serialize_alert(alert)

    result["follow_up"] = created_followup

    return result


# ============================================================
# 17. FOLLOW-UP ENDPOINTS
# ============================================================

@app.get("/follow-ups")
def list_followups(
    db: Session = Depends(get_db),
):

    items = db.scalars(
        select(FollowUp)
        .options(
            joinedload(
                FollowUp.admission
            ).joinedload(
                Admission.patient
            )
        )
        .order_by(
            FollowUp.scheduled_for.asc()
        )
    ).unique().all()

    return [
        serialize_followup(item)
        for item in items
    ]


@app.post("/follow-ups")
def create_followup(
    payload: FollowUpCreate,
    db: Session = Depends(get_db),
):

    admission = db.get(
        Admission,
        payload.admission_id,
    )

    if not admission:

        raise HTTPException(
            status_code=404,
            detail="Admission not found.",
        )

    item = FollowUp(
        admission_id=payload.admission_id,
        title=payload.title,
        assigned_to=payload.assigned_to,
        scheduled_for=aware_datetime(
            payload.scheduled_for
        ),
        notes=payload.notes,
        status="pending",
    )

    db.add(item)
    db.commit()
    db.refresh(item)

    item = db.scalar(
        select(FollowUp)
        .options(
            joinedload(
                FollowUp.admission
            ).joinedload(
                Admission.patient
            )
        )
        .where(
            FollowUp.id == item.id
        )
    )

    return serialize_followup(item)


@app.patch("/follow-ups/{followup_id}")
def update_followup(
    followup_id: int,
    payload: FollowUpUpdate,
    db: Session = Depends(get_db),
):

    item = db.get(
        FollowUp,
        followup_id,
    )

    if not item:

        raise HTTPException(
            status_code=404,
            detail="Follow-up not found.",
        )

    if payload.status not in {
        "pending",
        "completed",
        "cancelled",
    }:

        raise HTTPException(
            status_code=422,
            detail="Invalid follow-up status.",
        )

    item.status = payload.status

    if payload.status == "completed":

        item.completed_at = utc_now()

    db.commit()
    db.refresh(item)

    item = db.scalar(
        select(FollowUp)
        .options(
            joinedload(
                FollowUp.admission
            ).joinedload(
                Admission.patient
            )
        )
        .where(
            FollowUp.id == followup_id
        )
    )

    return serialize_followup(item)


# ============================================================
# 18. DISCHARGE TASK ENDPOINTS
# ============================================================

@app.get("/discharge-tasks")
def list_discharge_tasks(
    db: Session = Depends(get_db),
):

    items = db.scalars(
        select(DischargeTask)
        .options(
            joinedload(
                DischargeTask.admission
            ).joinedload(
                Admission.patient
            )
        )
        .order_by(
            DischargeTask.created_at.desc()
        )
    ).unique().all()

    return [
        serialize_task(item)
        for item in items
    ]


@app.post("/discharge-tasks")
def create_discharge_task(
    payload: DischargeTaskCreate,
    db: Session = Depends(get_db),
):

    admission = db.get(
        Admission,
        payload.admission_id,
    )

    if not admission:

        raise HTTPException(
            status_code=404,
            detail="Admission not found.",
        )

    item = DischargeTask(
        admission_id=payload.admission_id,
        title=payload.title,
        assigned_to=payload.assigned_to,
        due_at=(
            aware_datetime(payload.due_at)
            if payload.due_at else None
        ),
        notes=payload.notes,
        status="pending",
    )

    db.add(item)
    db.commit()
    db.refresh(item)

    item = db.scalar(
        select(DischargeTask)
        .options(
            joinedload(
                DischargeTask.admission
            ).joinedload(
                Admission.patient
            )
        )
        .where(
            DischargeTask.id == item.id
        )
    )

    return serialize_task(item)


@app.patch("/discharge-tasks/{task_id}")
def update_discharge_task(
    task_id: int,
    payload: DischargeTaskUpdate,
    db: Session = Depends(get_db),
):

    item = db.get(
        DischargeTask,
        task_id,
    )

    if not item:

        raise HTTPException(
            status_code=404,
            detail="Discharge task not found.",
        )

    if payload.status not in {
        "pending",
        "completed",
        "cancelled",
    }:

        raise HTTPException(
            status_code=422,
            detail="Invalid task status.",
        )

    item.status = payload.status

    if payload.status == "completed":

        item.completed_at = utc_now()

    db.commit()
    db.refresh(item)

    return serialize_task(item)


# ============================================================
# 19. WARD ENDPOINTS
# ============================================================

@app.get("/wards")
def list_wards(
    db: Session = Depends(get_db),
):

    wards = db.scalars(
        select(Ward).order_by(Ward.name)
    ).all()

    result = []

    for ward in wards:

        occupied = db.scalar(
            select(func.count(Admission.id)).where(
                Admission.ward == ward.name,
                Admission.status == "active",
            )
        ) or 0

        result.append({
            "id": ward.id,
            "name": ward.name,
            "capacity": ward.capacity,
            "occupied": occupied,
            "available": max(
                ward.capacity - occupied,
                0,
            ),
        })

    return result


@app.post("/wards")
def create_ward(
    payload: WardCreate,
    db: Session = Depends(get_db),
):

    existing = db.scalar(
        select(Ward).where(
            Ward.name == payload.name
        )
    )

    if existing:

        raise HTTPException(
            status_code=409,
            detail="Ward already exists.",
        )

    ward = Ward(
        name=payload.name.strip(),
        capacity=payload.capacity,
    )

    db.add(ward)
    db.commit()
    db.refresh(ward)

    return {
        "id": ward.id,
        "name": ward.name,
        "capacity": ward.capacity,
        "occupied": 0,
        "available": ward.capacity,
    }


# ============================================================
# 20. ANALYTICS ENDPOINT
# ============================================================

@app.get("/analytics")
def analytics(
    db: Session = Depends(get_db),
):

    synchronize_risk_records(db)

    total_patients = db.scalar(
        select(func.count(Patient.id))
    ) or 0

    total_admissions = db.scalar(
        select(func.count(Admission.id))
    ) or 0

    active_admissions = db.scalar(
        select(func.count(Admission.id)).where(
            Admission.status == "active"
        )
    ) or 0

    high_risk = db.scalar(
        select(func.count(Admission.id)).where(
            Admission.high_risk.is_(True)
        )
    ) or 0

    lower_risk = db.scalar(
        select(func.count(Admission.id)).where(
            Admission.high_risk.is_(False)
        )
    ) or 0

    open_alerts = db.scalar(
        select(func.count(Alert.id)).where(
            Alert.status.in_([
                "open",
                "in_review",
            ])
        )
    ) or 0

    pending_followups = db.scalar(
        select(func.count(FollowUp.id)).where(
            FollowUp.status == "pending"
        )
    ) or 0

    now = utc_now()

    start_of_day = datetime.combine(
        now.date(),
        time.min,
        tzinfo=timezone.utc,
    )

    next_day = (
        start_of_day + timedelta(days=1)
    )

    overdue = db.scalar(
        select(func.count(FollowUp.id)).where(
            FollowUp.status == "pending",
            FollowUp.scheduled_for < start_of_day,
        )
    ) or 0

    due_today = db.scalar(
        select(func.count(FollowUp.id)).where(
            FollowUp.status == "pending",
            FollowUp.scheduled_for >= start_of_day,
            FollowUp.scheduled_for < next_day,
        )
    ) or 0

    due_followups = db.scalar(
        select(func.count(FollowUp.id)).where(
            FollowUp.status == "pending",
            FollowUp.scheduled_for < next_day,
        )
    ) or 0

    average_risk = db.scalar(
        select(func.avg(Admission.risk_probability))
    ) or 0.0

    return {
        "total_patients": total_patients,
        "total_admissions": total_admissions,
        "active_admissions": active_admissions,
        "high_risk_admissions": high_risk,
        "lower_risk_admissions": lower_risk,
        "open_alerts": open_alerts,
        "pending_follow_ups": pending_followups,
        "overdue_follow_ups": overdue,
        "due_today_follow_ups": due_today,
        "due_follow_ups": due_followups,
        "average_risk_probability": float(
            average_risk
        ),
        "threshold": THRESHOLD,
    }


# ============================================================
# 21. WEBSOCKET ALERTS
# ============================================================

@app.websocket("/ws/alerts")
async def alert_websocket(
    websocket: WebSocket,
):

    await manager.connect(websocket)

    try:

        while True:

            await websocket.receive_text()

    except WebSocketDisconnect:

        manager.disconnect(websocket)

    except Exception:

        manager.disconnect(websocket)