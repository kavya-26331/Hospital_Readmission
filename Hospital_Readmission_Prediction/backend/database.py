"""Database configuration and SQLAlchemy models for MediPredict."""

import os
from datetime import datetime, timezone
from pathlib import Path

from dotenv import load_dotenv
from sqlalchemy import (
    Boolean,
    Column,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    JSON,
    String,
    Text,
    create_engine,
)
from sqlalchemy.engine import URL
from sqlalchemy.orm import (
    declarative_base,
    relationship,
    sessionmaker,
)

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")


def build_database_url():
    database_url = os.getenv("DATABASE_URL")

    if database_url:
        return database_url

    password = os.getenv("DB_PASSWORD") or os.getenv("PGPASSWORD")
    user = os.getenv("DB_USER") or os.getenv("PGUSER", "postgres")
    host = os.getenv("DB_HOST") or os.getenv("PGHOST", "localhost")
    port = os.getenv("DB_PORT") or os.getenv("PGPORT", "5432")
    database = os.getenv("DB_NAME") or os.getenv(
        "PGDATABASE", "Hospital_data"
    )

    if not password:
        raise ValueError(
            "Set DATABASE_URL or DB_PASSWORD in your .env file."
        )

    return URL.create(
        "postgresql+psycopg2",
        username=user,
        password=password,
        host=host,
        port=int(port),
        database=database,
    )


DATABASE_URL = build_database_url()

engine_options = {"pool_pre_ping": True}

if str(DATABASE_URL).startswith("sqlite"):
    engine_options["connect_args"] = {"check_same_thread": False}

engine = create_engine(DATABASE_URL, **engine_options)

SessionLocal = sessionmaker(
    autocommit=False,
    autoflush=False,
    bind=engine,
)

Base = declarative_base()


def utc_now():
    return datetime.now(timezone.utc)


class Patient(Base):
    __tablename__ = "patients"

    id = Column(Integer, primary_key=True, index=True)
    patient_ref = Column(String(100), unique=True, nullable=False, index=True)
    age = Column(Integer, nullable=True)
    gender = Column(String(50), nullable=True)
    created_at = Column(
        DateTime(timezone=True), default=utc_now, nullable=False
    )

    admissions = relationship(
        "Admission",
        back_populates="patient",
        cascade="all, delete-orphan",
    )


class Admission(Base):
    __tablename__ = "admissions"

    id = Column(Integer, primary_key=True, index=True)
    patient_id = Column(
        Integer, ForeignKey("patients.id"), nullable=False, index=True
    )
    ward = Column(String(100), nullable=False)
    admitted_at = Column(DateTime(timezone=True), nullable=False)
    discharged_at = Column(DateTime(timezone=True), nullable=True)
    status = Column(String(30), default="active", nullable=False)
    model_features = Column(JSON, nullable=True)
    risk_probability = Column(Float, nullable=False, default=0.0)
    high_risk = Column(
        Boolean, nullable=False, default=False, index=True
    )
    created_at = Column(
        DateTime(timezone=True), default=utc_now, nullable=False
    )

    patient = relationship("Patient", back_populates="admissions")
    alert = relationship(
        "Alert",
        back_populates="admission",
        uselist=False,
        cascade="all, delete-orphan",
    )
    follow_ups = relationship(
        "FollowUp",
        back_populates="admission",
        cascade="all, delete-orphan",
    )
    discharge_tasks = relationship(
        "DischargeTask",
        back_populates="admission",
        cascade="all, delete-orphan",
    )


class Alert(Base):
    __tablename__ = "alerts"

    id = Column(Integer, primary_key=True, index=True)
    admission_id = Column(
        Integer,
        ForeignKey("admissions.id"),
        unique=True,
        nullable=False,
        index=True,
    )
    status = Column(String(30), default="open", nullable=False)
    assigned_to = Column(String(150), nullable=True)
    action_notes = Column(Text, nullable=True)
    created_at = Column(
        DateTime(timezone=True), default=utc_now, nullable=False
    )
    updated_at = Column(
        DateTime(timezone=True),
        default=utc_now,
        onupdate=utc_now,
        nullable=False,
    )

    admission = relationship("Admission", back_populates="alert")


class FollowUp(Base):
    __tablename__ = "follow_ups"

    id = Column(Integer, primary_key=True, index=True)
    admission_id = Column(
        Integer, ForeignKey("admissions.id"), nullable=False, index=True
    )
    title = Column(String(200), nullable=False)
    assigned_to = Column(String(150), nullable=True)
    scheduled_for = Column(
        DateTime(timezone=True), nullable=False, index=True
    )
    status = Column(String(30), default="pending", nullable=False)
    notes = Column(Text, nullable=True)
    completed_at = Column(DateTime(timezone=True), nullable=True)
    created_at = Column(
        DateTime(timezone=True), default=utc_now, nullable=False
    )

    admission = relationship("Admission", back_populates="follow_ups")


class DischargeTask(Base):
    __tablename__ = "discharge_tasks"

    id = Column(Integer, primary_key=True, index=True)
    admission_id = Column(
        Integer, ForeignKey("admissions.id"), nullable=False, index=True
    )
    title = Column(String(200), nullable=False)
    assigned_to = Column(String(150), nullable=True)
    status = Column(String(30), default="pending", nullable=False)
    due_at = Column(DateTime(timezone=True), nullable=True)
    notes = Column(Text, nullable=True)
    completed_at = Column(DateTime(timezone=True), nullable=True)
    created_at = Column(
        DateTime(timezone=True), default=utc_now, nullable=False
    )

    admission = relationship("Admission", back_populates="discharge_tasks")


class Ward(Base):
    __tablename__ = "wards"

    id = Column(Integer, primary_key=True, index=True)
    name = Column(String(100), unique=True, nullable=False)
    capacity = Column(Integer, nullable=False)
    created_at = Column(
        DateTime(timezone=True), default=utc_now, nullable=False
    )


# Create the tables in the database on startup
Base.metadata.create_all(bind=engine)


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
