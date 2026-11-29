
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
from sqlalchemy.orm import (
    declarative_base,
    relationship,
    sessionmaker,
)

# --------------------------------------------------
# Environment configuration
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")


def build_database_url():
    """
    Read the PostgreSQL connection URL from environment variables.
    Render PostgreSQL uses DATABASE_URL.
    """

    database_url = os.getenv("DATABASE_URL")

    if not database_url:
        raise ValueError(
            "DATABASE_URL is missing. "
            "Please add DATABASE_URL in Render Environment."
        )

    # Ensure SQLAlchemy uses Psycopg 3
    if database_url.startswith("postgres://"):
        database_url = database_url.replace(
            "postgres://",
            "postgresql+psycopg://",
            1,
        )

    elif database_url.startswith("postgresql://"):
        database_url = database_url.replace(
            "postgresql://",
            "postgresql+psycopg://",
            1,
        )

    return database_url


# --------------------------------------------------
# Database engine
# --------------------------------------------------

DATABASE_URL = build_database_url()

engine = create_engine(
    DATABASE_URL,
    pool_pre_ping=True,
)

SessionLocal = sessionmaker(
    autocommit=False,
    autoflush=False,
    bind=engine,
)

Base = declarative_base()


# --------------------------------------------------
# Utility function
# --------------------------------------------------

def utc_now():
    return datetime.now(timezone.utc)


# --------------------------------------------------
# Patient model
# --------------------------------------------------

class Patient(Base):
    __tablename__ = "patients"

    id = Column(Integer, primary_key=True, index=True)
    patient_ref = Column(
        String(100),
        unique=True,
        nullable=False,
        index=True,
    )
    age = Column(Integer, nullable=True)
    gender = Column(String(50), nullable=True)

    created_at = Column(
        DateTime(timezone=True),
        default=utc_now,
        nullable=False,
    )

    admissions = relationship(
        "Admission",
        back_populates="patient",
        cascade="all, delete-orphan",
    )


# --------------------------------------------------
# Admission model
# --------------------------------------------------

class Admission(Base):
    __tablename__ = "admissions"

    id = Column(Integer, primary_key=True, index=True)

    patient_id = Column(
        Integer,
        ForeignKey("patients.id"),
        nullable=False,
        index=True,
    )

    ward = Column(String(100), nullable=False)

    admitted_at = Column(
        DateTime(timezone=True),
        nullable=False,
    )

    discharged_at = Column(
        DateTime(timezone=True),
        nullable=True,
    )

    status = Column(
        String(30),
        default="active",
        nullable=False,
    )

    model_features = Column(JSON, nullable=True)

    risk_probability = Column(
        Float,
        nullable=False,
        default=0.0,
    )

    high_risk = Column(
        Boolean,
        nullable=False,
        default=False,
        index=True,
    )

    created_at = Column(
        DateTime(timezone=True),
        default=utc_now,
        nullable=False,
    )

    patient = relationship(
        "Patient",
        back_populates="admissions",
    )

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


# --------------------------------------------------
# Alert model
# --------------------------------------------------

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

    status = Column(
        String(30),
        default="open",
        nullable=False,
    )

    assigned_to = Column(
        String(150),
        nullable=True,
    )

    action_notes = Column(
        Text,
        nullable=True,
    )

    created_at = Column(
        DateTime(timezone=True),
        default=utc_now,
        nullable=False,
    )

    updated_at = Column(
        DateTime(timezone=True),
        default=utc_now,
        onupdate=utc_now,
        nullable=False,
    )

    admission = relationship(
        "Admission",
        back_populates="alert",
    )


# --------------------------------------------------
# Follow-up model
# --------------------------------------------------

class FollowUp(Base):
    __tablename__ = "follow_ups"

    id = Column(Integer, primary_key=True, index=True)

    admission_id = Column(
        Integer,
        ForeignKey("admissions.id"),
        nullable=False,
        index=True,
    )

    title = Column(
        String(200),
        nullable=False,
    )

    assigned_to = Column(
        String(150),
        nullable=True,
    )

    scheduled_for = Column(
        DateTime(timezone=True),
        nullable=False,
        index=True,
    )

    status = Column(
        String(30),
        default="pending",
        nullable=False,
    )

    notes = Column(
        Text,
        nullable=True,
    )

    completed_at = Column(
        DateTime(timezone=True),
        nullable=True,
    )

    created_at = Column(
        DateTime(timezone=True),
        default=utc_now,
        nullable=False,
    )

    admission = relationship(
        "Admission",
        back_populates="follow_ups",
    )


# --------------------------------------------------
# Discharge task model
# --------------------------------------------------

class DischargeTask(Base):
    __tablename__ = "discharge_tasks"

    id = Column(Integer, primary_key=True, index=True)

    admission_id = Column(
        Integer,
        ForeignKey("admissions.id"),
        nullable=False,
        index=True,
    )

    title = Column(
        String(200),
        nullable=False,
    )

    assigned_to = Column(
        String(150),
        nullable=True,
    )

    status = Column(
        String(30),
        default="pending",
        nullable=False,
    )

    due_at = Column(
        DateTime(timezone=True),
        nullable=True,
    )

    notes = Column(
        Text,
        nullable=True,
    )

    completed_at = Column(
        DateTime(timezone=True),
        nullable=True,
    )

    created_at = Column(
        DateTime(timezone=True),
        default=utc_now,
        nullable=False,
    )

    admission = relationship(
        "Admission",
        back_populates="discharge_tasks",
    )


# --------------------------------------------------
# Ward model
# --------------------------------------------------

class Ward(Base):
    __tablename__ = "wards"

    id = Column(Integer, primary_key=True, index=True)

    name = Column(
        String(100),
        unique=True,
        nullable=False,
    )

    capacity = Column(
        Integer,
        nullable=False,
    )

    created_at = Column(
        DateTime(timezone=True),
        default=utc_now,
        nullable=False,
    )


# --------------------------------------------------
# Create database tables
# --------------------------------------------------

Base.metadata.create_all(bind=engine)


# --------------------------------------------------
# Database session dependency
# --------------------------------------------------

def get_db():
    db = SessionLocal()

    try:
        yield db
    finally:
        db.close()

