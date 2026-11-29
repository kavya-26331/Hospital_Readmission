####final frontend
"""MediPredict Streamlit console for hospital readmission workflows."""

from datetime import datetime, timedelta
import os

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import requests
import streamlit as st
from streamlit_autorefresh import st_autorefresh


st.set_page_config(
    page_title="MediPredict | Care Operations",
    page_icon="🏥",
    layout="wide",
)

API_URL = os.getenv(
    "MEDIPREDICT_API_URL",
    "http://127.0.0.1:8000"
).rstrip("/")


st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@500;600;700;800&display=swap');

:root {
    --navy:#10243D;
    --blue:#2563EB;
    --bg:#F4F7FB;
    --muted:#75839A;
    --border:#E6EBF2;
}

html, body, [class*="css"] {
    font-family:'DM Sans',sans-serif;
}

.stApp {
    background:var(--bg);
}

[data-testid="stSidebar"] {
    background:#10243D;
}

[data-testid="stSidebar"] * {
    color:white;
}

.block-container {
    max-width:1500px;
    padding-top:1.6rem;
}

.page-heading {
    color:var(--navy);
    font-family:Manrope,sans-serif;
    font-size:30px;
    font-weight:800;
    letter-spacing:-.7px;
}

.page-description {
    color:var(--muted);
    margin:0 0 22px;
}

.hero {
    background:linear-gradient(115deg,#10243D,#174B80 68%,#2876C5);
    color:white;
    border-radius:18px;
    padding:28px 32px;
    margin-bottom:22px;
}

.hero h2 {
    color:white;
    font-family:Manrope,sans-serif;
    margin:9px 0;
}

.hero p {
    color:#D5E5F8;
    margin-bottom:0;
}

.metric-card {
    background:white;
    border:1px solid var(--border);
    border-radius:14px;
    padding:18px 20px;
    min-height:112px;
}

.metric-label {
    color:var(--muted);
    font-size:11px;
    font-weight:700;
    letter-spacing:.6px;
}

.metric-value {
    color:var(--navy);
    font-family:Manrope,sans-serif;
    font-size:27px;
    font-weight:800;
    margin-top:5px;
}

.stButton>button,
.stFormSubmitButton>button {
    border-radius:9px;
    font-weight:700;
    min-height:42px;
}

[data-testid="stDataFrame"] {
    border:1px solid var(--border);
    border-radius:10px;
}

footer,#MainMenu {
    visibility:hidden;
}
</style>
""", unsafe_allow_html=True)


# ---------------------------------------------------------
# API HELPERS
# ---------------------------------------------------------

def api_request(method: str, path: str, **kwargs):
    response = requests.request(
        method,
        f"{API_URL}{path}",
        timeout=20,
        **kwargs,
    )

    if not response.ok:
        try:
            detail = response.json().get("detail", response.text)
        except ValueError:
            detail = response.text

        raise RuntimeError(
            f"API {response.status_code}: {detail}"
        )

    return response.json() if response.content else None


def metric(label: str, value, icon: str = ""):
    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-label">{icon} {label}</div>
            <div class="metric-value">{value}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def format_time(value):
    if not value:
        return "—"

    return str(value).replace("T", " ")[:16]


def deduplicate_patients(records):
    """Keep one patient row per hospital reference (latest record wins)."""
    unique = {}

    for patient in records or []:
        patient_ref = str(patient.get("patient_ref") or "").strip().casefold()
        key = patient_ref or f'id:{patient.get("id")}'

        if key == "id:None":
            continue

        existing = unique.get(key)
        current_created = str(patient.get("created_at") or "")
        existing_created = str((existing or {}).get("created_at") or "")

        if existing is None or current_created >= existing_created:
            unique[key] = patient

    return list(unique.values())


def show_error(error: Exception):
    st.error(str(error))


def load(path: str, default=None):
    """Load data from the API without crashing the dashboard."""

    if default is None:
        default = []

    try:
        return api_request("GET", path)
    except Exception as error:
        show_error(error)
        return default


# ---------------------------------------------------------
# INITIAL API CONNECTION
# ---------------------------------------------------------

try:
    health = api_request("GET", "/health")
    schema = api_request("GET", "/schema")

except Exception as error:
    st.error(
        f"Cannot connect to the MediPredict API at {API_URL}."
    )

    st.info(
        "Start the backend with "
        "`uvicorn backend.main:app --reload`, "
        "then refresh this page."
    )

    st.exception(error)
    st.stop()


# Automatically refresh dashboard every 15 seconds.
st_autorefresh(
    interval=15000,
    key="medipredict-refresh",
)


# ---------------------------------------------------------
# SIDEBAR
# ---------------------------------------------------------

with st.sidebar:

    st.markdown(
        """
        <div style='padding:14px 4px 20px'>
            <div style='font-size:36px'>✚</div>
            <div style='font:800 23px Manrope'>MediPredict</div>
            <div style='font-size:10px;letter-spacing:2px;color:#9FB4CD'>
                CARE OPERATIONS
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.divider()

    page = st.radio(
        "Workspace",
        [
            "Overview",
            "Patients",
            "Admissions & Assessment",
            "Risk Alerts",
            "Follow-up Care",
            "Discharge Planning",
            "Beds & Wards",
            "Analytics",
            
        ],
        label_visibility="collapsed",
    )

    st.divider()

    st.caption("SYSTEM STATUS")

    st.success(
        "API and model connected"
        if health.get("model_loaded")
        else "API connected; model unavailable"
    )

    st.caption("Refreshes every 15 seconds")


# ---------------------------------------------------------
# PAGE HEADER
# ---------------------------------------------------------

st.markdown(
    '<div class="page-heading">'
    'Hospital Readmission Management'
    '</div>',
    unsafe_allow_html=True,
)

st.markdown(
    '<div class="page-description">'
    'A persistent patient-care operations workspace '
    'with LightGBM decision support.'
    '</div>',
    unsafe_allow_html=True,
)


# =========================================================
# 1. OVERVIEW
# =========================================================

if page == "Overview":

    stats = load("/analytics", {})
    admissions = load("/admissions?limit=8")

    # Use unique patient references so duplicate API rows do not inflate
    # the patient count or appear more than once in the directory.
    overview_patients = deduplicate_patients(
        load("/patients?limit=2000")
    )

    # Include both open and in-review alerts.
    alerts = load("/alerts")
    alerts = [
        alert for alert in alerts
        if alert.get("status") in ("open", "in_review")
    ]

    st.markdown(
        """
        <div class="hero">
            <div>AI-ASSISTED CARE OPERATIONS</div>
            <h2>See risk early. Coordinate care confidently.</h2>
            <p>
                Register patients, record admissions, review
                model-generated risk flags, and coordinate
                follow-up and discharge workflows.
                Clinical decisions remain with qualified care teams.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Five clickable summary cards. Selecting a card displays its records below.
    detail_key = "overview_detail"
    if detail_key not in st.session_state:
        st.session_state[detail_key] = None

    cards = [
        ("patients", "PATIENTS", len(overview_patients), "👥"),
        ("active_admissions", "ACTIVE ADMISSIONS",
         stats.get("active_admissions", 0), "🏥"),
        ("high_risk", "HIGH-RISK FLAGS",
         stats.get("high_risk_admissions", 0), "⚑"),
        ("active_alerts", "ACTIVE ALERTS",
         len(alerts), "🔔"),
        ("followups", "FOLLOW-UPS DUE",
         stats.get("due_follow_ups",
                   stats.get("pending_follow_ups", 0)), "📅"),
    ]

    columns = st.columns(5)
    for col, (key, label, value, icon) in zip(columns, cards):
        with col:
            if st.button(
                f"{icon}  {label}  ·  {value}",
                key=f"overview_card_{key}",
                use_container_width=True,
                type="primary" if st.session_state[detail_key] == key else "secondary",
            ):
                st.session_state[detail_key] = (
                    None if st.session_state[detail_key] == key else key
                )

    selected_detail = st.session_state[detail_key]

    if selected_detail:
        st.markdown("---")

        if selected_detail == "patients":
            st.subheader("Patient records")
            if overview_patients:
                st.dataframe(
                    pd.DataFrame([
                        {
                            "ID": p.get("id"),
                            "Patient reference": p.get("patient_ref"),
                            "Age": p.get("age") if p.get("age") is not None else "—",
                            "Gender": p.get("gender") or "—",
                            "Admissions": p.get("admission_count", 0),
                            "Registered": format_time(p.get("created_at")),
                        }
                        for p in overview_patients
                    ]),
                    use_container_width=True,
                    hide_index=True,
                )
            else:
                st.info("No patient records found.")

        elif selected_detail in ("active_admissions", "high_risk"):
            st.subheader(
                "Active admission records" if selected_detail == "active_admissions"
                else "High-risk admission records"
            )
            all_admissions = load("/admissions?limit=2000")
            if selected_detail == "active_admissions":
                rows = [a for a in all_admissions if a.get("status") == "active"]
            else:
                rows = [a for a in all_admissions if a.get("high_risk")]
            if rows:
                st.dataframe(
                    pd.DataFrame([
                        {
                            "Admission": a.get("id"),
                            "Patient reference": a.get("patient_ref"),
                            "Ward": a.get("ward"),
                            "Status": str(a.get("status", "")).title(),
                            "Risk": f'{float(a.get("risk_probability") or 0):.1%}',
                            "Admitted": format_time(a.get("admitted_at")),
                        }
                        for a in rows
                    ]),
                    use_container_width=True,
                    hide_index=True,
                )
            else:
                st.info("No matching admission records found.")

        elif selected_detail == "active_alerts":
            st.subheader("Active alert records")
            if alerts:
                st.dataframe(
                    pd.DataFrame([
                        {
                            "Alert": a.get("id"),
                            "Admission": a.get("admission_id"),
                            "Patient reference": a.get("patient_ref"),
                            "Ward": a.get("ward"),
                            "Risk": f'{float(a.get("risk_probability") or 0):.1%}',
                            "Status": str(a.get("status", "")).replace("_", " ").title(),
                            "Assigned to": a.get("assigned_to") or "Unassigned",
                            "Created": format_time(a.get("created_at")),
                        }
                        for a in alerts
                    ]),
                    use_container_width=True,
                    hide_index=True,
                )
            else:
                st.info("No active alerts found.")

        elif selected_detail == "followups":
            st.subheader("Pending follow-up records")
            followups = load("/follow-ups")
            pending_followups = [
                f for f in followups if f.get("status") == "pending"
            ]
            if pending_followups:
                st.dataframe(
                    pd.DataFrame([
                        {
                            "ID": f.get("id"),
                            "Patient reference": f.get("patient_ref"),
                            "Admission": f.get("admission_id"),
                            "Follow-up": f.get("title"),
                            "Assigned to": f.get("assigned_to") or "Unassigned",
                            "Scheduled": format_time(f.get("scheduled_for")),
                            "Status": str(f.get("status", "")).title(),
                        }
                        for f in pending_followups
                    ]),
                    use_container_width=True,
                    hide_index=True,
                )
            else:
                st.info("No pending follow-ups found.")

        st.markdown("---")

    left, right = st.columns([1.5, 1])

    # Recent admissions
    with left:

        st.subheader("Recent admissions")

        if admissions:

            st.dataframe(
                pd.DataFrame([
                    {
                        "Admission": a["id"],
                        "Patient ref": a["patient_ref"],
                        "Ward": a["ward"],
                        "Status": a["status"].title(),
                        "Risk": f'{a["risk_probability"]:.1%}',
                        "Flag": (
                            "High"
                            if a["high_risk"]
                            else "Lower"
                        ),
                        "Admitted": format_time(a["admitted_at"]),
                    }
                    for a in admissions
                ]),
                use_container_width=True,
                hide_index=True,
            )

        else:
            st.info("No admissions recorded yet.")

    # Risk distribution
    with right:

        st.subheader("Risk distribution")

        high = stats.get("high_risk_admissions", 0)
        lower = stats.get("lower_risk_admissions", 0)

        if high + lower:

            fig = go.Figure(
                go.Pie(
                    labels=["High risk", "Lower risk"],
                    values=[high, lower],
                    hole=.68,
                    marker_colors=["#E35D6A", "#21A67A"],
                    textinfo="label+value",
                )
            )

            fig.update_layout(
                height=280,
                margin=dict(l=4, r=4, t=8, b=8),
                showlegend=False,
                paper_bgcolor="rgba(0,0,0,0)",
            )

            st.plotly_chart(
                fig,
                use_container_width=True,
            )

        else:
            st.info(
                "Risk distribution appears after admission assessments."
            )

    # Open alerts
    st.subheader("Active risk alerts")

    if alerts:

        st.dataframe(
            pd.DataFrame([
                {
                    "Alert": a["id"],
                    "Patient ref": a["patient_ref"],
                    "Ward": a["ward"],
                    "Risk probability": f'{a["risk_probability"]:.1%}',
                    "Status": a["status"].replace(
                        "_", " "
                    ).title(),
                    "Assigned to": (
                        a["assigned_to"] or "Unassigned"
                    ),
                    "Created": format_time(a["created_at"]),
                }
                for a in alerts[:8]
            ]),
            use_container_width=True,
            hide_index=True,
        )

    else:
        st.success("No active alerts.")


# =========================================================
# 2. PATIENTS
# =========================================================

elif page == "Patients":

    st.subheader("Patient directory")

    with st.expander(
        "Register patient",
        expanded=False,
    ):

        with st.form(
            "patient-create",
            clear_on_submit=True,
        ):

            c1, c2, c3 = st.columns(3)

            patient_ref = c1.text_input(
                "Hospital patient reference *",
                placeholder="e.g. PAT-1042",
            )

            age = c2.number_input(
                "Age",
                min_value=0,
                max_value=125,
                value=0,
            )

            gender = c3.text_input(
                "Gender (optional)"
            )

            submitted = st.form_submit_button(
                "Register patient",
                type="primary",
            )

        if submitted:

            if not patient_ref.strip():

                st.warning("Enter a patient reference.")

            else:

                try:

                    api_request(
                        "POST",
                        "/patients",
                        json={
                            "patient_ref": patient_ref.strip(),
                            "age": int(age) if age else None,
                            "gender": gender.strip() or None,
                        },
                    )

                    st.success("Patient registered.")
                    st.rerun()

                except Exception as error:
                    show_error(error)

    search = st.text_input(
        "Search patient references",
        placeholder="Patient reference",
    )

    if search:
        patients = load(
            f"/patients?limit=500&search={requests.utils.quote(search)}"
        )
    else:
        patients = load("/patients?limit=500")

    patients = deduplicate_patients(patients)

    if patients:

        st.dataframe(
            pd.DataFrame([
                {
                    "ID": p["id"],
                    "Patient reference": p["patient_ref"],
                    "Age": (
                        p["age"]
                        if p["age"] is not None
                        else "—"
                    ),
                    "Gender": p["gender"] or "—",
                    "Admissions": p["admission_count"],
                    "Registered": format_time(p["created_at"]),
                }
                for p in patients
            ]),
            use_container_width=True,
            hide_index=True,
        )

    else:
        st.info(
            "No matching patients. Register a patient to get started."
        )

    st.caption(
        "Use hospital-approved identifiers only. "
        "This prototype does not connect to an EHR/HIS."
    )


# =========================================================
# 3. ADMISSIONS & ASSESSMENT
# =========================================================

elif page == "Admissions & Assessment":

    st.subheader(
        "Record an admission and generate a risk estimate"
    )

    # Exact feature names and order supplied for the trained model.
    FEATURE_ORDER = [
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

    DERIVED_FEATURES = {
        "age_group",
        "severity_los_interaction",
        "charges_per_day",
        "admission_month",
        "admission_dayofweek",
    }

    # Read available metadata without requiring a particular /schema shape.
    # Supported formats:
    #   {"features": [{"name": "...", "type": "...", "options": [...]}]}
    #   {"features": {"age": {"type": "numeric"}, ...}}
    #   {"features": ["age", "gender", ...]}
    raw_schema_features = schema.get("features", [])
    schema_features = {}

    if isinstance(raw_schema_features, list):
        for item in raw_schema_features:
            if isinstance(item, dict):
                feature_name = item.get("name") or item.get("feature")
                if feature_name:
                    schema_features[feature_name] = item
            elif isinstance(item, str):
                schema_features[item] = {}

    elif isinstance(raw_schema_features, dict):
        for feature_name, metadata in raw_schema_features.items():
            schema_features[feature_name] = (
                metadata if isinstance(metadata, dict) else {}
            )

    patients = deduplicate_patients(load("/patients?limit=1000"))
    wards = load("/wards")

    if not patients:
        st.info(
            "Register a patient before creating an admission."
        )

    else:
        patient_options = {
            f'{p["patient_ref"]} · ID {p["id"]}': p
            for p in patients
        }

        ward_names = [
            w["name"] for w in wards
            if isinstance(w, dict) and w.get("name")
        ]

        with st.form("admission-create"):

            patient_label = st.selectbox(
                "Patient",
                list(patient_options.keys()),
            )
            selected_patient = patient_options[patient_label]

            if ward_names:
                assigned_ward = st.selectbox(
                    "Operational ward",
                    ward_names,
                )
            else:
                assigned_ward = st.text_input(
                    "Operational ward",
                    value="A1",
                )

            admitted_at = st.date_input(
                "Admission date",
                value=datetime.now().date(),
            )

            st.markdown("---")
            st.markdown("### Model features")
            st.caption(
                "Enter the original training fields. Derived fields "
                "are calculated automatically. If the API does not "
                "provide category options, categorical fields remain "
                "editable text inputs."
            )

            features = {}

            # Defaults are taken from the screenshot you supplied.
            # They are editable and must match the categories used in training.
            categorical_defaults = {
                "gender": "M",
                "insurance_type": "Government",
                "diagnosis_code": "J18",
                "diagnosis_name": "Acute MI",
                "ward": "Cardiology",
                "physician_id": "DR0001",
                "discharge_disposition": "Home with Care",
                "visit_group": "Medium",
            }

            numeric_defaults = {
                "age": float(selected_patient.get("age") or 82.0),
                "length_of_stay": 12.0,
                "severity_score": 0.0,
                "total_charges": 0.0,
                "visit_number": 0.0,
                "frequent_visitor": 0.0,
            }

            temp_age = numeric_defaults["age"]
            temp_los = numeric_defaults["length_of_stay"]
            temp_severity = numeric_defaults["severity_score"]
            temp_charges = numeric_defaults["total_charges"]

            # Render the 14 directly entered fields in the exact
            # sequence used by the model.
            input_names = [
                name for name in FEATURE_ORDER
                if name not in DERIVED_FEATURES
            ]

            cols = st.columns(3)

            for i, name in enumerate(input_names):
                label = name.replace("_", " ").title()
                metadata = schema_features.get(name, {})
                feature_type = str(metadata.get("type", "")).lower()
                options = metadata.get("options") or []

                with cols[i % 3]:

                    if (
                        name in CATEGORICAL_FEATURES
                        or feature_type == "categorical"
                    ):
                        if options:
                            default_value = categorical_defaults.get(
                                name, options[0]
                            )
                            default_index = (
                                options.index(default_value)
                                if default_value in options
                                else 0
                            )

                            features[name] = st.selectbox(
                                label,
                                options,
                                index=default_index,
                                key=f"admission_{name}",
                            )
                        else:
                            features[name] = st.text_input(
                                label,
                                value=categorical_defaults.get(name, ""),
                                key=f"admission_{name}",
                                help=(
                                    "Enter a category exactly as it appears "
                                    "in the model's training data."
                                ),
                            )

                    else:
                        value = st.number_input(
                            label,
                            value=float(numeric_defaults.get(name, 0.0)),
                            step=1.0,
                            format="%.4f",
                            key=f"admission_{name}",
                        )
                        features[name] = float(value)

                        if name == "age":
                            temp_age = float(value)
                        elif name == "length_of_stay":
                            temp_los = float(value)
                        elif name == "severity_score":
                            temp_severity = float(value)
                        elif name == "total_charges":
                            temp_charges = float(value)

            # Derived values. These formulas and category boundaries
            # MUST match the definitions used when training the model.
            if temp_age <= 30:
                age_group = "0-30"
            elif temp_age <= 60:
                age_group = "31-60"
            elif temp_age <= 75:
                age_group = "61-75"
            else:
                age_group = "75+"

            severity_los_interaction = temp_severity * temp_los

            charges_per_day = (
                temp_charges / temp_los
                if temp_los > 0
                else 0.0
            )

            # Retains the zero-based month convention in the original app.
            admission_month = admitted_at.month - 1

            # Python weekday convention: Monday=0, Sunday=6.
            admission_dayofweek = admitted_at.weekday()

            st.markdown("---")
            st.markdown("### Automatically calculated features")

            c1, c2, c3 = st.columns(3)

            with c1:
                st.text_input(
                    "Age Group",
                    value=age_group,
                    disabled=True,
                )

            with c2:
                st.number_input(
                    "Severity Los Interaction",
                    value=float(severity_los_interaction),
                    disabled=True,
                    format="%.4f",
                )

            with c3:
                st.number_input(
                    "Charges Per Day",
                    value=float(charges_per_day),
                    disabled=True,
                    format="%.4f",
                )

            c1, c2 = st.columns(2)

            with c1:
                st.number_input(
                    "Admission Month",
                    value=float(admission_month),
                    disabled=True,
                    format="%.4f",
                )

            with c2:
                st.number_input(
                    "Admission Dayofweek",
                    value=float(admission_dayofweek),
                    disabled=True,
                    format="%.4f",
                )

            submit = st.form_submit_button(
                "Save admission & assess risk",
                type="primary",
                use_container_width=True,
            )

        if submit:
            try:
                # Stop empty categorical inputs before calling the API.
                empty_categories = [
                    name for name in CATEGORICAL_FEATURES
                    if name != "age_group"
                    and not str(features.get(name, "")).strip()
                ]

                if empty_categories:
                    raise ValueError(
                        "Please fill these categorical fields: "
                        + ", ".join(empty_categories)
                    )

                features["age_group"] = age_group
                features["severity_los_interaction"] = float(
                    severity_los_interaction
                )
                features["charges_per_day"] = float(charges_per_day)
                features["admission_month"] = float(admission_month)
                features["admission_dayofweek"] = float(
                    admission_dayofweek
                )

                # Ensure exact keys and exact order for the model.
                features = {
                    name: features[name]
                    for name in FEATURE_ORDER
                }

                assert list(features.keys()) == FEATURE_ORDER

                ward_value = (
                    assigned_ward.strip()
                    if isinstance(assigned_ward, str)
                    else assigned_ward
                ) or "Unassigned"

                payload = {
                    "patient_id": selected_patient["id"],
                    "ward": ward_value,
                    "admitted_at": datetime.combine(
                        admitted_at,
                        datetime.min.time(),
                    ).isoformat(),
                    "features": features,
                }

                result = api_request(
                    "POST",
                    "/admissions",
                    json=payload,
                )

                probability = float(result["risk_probability"])
                high_risk = bool(result["high_risk"])

                st.markdown("---")
                st.markdown("## Readmission Risk Assessment")

                col1, col2, col3 = st.columns(3)

                col1.metric(
                    "Readmission Probability",
                    f"{probability:.2%}",
                )
                col2.metric(
                    "Risk Category",
                    "High Risk" if high_risk else "Lower Risk",
                )
                col3.metric(
                    "Admission ID",
                    result["id"],
                )

                st.progress(
                    min(max(probability, 0.0), 1.0)
                )

                if high_risk:
                    st.warning(
                        f'High-risk flag created for admission '
                        f'{result["id"]} ({probability:.1%}). '
                        "A clinician should review this patient."
                    )
                else:
                    st.success(
                        f'Admission {result["id"]} saved. '
                        f'Model probability: {probability:.1%}.'
                    )

                with st.expander("View model prediction details"):
                    st.json(result.get("prediction", {}))

                with st.expander("View exact 19 submitted features"):
                    st.json(features)

                st.info(
                    "This is clinical decision-support information, "
                    "not a diagnosis. A qualified clinician must review "
                    "the patient's complete clinical record."
                )

            except Exception as error:
                show_error(error)


# =========================================================
# 4. RISK ALERTS
# =========================================================

elif page == "Risk Alerts":

    st.subheader("Clinician review queue")

    alerts = load("/alerts")

    if alerts:

        st.dataframe(
            pd.DataFrame([
                {
                    "Alert": a["id"],
                    "Admission": a["admission_id"],
                    "Patient reference": a["patient_ref"],
                    "Ward": a["ward"],
                    "Risk": f'{a["risk_probability"]:.1%}',
                    "Status": a["status"].replace(
                        "_", " "
                    ).title(),
                    "Assigned to": (
                        a["assigned_to"] or "Unassigned"
                    ),
                    "Action notes": (
                        a["action_notes"] or "—"
                    ),
                }
                for a in alerts
            ]),
            use_container_width=True,
            hide_index=True,
        )

        alert_options = {
            f'Alert {a["id"]} · {a["patient_ref"]} · '
            f'{a["risk_probability"]:.1%}': a
            for a in alerts
        }

        with st.form("alert-update"):

            selected_label = st.selectbox(
                "Select alert to update",
                list(alert_options),
            )

            selected_alert = alert_options[selected_label]

            c1, c2 = st.columns(2)

            status = c1.selectbox(
                "Review status",
                ["open", "in_review", "closed"],
                index=[
                    "open",
                    "in_review",
                    "closed",
                ].index(selected_alert["status"]),
            )

            assignee = c2.text_input(
                "Assigned clinician / team",
                value=selected_alert["assigned_to"] or "",
            )

            notes = st.text_area(
                "Review action / notes",
                value=selected_alert["action_notes"] or "",
            )

            schedule_follow_up = st.checkbox(
                "Schedule a follow-up with this review"
            )

            # Note: You can also apply the same 7-option dropdown here if desired
            follow_up_title = st.text_input(
                "Follow-up type",
                value="Post-discharge review",
            )

            follow_up_assignee = st.text_input(
                "Follow-up staff",
                value=assignee,
            )

            date_col, time_col = st.columns(2)

            follow_up_date = date_col.date_input(
                "Follow-up date",
                value=(datetime.now() + timedelta(days=7)).date(),
            )

            follow_up_time = time_col.time_input(
                "Follow-up time",
                value=datetime.strptime(
                    "09:00", "%H:%M"
                ).time(),
            )

            save = st.form_submit_button(
                "Save review update",
                type="primary",
            )

        if save:

            try:

                update_payload = {
                    "status": status,
                    "assigned_to": assignee or None,
                    "action_notes": notes or None,
                }

                if schedule_follow_up:

                    update_payload["follow_up"] = {
                        "title": follow_up_title,
                        "assigned_to": follow_up_assignee or None,
                        "scheduled_for": datetime.combine(
                            follow_up_date,
                            follow_up_time,
                        ).isoformat(),
                    }

                result = api_request(
                    "PATCH",
                    f'/alerts/{selected_alert["id"]}',
                    json=update_payload,
                )

                message = (
                    "Alert review updated and published "
                    "to WebSocket subscribers."
                )

                if result.get("follow_up"):
                    message += " Follow-up scheduled."

                st.success(message)
                st.rerun()

            except Exception as error:
                show_error(error)

    else:

        st.success("No risk alerts have been generated.")

    st.caption(
        "Alerts are model-generated flags, not diagnoses or "
        "autonomous care orders. The API publishes events at "
        "/ws/alerts; this dashboard refreshes its queue every 15 seconds."
    )


# =========================================================
# 5. FOLLOW-UP CARE
# =========================================================

elif page == "Follow-up Care":

    st.subheader("Personalized follow-up schedule")

    admissions = load("/admissions?limit=1000")
    followups = load("/follow-ups")

    if followups:

        st.dataframe(
            pd.DataFrame([
                {
                    "ID": f["id"],
                    "Patient reference": f["patient_ref"],
                    "Admission": f["admission_id"],
                    "Follow-up": f["title"],
                    "Assigned to": (
                        f["assigned_to"] or "Unassigned"
                    ),
                    "Scheduled": format_time(f["scheduled_for"]),
                    "Status": f["status"].title(),
                    "Notes": f["notes"] or "—",
                }
                for f in followups
            ]),
            use_container_width=True,
            hide_index=True,
        )

    else:
        st.info("No follow-up appointments scheduled.")

    if admissions:

        options = {
            f'Admission {a["id"]} · {a["patient_ref"]} · '
            f'{a["status"]}': a
            for a in admissions
        }

        with st.form(
            "follow-up-create",
            clear_on_submit=True,
        ):

            chosen = st.selectbox(
                "Admission",
                list(options),
            )

            # --- UPDATED: Follow-up Type Dropdown ---
            follow_up_type = st.selectbox(
                "Follow-up Type",
                [
                    "Phone Call",
                    "Hospital Visit",
                    "Video Consultation",
                    "Lab Test",
                    "Medication Review",
                    "Post-Discharge Check",
                    "Specialist Consultation",
                ],
            )

            assigned_to = st.text_input(
                "Assigned staff"
            )

            date_col, time_col = st.columns(2)

            scheduled_date = date_col.date_input(
                "Appointment date",
                value=(datetime.now() + timedelta(days=7)).date(),
            )

            scheduled_time = time_col.time_input(
                "Appointment time",
                value=datetime.strptime(
                    "09:00", "%H:%M"
                ).time(),
            )

            notes = st.text_area(
                "Care coordination notes"
            )

            create = st.form_submit_button(
                "Schedule follow-up",
                type="primary",
            )

        if create:

            try:

                # --- UPDATED: API Payload uses follow_up_type ---
                api_request(
                    "POST",
                    "/follow-ups",
                    json={
                        "admission_id": options[chosen]["id"],
                        "title": follow_up_type,
                        "assigned_to": assigned_to or None,
                        "scheduled_for": datetime.combine(
                            scheduled_date,
                            scheduled_time,
                        ).isoformat(),
                        "notes": notes or None,
                    },
                )

                st.success("Follow-up scheduled.")
                st.rerun()

            except Exception as error:
                show_error(error)

        pending = [
            f for f in followups
            if f["status"] == "pending"
        ]

        if pending:

            with st.form("follow-up-complete"):

                f_options = {
                    f'#{f["id"]} · {f["patient_ref"]} · '
                    f'{f["title"]}': f
                    for f in pending
                }

                chosen_followup = st.selectbox(
                    "Mark follow-up complete",
                    list(f_options),
                )

                complete = st.form_submit_button(
                    "Mark completed"
                )

            if complete:

                try:

                    api_request(
                        "PATCH",
                        f'/follow-ups/{f_options[chosen_followup]["id"]}',
                        json={"status": "completed"},
                    )

                    st.success("Follow-up marked complete.")
                    st.rerun()

                except Exception as error:
                    show_error(error)

    else:

        st.info(
            "Record an admission before scheduling follow-up care."
        )


# =========================================================
# 6. DISCHARGE PLANNING
# =========================================================

elif page == "Discharge Planning":

    st.subheader("Discharge readiness checklist")

    admissions = load("/admissions?limit=1000")
    tasks = load("/discharge-tasks")

    if tasks:

        st.dataframe(
            pd.DataFrame([
                {
                    "Task": t["id"],
                    "Admission": t["admission_id"],
                    "Patient reference": t["patient_ref"],
                    "Checklist item": t["title"],
                    "Assigned to": (
                        t["assigned_to"] or "Unassigned"
                    ),
                    "Due": format_time(t["due_at"]),
                    "Status": t["status"].title(),
                    "Notes": t["notes"] or "—",
                }
                for t in tasks
            ]),
            use_container_width=True,
            hide_index=True,
        )

    else:
        st.info("No discharge tasks are pending.")

    if admissions:

        options = {
            f'Admission {a["id"]} · {a["patient_ref"]} · '
            f'{a["status"]}': a
            for a in admissions
        }

        with st.form(
            "task-create",
            clear_on_submit=True,
        ):

            chosen = st.selectbox(
                "Admission for checklist item",
                list(options),
            )

            title = st.text_input(
                "Checklist item",
                placeholder="Medication reconciliation",
            )

            assignee = st.text_input(
                "Assigned staff"
            )

            notes = st.text_area(
                "Task notes"
            )

            create = st.form_submit_button(
                "Add checklist item",
                type="primary",
            )

        if create:

            try:

                api_request(
                    "POST",
                    "/discharge-tasks",
                    json={
                        "admission_id": options[chosen]["id"],
                        "title": title,
                        "assigned_to": assignee or None,
                        "notes": notes or None,
                    },
                )

                st.success("Discharge task added.")
                st.rerun()

            except Exception as error:
                show_error(error)

        pending = [
            t for t in tasks
            if t["status"] == "pending"
        ]

        if pending:

            task_options = {
                f'#{t["id"]} · {t["patient_ref"]} · '
                f'{t["title"]}': t
                for t in pending
            }

            with st.form("task-complete"):

                selected = st.selectbox(
                    "Complete checklist item",
                    list(task_options),
                )

                complete = st.form_submit_button(
                    "Mark completed"
                )

            if complete:

                try:

                    api_request(
                        "PATCH",
                        f'/discharge-tasks/{task_options[selected]["id"]}',
                        json={"status": "completed"},
                    )

                    st.success("Checklist item completed.")
                    st.rerun()

                except Exception as error:
                    show_error(error)

        active = [
            a for a in admissions
            if a["status"] == "active"
        ]

        if active:

            st.markdown(
                "##### Discharge an active admission"
            )

            discharge_options = {
                f'Admission {a["id"]} · {a["patient_ref"]} · '
                f'{a["ward"]}': a
                for a in active
            }

            with st.form("discharge-admission"):

                selection = st.selectbox(
                    "Active admission",
                    list(discharge_options),
                )

                discharge = st.form_submit_button(
                    "Record discharge"
                )

            if discharge:

                try:

                    api_request(
                        "POST",
                        f'/admissions/{discharge_options[selection]["id"]}/discharge',
                        json={},
                    )

                    st.success(
                        "Discharge recorded; the admission "
                        "no longer counts toward active occupancy."
                    )

                    st.rerun()

                except Exception as error:
                    show_error(error)

    else:

        st.info(
            "Record an admission before adding discharge tasks."
        )


# =========================================================
# 7. BEDS & WARDS
# =========================================================

elif page == "Beds & Wards":

    st.subheader("Ward and bed capacity")

    wards = load("/wards")

    if wards:

        columns = st.columns(
            min(len(wards), 4)
        )

        for index, ward in enumerate(wards):

            with columns[index % len(columns)]:

                metric(
                    ward["name"],
                    f'{ward["occupied"]} / {ward["capacity"]}',
                    "🛏️",
                )

                capacity = ward["capacity"]

                occupancy = (
                    ward["occupied"] / capacity
                    if capacity > 0
                    else 0
                )

                st.progress(
                    min(occupancy, 1.0)
                )

                st.caption(
                    f'{ward["available"]} available'
                )

        st.dataframe(
            pd.DataFrame(wards),
            use_container_width=True,
            hide_index=True,
        )

    else:

        st.info(
            "Create a ward and set its bed capacity. "
            "Occupancy is derived from active admissions "
            "assigned to that ward."
        )

    with st.form(
        "ward-create",
        clear_on_submit=True,
    ):

        c1, c2 = st.columns(2)

        name = c1.text_input("Ward name")

        capacity = c2.number_input(
            "Bed capacity",
            min_value=1,
            max_value=10000,
            value=20,
        )

        create = st.form_submit_button(
            "Add ward",
            type="primary",
        )

    if create:

        try:

            api_request(
                "POST",
                "/wards",
                json={
                    "name": name,
                    "capacity": int(capacity),
                },
            )

            st.success("Ward added.")
            st.rerun()

        except Exception as error:
            show_error(error)

    st.caption(
        "Capacity and occupancy are operational estimates "
        "managed in this app; they are not synchronized "
        "with a live bed-management system."
    )


# =========================================================
# 8. ANALYTICS
# =========================================================

elif page == "Analytics":

    stats = load("/analytics", {})
    admissions = load("/admissions?limit=2000")

    st.subheader(
        "Hospital operations & readmission risk"
    )

    columns = st.columns(4)

    analytics_cards = [
        ("Patients", "total_patients"),
        ("Admissions", "total_admissions"),
        ("Active", "active_admissions"),
        ("Mean model risk", "average_risk_probability"),
    ]

    for col, (label, key) in zip(
        columns,
        analytics_cards,
    ):

        with col:

            value = stats.get(key, 0)

            if key == "average_risk_probability":
                value = f"{value:.1%}"

            metric(label, value)

    # Risk distribution uses backend aggregate counts,
    # not a limited admissions sample.
    distribution = pd.DataFrame({
        "Risk group": [
            "High risk",
            "Lower risk",
        ],
        "Admissions": [
            stats.get("high_risk_admissions", 0),
            stats.get("lower_risk_admissions", 0),
        ],
    })

    distribution = distribution[
        distribution["Admissions"] > 0
    ]

    if not distribution.empty:

        left, right = st.columns(2)

        with left:

            fig = px.pie(
                distribution,
                names="Risk group",
                values="Admissions",
                hole=.58,
                color="Risk group",
                color_discrete_map={
                    "High risk": "#E35D6A",
                    "Lower risk": "#21A67A",
                },
            )

            fig.update_layout(
                title="Admission risk distribution",
                height=340,
                paper_bgcolor="white",
            )

            st.plotly_chart(
                fig,
                use_container_width=True,
            )

        with right:

            if admissions:

                df = pd.DataFrame(admissions)

                by_ward = (
                    df.groupby(
                        ["ward", "status"]
                    )
                    .size()
                    .reset_index(name="Admissions")
                )

                fig2 = px.bar(
                    by_ward,
                    x="ward",
                    y="Admissions",
                    color="status",
                    barmode="group",
                    title="Admissions by ward",
                    color_discrete_map={
                        "active": "#2563EB",
                        "discharged": "#A8B5C7",
                    },
                )

                fig2.update_layout(
                    height=340,
                    paper_bgcolor="white",
                    xaxis_title="Ward",
                )

                st.plotly_chart(
                    fig2,
                    use_container_width=True,
                )

    else:

        st.info(
            "No admission risk data is available yet."
        )

    # Admission register
    if admissions:

        st.subheader("Admission register")

        st.dataframe(
            pd.DataFrame([
                {
                    "Admission": a["id"],
                    "Patient reference": a["patient_ref"],
                    "Ward": a["ward"],
                    "Status": a["status"],
                    "Risk probability": a["risk_probability"],
                    "High risk": a["high_risk"],
                    "Admitted": format_time(a["admitted_at"]),
                }
                for a in admissions
            ]),
            use_container_width=True,
            hide_index=True,
        )

    else:

        st.info(
            "Analytics will populate as admissions are assessed."
        )

    st.caption(
        "The risk distribution uses aggregate database counts. "
        "The admission register and ward chart display up to "
        "2,000 admissions returned by the API."
    )




# ---------------------------------------------------------
# FOOTER
# ---------------------------------------------------------

st.markdown(
    """
    <div style='text-align:center;color:#8995A7;
    padding:24px 0 8px;font-size:12px'>
        MediPredict · Hospital Readmission Operations Prototype ·
        All model estimates require professional clinical review
    </div>
    """,
    unsafe_allow_html=True,
)