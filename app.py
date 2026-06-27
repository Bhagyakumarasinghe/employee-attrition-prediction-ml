from __future__ import annotations

import pickle
from pathlib import Path

import pandas as pd
import streamlit as st


ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "attrition_model.pkl"
SCALER_PATH = ROOT / "scaler.pkl"
COLUMNS_PATH = ROOT / "model_columns.pkl"

JOB_ROLES = ["Education", "Finance", "Healthcare", "Media", "Technology"]
WORK_LIFE_OPTIONS = {
    1: "Poor",
    2: "Fair",
    3: "Good",
    4: "Excellent",
}

SAMPLE_VALUES = {
    "age": 31,
    "monthly_income": 5400,
    "total_working_years": 10,
    "years_at_company": 4,
    "overtime": "No",
    "job_role": "Technology",
    "work_life_balance": 3,
}


st.set_page_config(page_title="HR Predictor", layout="wide")

st.markdown(
    """
    <style>
        .block-container {
            padding-top: 2rem;
            padding-bottom: 2rem;
        }
        .muted-text {
            color: #475569;
            font-size: 0.95rem;
            line-height: 1.5;
        }
        .probability {
            font-size: 2.6rem;
            font-weight: 800;
            line-height: 1;
            margin: 0.25rem 0 0.75rem 0;
            color: #0f172a;
        }
        .risk-track {
            width: 100%;
            height: 18px;
            border-radius: 999px;
            background: #e2e8f0;
            overflow: hidden;
            border: 1px solid rgba(15, 23, 42, 0.08);
            box-shadow: inset 0 1px 2px rgba(15, 23, 42, 0.08);
        }
        .risk-fill {
            height: 100%;
            border-radius: 999px;
            background: linear-gradient(90deg, #16a34a 0%, #84cc16 35%, #f59e0b 65%, #dc2626 100%);
        }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_artifacts() -> tuple[object, object, pd.Index]:
    with open(MODEL_PATH, "rb") as model_file:
        model = pickle.load(model_file)
    with open(SCALER_PATH, "rb") as scaler_file:
        scaler = pickle.load(scaler_file)
    with open(COLUMNS_PATH, "rb") as columns_file:
        columns = pickle.load(columns_file)
    return model, scaler, pd.Index(columns)


def ensure_session_defaults() -> None:
    for key, value in SAMPLE_VALUES.items():
        st.session_state.setdefault(key, value)


def fill_sample_values() -> None:
    for key, value in SAMPLE_VALUES.items():
        st.session_state[key] = value


def build_input_frame(
    age: int,
    monthly_income: int,
    total_working_years: int,
    years_at_company: int,
    overtime: str,
    job_role: str,
    work_life_balance: int,
    model_columns: pd.Index,
) -> pd.DataFrame:
    input_data = {column: 0 for column in model_columns}

    if "Age" in input_data:
        input_data["Age"] = age
    if "Monthly Income" in input_data:
        input_data["Monthly Income"] = monthly_income
    if "Years at Company" in input_data:
        input_data["Years at Company"] = years_at_company
    if "Total Working Years" in input_data:
        input_data["Total Working Years"] = total_working_years
    if "Company Tenure (In Months)" in input_data:
        input_data["Company Tenure (In Months)"] = years_at_company * 12
    if "Distance from Home" in input_data:
        input_data["Distance from Home"] = 10
    if "Number of Promotions" in input_data:
        input_data["Number of Promotions"] = max(total_working_years // 5, 0)

    if overtime == "Yes" and "Overtime_Yes" in input_data:
        input_data["Overtime_Yes"] = 1

    job_role_column = f"Job Role_{job_role}"
    if job_role_column in input_data:
        input_data[job_role_column] = 1

    work_life_label = WORK_LIFE_OPTIONS[work_life_balance]
    work_life_column = f"Work-Life Balance_{work_life_label}"
    if work_life_column in input_data:
        input_data[work_life_column] = 1

    frame = pd.DataFrame([input_data], columns=model_columns)
    return frame.reindex(columns=model_columns, fill_value=0)


def predict_attrition(
    model: object,
    scaler: object,
    model_columns: pd.Index,
    age: int,
    monthly_income: int,
    total_working_years: int,
    years_at_company: int,
    overtime: str,
    job_role: str,
    work_life_balance: int,
) -> tuple[bool, float]:
    input_frame = build_input_frame(
        age=age,
        monthly_income=monthly_income,
        total_working_years=total_working_years,
        years_at_company=years_at_company,
        overtime=overtime,
        job_role=job_role,
        work_life_balance=work_life_balance,
        model_columns=model_columns,
    )
    scaled_input = scaler.transform(input_frame)
    prediction = model.predict(scaled_input)[0]
    probability_values = model.predict_proba(scaled_input)[0]

    if hasattr(model, "classes_") and 1 in list(model.classes_):
        leave_index = list(model.classes_).index(1)
        leave_probability = float(probability_values[leave_index])
    else:
        leave_probability = float(probability_values[-1])

    is_leave = bool(int(prediction) == 1)
    return is_leave, leave_probability


def render_risk_bar(probability: float) -> None:
    width_percent = max(0.0, min(probability * 100, 100.0))
    st.markdown(
        f"""
        <div class="risk-track" aria-label="Attrition risk level">
            <div class="risk-fill" style="width: {width_percent:.1f}%;"></div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def main() -> None:
    model, scaler, model_columns = load_artifacts()
    ensure_session_defaults()

    st.markdown("# 🚀 Employee Attrition Prediction System")
    st.markdown(
        """
        <p class="muted-text">
            Enter a few employee factors to estimate attrition risk with the trained model.
            The interface keeps the form focused, fast, and easy to use.
        </p>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("## Main Factors")

    left_column, right_column = st.columns(2)

    with left_column:
        age = st.number_input("Age", min_value=18, max_value=80, step=1, key="age")
        monthly_income = st.number_input(
            "Monthly Income",
            min_value=0,
            max_value=100000,
            step=100,
            key="monthly_income",
        )
        total_working_years = st.number_input(
            "Total Working Years",
            min_value=0,
            max_value=60,
            step=1,
            key="total_working_years",
        )
        years_at_company = st.number_input(
            "Years At Company",
            min_value=0,
            max_value=60,
            step=1,
            key="years_at_company",
        )

    with right_column:
        overtime = st.selectbox("Overtime", ["No", "Yes"], key="overtime")
        job_role = st.selectbox("Job Role", JOB_ROLES, key="job_role")
        work_life_balance = st.selectbox(
            "Work-Life Balance",
            options=list(WORK_LIFE_OPTIONS.keys()),
            format_func=lambda value: f"{value} - {WORK_LIFE_OPTIONS[value]}",
            key="work_life_balance",
        )

    st.caption("Work-Life Balance is mapped to the model as 1 = Poor, 2 = Fair, 3 = Good, 4 = Excellent.")

    button_left, button_right = st.columns([1, 1])
    with button_left:
        fill_clicked = st.button("Fill Sample", use_container_width=True)
    with button_right:
        predict_clicked = st.button("Predict Risk", type="primary", use_container_width=True)

    if fill_clicked:
        fill_sample_values()
        st.rerun()

    st.divider()

    st.markdown("## Prediction Result")

    if predict_clicked:
        is_leave, leave_probability = predict_attrition(
            model=model,
            scaler=scaler,
            model_columns=model_columns,
            age=int(st.session_state.age),
            monthly_income=int(st.session_state.monthly_income),
            total_working_years=int(st.session_state.total_working_years),
            years_at_company=int(st.session_state.years_at_company),
            overtime=str(st.session_state.overtime),
            job_role=str(st.session_state.job_role),
            work_life_balance=int(st.session_state.work_life_balance),
        )

        if is_leave:
            st.error("**Likely to leave**")
        else:
            st.success("**Likely to stay**")

        st.markdown(
            f"<div class='probability'>Attrition Probability: {leave_probability * 100:.1f}%</div>",
            unsafe_allow_html=True,
        )
        render_risk_bar(leave_probability)
    else:
        st.info("Select the inputs above and click Predict Risk to see the attrition estimate.")


if __name__ == "__main__":
    main()