import streamlit as st
import pandas as pd
import numpy as np
import joblib
from pathlib import Path

# ============================================================
# 1. PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Karachi Traffic Risk Intelligence",
    page_icon="🚦",
    layout="wide",
    initial_sidebar_state="expanded"
)

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "Final_Random_Forest_Output" / "final_random_forest_model.joblib"


# ============================================================
# 2. CUSTOM STYLING
# ============================================================

st.markdown(
    """
    <style>
    .stApp {
        background: linear-gradient(135deg, #101827 0%, #172C3D 55%, #173B43 100%);
        color: #F5F8FC;
    }

    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #101D30, #1C3045);
    }

    [data-testid="stHeader"] {
        background: rgba(0, 0, 0, 0);
    }

    h1, h2, h3, h4 {
        color: #F5F8FC !important;
    }

    p, label {
        color: #D6E2EC;
    }

    .hero {
        background: linear-gradient(110deg, #183C51, #225C65, #373B69);
        padding: 30px;
        border-radius: 20px;
        border: 1px solid #397889;
        margin-bottom: 24px;
    }

    .hero-title {
        font-size: 32px;
        font-weight: 800;
        color: #FFFFFF;
        margin-bottom: 8px;
    }

    .hero-subtitle {
        color: #D4E9EF;
        font-size: 15px;
    }

    .metric-card {
        background: linear-gradient(140deg, #203E53, #263A58);
        padding: 18px;
        border-radius: 15px;
        border: 1px solid #42647B;
        min-height: 105px;
    }

    .metric-label {
        color: #B8D0DF;
        font-size: 12px;
        letter-spacing: 0.5px;
    }

    .metric-value {
        font-size: 27px;
        font-weight: 800;
        margin-top: 7px;
    }

    .low-result, .medium-result, .high-result {
        padding: 25px;
        border-radius: 18px;
        text-align: center;
        margin: 8px 0 18px 0;
    }

    .low-result {
        background: linear-gradient(120deg, #164B43, #1D6A58);
        border: 1px solid #42C99C;
    }

    .medium-result {
        background: linear-gradient(120deg, #59451C, #79602A);
        border: 1px solid #F5C45D;
    }

    .high-result {
        background: linear-gradient(120deg, #642E3B, #873C4C);
        border: 1px solid #FF7D8A;
    }

    .result-label {
        color: #FFFFFF;
        font-size: 30px;
        font-weight: 900;
    }

    .result-description {
        color: #F5E8E8;
        font-size: 14px;
        margin-top: 5px;
    }

    div.stButton > button, div.stFormSubmitButton > button {
        background: linear-gradient(100deg, #16BFB1, #4389E8, #8D65DC);
        color: white;
        font-weight: 800;
        border: none;
        border-radius: 12px;
        min-height: 48px;
    }

    div.stButton > button:hover, div.stFormSubmitButton > button:hover {
        border: 1px solid #70E7DA;
        color: white;
    }

    [data-testid="stMetric"] {
        background: #20394D;
        border: 1px solid #3B5D73;
        padding: 13px;
        border-radius: 12px;
    }

    [data-testid="stMetricValue"] {
        color: #49DCCB;
    }

    hr {
        border-color: #426075;
    }

    .footer {
        text-align: center;
        color: #A9BECC;
        font-size: 12px;
        padding: 18px;
    }
    </style>
    """,
    unsafe_allow_html=True
)


# ============================================================
# 3. LOAD THE SAVED MODEL
# ============================================================

@st.cache_resource
def load_model(model_path):
    return joblib.load(model_path)


if not MODEL_PATH.exists():
    st.error(f"Model file not found: {MODEL_PATH}")
    st.stop()

try:
    model = load_model(MODEL_PATH)
except Exception as exc:
    st.error(f"Unable to load the saved model: {exc}")
    st.stop()

if not hasattr(model, "named_steps") or "classifier" not in model.named_steps:
    st.error("The saved model does not have the expected preprocessing/classifier pipeline.")
    st.stop()

classifier = model.named_steps["classifier"]
model_classes = [str(c) for c in classifier.classes_]


# ============================================================
# 4. INPUT OPTIONS AND AREA MAP COORDINATES
# ============================================================
# IMPORTANT:
# These choices must match the unique values in the training
# Excel file. Check the dataset before the final demonstration.

AREAS = [
    "Gulshan",
    "Clifton",
    "DHA",
    "Saddar",
    "Korangi",
    "Malir",
    "North Nazimabad",
    "Nazimabad",
    "PECHS",
    "Lyari",
    "Sohrab Goth",
    "Karimabad",
    "NIPA Road"
]

ROAD_TYPES = [
    "Highway",
    "Industrial Road",
    "Intersection",
    "Main Road",
    "Narrow Road",
    "Service Road"
]

ROAD_CONDITIONS = [
    "Normal",
    "Congested",
    "Heavy Traffic",
    "Construction"
]

WEATHER_TYPES = ["Dry", "Rainy"]

# Approximate area-centre coordinates for map display only.
# These are not exact road coordinates or navigation routes.
AREA_COORDINATES = {
    "Gulshan": (24.9260, 67.0920),
    "Clifton": (24.8138, 67.0300),
    "DHA": (24.7950, 67.0610),
    "Saddar": (24.8580, 67.0210),
    "Korangi": (24.8300, 67.1290),
    "Malir": (24.8930, 67.1970),
    "North Nazimabad": (24.9440, 67.0390),
    "Nazimabad": (24.9070, 67.0320),
    "PECHS": (24.8660, 67.0640),
    "Lyari": (24.8740, 66.9990),
    "Sohrab Goth": (24.9860, 67.0660),
    "Karimabad": (24.9180, 67.0630),
    "NIPA Road": (24.9260, 67.1130)
}

RISK_ORDER = ["Low", "Medium", "High"]
RISK_WEIGHTS = {"Low": 0, "Medium": 1, "High": 2}
RISK_COLOURS = {
    "Low": "#48D6A0",
    "Medium": "#F5C45D",
    "High": "#FF7889"
}


# ============================================================
# 5. HELPER FUNCTIONS
# ============================================================

def create_model_input(
    area,
    road_type,
    road_condition,
    weather,
    vehicle_count,
    lanes,
    traffic_signal,
    hour
):
    hour_sin = np.sin(2 * np.pi * hour / 24)
    hour_cos = np.cos(2 * np.pi * hour / 24)

    # Keep the exact feature names expected by the saved pipeline.
    return pd.DataFrame([{
        "Vehicle Count": float(vehicle_count),
        "Road Type": road_type,
        "Road Condition": road_condition,
        "Area": area,
        "Number of Lanes": float(lanes),
        "Traffic Signal": int(traffic_signal),
        "ML Weather": weather,
        "Hour Sin": hour_sin,
        "Hour Cos": hour_cos
    }])


def get_scores(input_df):
    probabilities = model.predict_proba(input_df)[0]
    return {
        str(category): float(score)
        for category, score in zip(model_classes, probabilities)
    }


def weighted_risk_score(scores):
    return sum(
        scores.get(category, 0.0) * RISK_WEIGHTS[category]
        for category in RISK_ORDER
    )


def display_risk_result(prediction):
    if prediction == "Low":
        css_class = "low-result"
        description = "The model classified the supplied conditions in the Low Risk category."
        icon = "🟢"
    elif prediction == "Medium":
        css_class = "medium-result"
        description = "The model classified the supplied conditions in the Medium Risk category."
        icon = "🟡"
    else:
        css_class = "high-result"
        description = "The model classified the supplied conditions in the High Risk category."
        icon = "🔴"

    st.markdown(
        f"""
        <div class="{css_class}">
            <div class="result-label">{icon} {prediction.upper()} RISK</div>
            <div class="result-description">{description}</div>
        </div>
        """,
        unsafe_allow_html=True
    )


# ============================================================
# 6. HERO HEADER
# ============================================================

st.markdown(
    """
    <div class="hero">
        <div class="hero-title">🚦 Karachi Traffic Risk Intelligence</div>
        <div class="hero-subtitle">
            Machine Learning-Based Traffic Accident Risk Prediction
            and Area Comparison System
        </div>
    </div>
    """,
    unsafe_allow_html=True
)


# ============================================================
# 7. DASHBOARD PERFORMANCE CARDS
# ============================================================

st.markdown("### 📊 Model Performance Overview")

metric_columns = st.columns(4)
metric_cards = [
    ("MODEL ACCURACY", "68.67%", "#48DCCB"),
    ("MACRO F1 SCORE", "63.87%", "#B69AFF"),
    ("MACRO RECALL", "69.44%", "#FF9C82"),
    ("MODEL TREES", "300", "#F5C45D")
]

for column, (label, value, colour) in zip(metric_columns, metric_cards):
    with column:
        st.markdown(
            f"""
            <div class="metric-card">
                <div class="metric-label">{label}</div>
                <div class="metric-value" style="color:{colour}">{value}</div>
            </div>
            """,
            unsafe_allow_html=True
        )

st.write("")


# ============================================================
# 8. SIDEBAR MODEL INFORMATION
# ============================================================

with st.sidebar:
    st.markdown("## 🧠 Model Details")
    st.success("Random Forest Classifier")

    st.write("**Estimators:** 300")
    st.write("**Class weights:** Balanced")
    st.write("**Training data:** Original dataset")
    st.write("**Training samples:** 1,200")
    st.write("**Testing samples:** 300")
    st.write("**Input features:** 9")

    # Performance metrics are already shown in the main dashboard cards.
    st.divider()
    st.markdown("### 🎨 Risk Categories")
    st.markdown("🟢 **Low Risk**")
    st.markdown("🟡 **Medium Risk**")
    st.markdown("🔴 **High Risk**")

    st.divider()
    st.caption(
        "Academic research prototype. Model scores are not "
        "calibrated real-world accident probabilities."
    )


# ============================================================
# 9. TRAFFIC INPUT FORM
# ============================================================

st.markdown("## 🚘 Traffic Risk Assessment")
st.write("Enter the road and traffic conditions to generate a risk prediction.")

with st.form("traffic_prediction_form"):
    st.markdown("### 📍 Location and Road Information")

    col1, col2, col3 = st.columns(3)

    with col1:
        area = st.selectbox("Karachi Area", AREAS)

    with col2:
        road_type = st.selectbox("Road Type", ROAD_TYPES)

    with col3:
        road_condition = st.selectbox("Road Condition", ROAD_CONDITIONS)

    st.divider()
    st.markdown("### 🚦 Traffic and Environmental Conditions")

    col1, col2, col3 = st.columns(3)

    with col1:
        vehicle_count = st.number_input(
            "Vehicle Count",
            min_value=0,
            max_value=10000,
            value=500,
            step=10
        )

    with col2:
        lanes = st.number_input(
            "Number of Lanes",
            min_value=1,
            max_value=12,
            value=4,
            step=1
        )

    with col3:
        weather = st.selectbox("Weather", WEATHER_TYPES)

    col1, col2 = st.columns(2)

    with col1:
        traffic_signal_choice = st.selectbox("Traffic Signal", ["Yes", "No"])

    with col2:
        hour = st.slider(
            "Time of Day",
            min_value=0,
            max_value=23,
            value=18,
            format="%d:00"
        )

    st.write("")
    submitted = st.form_submit_button(
        "🔍 ANALYZE TRAFFIC RISK",
        use_container_width=True
    )


# ============================================================
# 10. PREDICTION RESULTS
# ============================================================

if submitted:
    traffic_signal = 1 if traffic_signal_choice == "Yes" else 0

    input_df = create_model_input(
        area=area,
        road_type=road_type,
        road_condition=road_condition,
        weather=weather,
        vehicle_count=vehicle_count,
        lanes=lanes,
        traffic_signal=traffic_signal,
        hour=hour
    )

    try:
        prediction = str(model.predict(input_df)[0])
        scores = get_scores(input_df)
        selected_weighted_score = weighted_risk_score(scores)

        st.divider()
        st.markdown("## 🎯 Prediction Results")
        display_risk_result(prediction)

        st.markdown("### 📋 Assessment Summary")
        summary_columns = st.columns(4)
        summary_columns[0].metric("Selected Area", area)
        summary_columns[1].metric("Vehicle Count", vehicle_count)
        summary_columns[2].metric("Time", f"{hour:02d}:00")
        summary_columns[3].metric("Weather", weather)

        st.caption(
            f"Road: {road_type}  |  Condition: {road_condition}  |  "
            f"Lanes: {lanes}  |  Traffic Signal: {traffic_signal_choice}"
        )

        st.divider()
        st.markdown("### 📊 Risk Category Scores")
        st.caption(
            "These are model output scores, not calibrated real-world "
            "accident probabilities."
        )

        score_columns = st.columns(3)
        for column, category in zip(score_columns, RISK_ORDER):
            score = scores.get(category, 0.0)
            with column:
                st.markdown(
                    f"""
                    <div class="metric-card">
                        <div class="metric-label">{category.upper()} RISK</div>
                        <div class="metric-value" style="color:{RISK_COLOURS[category]}">
                            {score * 100:.2f}%
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True
                )
                st.progress(score)

        chart_df = pd.DataFrame({
            "Risk Category": RISK_ORDER,
            "Model Score (%)": [
                scores.get(category, 0.0) * 100 for category in RISK_ORDER
            ]
        }).set_index("Risk Category")

        st.bar_chart(chart_df)

        # ====================================================
        # 11. LOWER HIGH-RISK-SCORE AREA SUGGESTIONS
        # ====================================================

        if prediction == "High":
            st.divider()
            st.markdown("## 🗺️ Areas with Lower High-Risk Scores")

            selected_high_score = scores.get("High", 0.0) * 100

            st.warning(
                f"The selected area ({area}) has a model High-risk score "
                f"of {selected_high_score:.2f}%. The areas below have lower "
                "High-risk scores when the same other inputs are used."
            )

            alternative_results = []

            for alternative_area in AREAS:
                if alternative_area == area:
                    continue

                alternative_input = create_model_input(
                    area=alternative_area,
                    road_type=road_type,
                    road_condition=road_condition,
                    weather=weather,
                    vehicle_count=vehicle_count,
                    lanes=lanes,
                    traffic_signal=traffic_signal,
                    hour=hour
                )

                alternative_scores = get_scores(alternative_input)
                alternative_high_score = (
                    alternative_scores.get("High", 0.0) * 100
                )

                if alternative_high_score < selected_high_score:
                    alternative_results.append({
                        "Area": alternative_area,
                        "High-risk score (%)": alternative_high_score,
                        "Lower than selected area (percentage points)": (
                            selected_high_score - alternative_high_score
                        )
                    })

            lower_high_score_areas = pd.DataFrame(alternative_results)

            if not lower_high_score_areas.empty:
                lower_high_score_areas = lower_high_score_areas.sort_values(
                    "High-risk score (%)",
                    ascending=True
                ).reset_index(drop=True)

                st.success(
                    f"{len(lower_high_score_areas)} areas have lower "
                    "model-estimated High-risk scores than the selected area."
                )

                st.markdown("### Suggested areas to compare")

                st.dataframe(
                    lower_high_score_areas.round(2),
                    use_container_width=True,
                    hide_index=True
                )

                st.markdown("### 📍 Karachi Area Map")
                st.caption(
                    "The markers show approximate area centres for the "
                    "suggested areas. They are not road routes."
                )

                map_records = []
                for _, result in lower_high_score_areas.iterrows():
                    coordinates = AREA_COORDINATES.get(result["Area"])
                    if coordinates:
                        map_records.append({
                            "latitude": coordinates[0],
                            "longitude": coordinates[1]
                        })

                if map_records:
                    map_df = pd.DataFrame(map_records)
                    st.map(
                        map_df,
                        latitude="latitude",
                        longitude="longitude",
                        size=100
                    )
            else:
                st.info(
                    "The model did not find another area with a lower "
                    "High-risk score for these input conditions."
                )

            st.caption(
                "These are area-level suggestions based on model scores, "
                "not verified safer routes, live traffic information, or "
                "turn-by-turn navigation. A lower model score does not "
                "guarantee lower real-world accident risk."
            )

        else:
            st.info(
                "Area suggestions based on lower High-risk scores will "
                "appear here when the selected area receives a High Risk prediction."
            )


    except Exception as exc:
        st.error(f"Prediction failed: {exc}")
        st.exception(exc)


# ============================================================
# 12. FOOTER
# ============================================================

st.divider()
st.markdown(
    """
    <div class="footer">
        🚦 Karachi Traffic Risk Intelligence<br>
        Random Forest Machine Learning Model<br>
        Academic Research Prototype | Karachi, Pakistan
    </div>
    """,
    unsafe_allow_html=True
)
