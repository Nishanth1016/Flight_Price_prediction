
import streamlit as st
import pandas as pd
import joblib
from datetime import date, time

# =====================================
# PAGE CONFIG
# =====================================

st.set_page_config(
    page_title="SKYFARE AI",
    page_icon="✈️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# =====================================
# THEME
# =====================================

st.markdown("""
<style>
.stApp {
    background-color: #081525;
    color: #F1F5F9;
}

[data-testid="stSidebar"] {
    background-color: #10243B;
}

h1, h2, h3 {
    color: #60C8FF;
}

p, label, .stMarkdown {
    color: #E2E8F0;
}

div[data-testid="stMetric"] {
    background-color: #142B49;
    border: 1px solid #285477;
    border-radius: 12px;
    padding: 15px;
}

.stButton button {
    background-color: #087EBD;
    color: white;
    border-radius: 10px;
    border: none;
    min-height: 42px;
}

.stButton button:hover {
    background-color: #06A6E8;
    color: white;
}

div[data-testid="stForm"] {
    background-color: #10243B;
    border: 1px solid #285477;
    border-radius: 15px;
    padding: 20px;
}

</style>
""", unsafe_allow_html=True)

# =====================================
# LOAD MODEL
# =====================================

MODEL_PATH = "flight_price_best_model.joblib"

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

try:
    model = load_model()
    model_loaded = True
    model_error = None

except Exception as e:
    model = None
    model_loaded = False
    model_error = str(e)

# =====================================
# SESSION STATE
# =====================================

if "history" not in st.session_state:
    st.session_state.history = []

if "last_prediction" not in st.session_state:
    st.session_state.last_prediction = None

# =====================================
# FEATURES
# =====================================

FEATURES = [
    "Airline",
    "Source",
    "Destination",
    "Journey_Day",
    "Journey_Month",
    "Journey_Weekday",
    "Departure_Hour",
    "Departure_Minute",
    "Arrival_Hour",
    "Arrival_Minute",
    "Duration_Minutes",
    "Total_Stops_Num"
]

AIRLINES = [
    "IndiGo",
    "Air India",
    "Jet Airways",
    "SpiceJet",
    "Multiple carriers",
    "GoAir",
    "Vistara",
    "Air Asia",
    "Vistara Premium economy",
    "Jet Airways Business",
    "Multiple carriers Premium economy",
    "Trujet"
]

SOURCES = [
    "Banglore",
    "Delhi",
    "Kolkata",
    "Mumbai",
    "Chennai"
]

DESTINATIONS = [
    "New Delhi",
    "Banglore",
    "Cochin",
    "Delhi",
    "Hyderabad",
    "Kolkata"
]

STOP_OPTIONS = {
    "Non-stop": 0,
    "1 Stop": 1,
    "2 Stops": 2,
    "3 Stops": 3,
    "4 Stops": 4
}

# =====================================
# HEADER
# =====================================

def show_header():

    st.title("✈️ SKYFARE AI")

    st.subheader("Flight Price Prediction System")

    st.caption("Smart Travel • Intelligent Prediction • Better Planning")

    st.divider()


# =====================================
# SIDEBAR
# =====================================

with st.sidebar:

    st.title("✈️ SKYFARE AI")

    st.caption("Your Smart Travel Assistant")

    st.divider()

    page = st.radio(
        "MAIN MENU",
        [
            "Dashboard",
            "Flight Prediction",
            "Analytics",
            "Model Information",
            "About Project"
        ]
    )

    st.divider()

    if model_loaded:
        st.success("Model Online")
    else:
        st.error("Model Offline")

    st.caption("Powered by Machine Learning")

# =====================================
# DASHBOARD
# =====================================

if page == "Dashboard":

    show_header()

    st.title("Welcome to SKYFARE AI")

    st.write(
        "Predict flight ticket prices using your trained "
        "Machine Learning model."
    )

    st.divider()

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Selected Model", "XGBoost")

    c2.metric("R² Score", "84.15%")

    c3.metric("MAE", "₹1,153")

    c4.metric("RMSE", "₹1,819")

    st.divider()

    st.subheader("Explore Our Features")

    a, b, c = st.columns(3)

    with a:
        with st.container(border=True):
            st.subheader("✈️ Flight Prediction")
            st.write("Estimate flight fares using your model.")

    with b:
        with st.container(border=True):
            st.subheader("📊 Analytics")
            st.write("View your prediction history and charts.")

    with c:
        with st.container(border=True):
            st.subheader("🧠 AI Model")
            st.write("Understand the machine learning algorithm.")

    if not model_loaded:
        st.error("Model could not be loaded.")
        st.code(model_error)

    st.info("Select Flight Prediction from the sidebar to begin.")

# =====================================
# FLIGHT PREDICTION
# =====================================

elif page == "Flight Prediction":

    show_header()

    st.title("✈️ Flight Search")

    st.write("Enter your journey details below.")

    if not model_loaded:

        st.error("Model could not be loaded.")

        st.code(model_error)

        st.stop()

    with st.form("flight_form"):

        st.subheader("Journey Information")

        col1, col2 = st.columns(2)

        with col1:

            airline = st.selectbox(
                "Select Airline",
                AIRLINES
            )

            source = st.selectbox(
                "Departure City",
                SOURCES
            )

            journey_date = st.date_input(
                "Journey Date",
                value=date(2019, 6, 15),
                min_value=date(2019, 1, 1),
                max_value=date(2019, 12, 31)
            )

            departure_time = st.time_input(
                "Departure Time",
                value=time(9, 0)
            )

        with col2:

            destination = st.selectbox(
                "Arrival City",
                DESTINATIONS
            )

            stops_label = st.selectbox(
                "Number of Stops",
                list(STOP_OPTIONS.keys())
            )

            arrival_time = st.time_input(
                "Arrival Time",
                value=time(12, 0)
            )

            duration_minutes = st.slider(
                "Flight Duration (Minutes)",
                30,
                1500,
                180,
                step=15
            )

        st.divider()

        submitted = st.form_submit_button(
            "✈️ Predict Flight Price",
            use_container_width=True
        )

    if submitted:

        if source == destination:

            st.error("Source and destination cannot be the same.")

        else:

            row = {
                "Airline": airline,
                "Source": source,
                "Destination": destination,
                "Journey_Day": journey_date.day,
                "Journey_Month": journey_date.month,
                "Journey_Weekday": journey_date.weekday(),
                "Departure_Hour": departure_time.hour,
                "Departure_Minute": departure_time.minute,
                "Arrival_Hour": arrival_time.hour,
                "Arrival_Minute": arrival_time.minute,
                "Duration_Minutes": duration_minutes,
                "Total_Stops_Num": STOP_OPTIONS[stops_label]
            }

            input_data = pd.DataFrame(
                [row],
                columns=FEATURES
            )

            try:

                with st.spinner("Calculating estimated flight fare..."):

                    prediction = float(
                        model.predict(input_data)[0]
                    )

                result = {
                    "price": prediction,
                    "airline": airline,
                    "source": source,
                    "destination": destination,
                    "date": str(journey_date),
                    "stops": stops_label,
                    "duration": duration_minutes
                }

                st.session_state.last_prediction = result

                st.session_state.history.append({
                    "Date": str(journey_date),
                    "Airline": airline,
                    "Source": source,
                    "Destination": destination,
                    "Predicted Price": round(prediction, 2)
                })

            except Exception as e:

                st.error("Prediction failed.")

                st.exception(e)

    # RESULT

    result = st.session_state.last_prediction

    if result is not None:

        st.divider()

        st.subheader("🎯 Prediction Result")

        with st.container(border=True):

            st.caption("ESTIMATED FLIGHT FARE")

            st.title(f"₹ {result['price']:,.0f}")

            st.success("Prediction generated successfully.")

            st.divider()

            c1, c2, c3, c4 = st.columns(4)

            c1.metric("Airline", result["airline"])

            c2.metric("From", result["source"])

            c3.metric("To", result["destination"])

            c4.metric("Stops", result["stops"])

            st.write(
                f"**Journey Date:** {result['date']}"
            )

            st.write(
                f"**Duration:** {result['duration']} minutes"
            )

        st.info(
            "This is a model-generated estimate based on historical "
            "data, not a live airline fare or booking quote."
        )

# =====================================
# ANALYTICS
# =====================================

elif page == "Analytics":

    show_header()

    st.title("📊 Prediction Analytics")

    history = st.session_state.history

    if not history:

        st.info("No prediction history available yet.")

    else:

        df = pd.DataFrame(history)

        c1, c2, c3, c4 = st.columns(4)

        c1.metric("Total Predictions", len(df))

        c2.metric(
            "Average Fare",
            f"₹{df['Predicted Price'].mean():,.0f}"
        )

        c3.metric(
            "Minimum Fare",
            f"₹{df['Predicted Price'].min():,.0f}"
        )

        c4.metric(
            "Maximum Fare",
            f"₹{df['Predicted Price'].max():,.0f}"
        )

        st.divider()

        st.subheader("Flight Price Trend")

        chart_df = df.reset_index()

        chart_df = chart_df.rename(
            columns={"index": "Prediction Number"}
        )

        st.line_chart(
            chart_df,
            x="Prediction Number",
            y="Predicted Price"
        )

        st.subheader("Prediction Records")

        st.dataframe(
            df,
            use_container_width=True,
            hide_index=True
        )

        csv = df.to_csv(index=False).encode("utf-8")

        st.download_button(
            "Download History CSV",
            data=csv,
            file_name="flight_history.csv",
            mime="text/csv"
        )

        if st.button("Clear History"):

            st.session_state.history = []

            st.session_state.last_prediction = None

            st.rerun()

# =====================================
# MODEL INFORMATION
# =====================================

elif page == "Model Information":

    show_header()

    st.title("🧠 Model Information")

    with st.container(border=True):

        st.subheader("XGBoost Regressor")

        st.write(
            "XGBoost is a supervised machine learning algorithm "
            "used for regression and prediction tasks."
        )

    st.subheader("Evaluation Metrics")

    c1, c2, c3 = st.columns(3)

    c1.metric("R² Score", "84.15%")

    c2.metric("MAE", "₹1,153.29")

    c3.metric("RMSE", "₹1,818.67")

    st.divider()

    st.subheader("Algorithms Compared")

    algorithms = [
        "Linear Regression",
        "Decision Tree Regressor",
        "Random Forest Regressor",
        "Extra Trees Regressor",
        "Gradient Boosting Regressor",
        "XGBoost Regressor"
    ]

    for algorithm in algorithms:

        if algorithm == "XGBoost Regressor":
            st.success("🏆 " + algorithm + " - Selected Model")
        else:
            st.write("• " + algorithm)

    st.caption(
        "Check these evaluation values against your actual model notebook."
    )

# =====================================
# ABOUT PROJECT
# =====================================

elif page == "About Project":

    show_header()

    st.title("ℹ️ About SKYFARE AI")

    with st.container(border=True):

        st.subheader("Project Overview")

        st.write(
            "SKYFARE AI is a Flight Price Prediction application "
            "developed using Machine Learning."
        )

        st.write(
            "It uses airline and journey information to estimate "
            "flight ticket prices with a trained model."
        )

    st.subheader("Technologies Used")

    tech1, tech2 = st.columns(2)

    with tech1:
        st.write("🐍 Python")
        st.write("📊 Pandas")
        st.write("🤖 XGBoost")

    with tech2:
        st.write("🧠 Scikit-learn")
        st.write("🌐 Streamlit")
        st.write("💾 Joblib")

    st.divider()

    st.subheader("Project Objective")

    st.write(
        "To build a machine learning application that estimates "
        "flight ticket prices from historical flight information."
    )

# =====================================
# FOOTER
# =====================================

st.divider()

st.markdown(
    """
    <h3 style="text-align: center;">
        ✈️ SKYFARE AI
    </h3>
    """,
    unsafe_allow_html=True
)

st.markdown(
    """
    <p style="text-align: center; color: #9CA3AF; font-size: 14px;">
        Flight Price Prediction | Powered by Machine Learning
    </p>
    """,
    unsafe_allow_html=True
)
st.markdown(
    """
    <p style="text-align: center; color: #9CA3AF; font-size: 13px;">
        © 2026 | Smart Travel
    </p>
    """,
    unsafe_allow_html=True
)
