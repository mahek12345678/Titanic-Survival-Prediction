import streamlit as st
import joblib
import pandas as pd

# Page settings must come before other Streamlit commands
st.set_page_config(
    page_title="Titanic Survival Prediction",
    layout="centered"
)

# Load trained model
try:
    model = joblib.load("model.pkl")
except FileNotFoundError:
    st.error("model.pkl not is in the folder.")
    st.stop()


# -------------------- CSS --------------------

st.markdown(
    """
    <style>
        .stApp {
            background: linear-gradient(135deg, #0f172a, #1e293b);
        }

        .main-title {
            text-align: center;
            font-size: 46px;
            font-weight: 800;
            margin-bottom: 5px;
        }

        .subtitle {
            text-align: center;
            font-size: 18px;
            color: #cbd5e1;
            margin-bottom: 30px;
        }

        div.stButton > button {
            width: 100%;
            height: 50px;
            border-radius: 10px;
            font-size: 17px;
            font-weight: 700;
            background: linear-gradient(90deg, #38bdf8, #6366f1);
            color: white;
            border: none;
        }

        div.stButton > button:hover {
            border: none;
            transform: scale(1.01);
        }

        .result-success {
            padding: 20px;
            margin-top: 20px;
            text-align: center;
            border-radius: 12px;
            background-color: rgba(34, 197, 94, 0.15);
            border: 1px solid rgba(34, 197, 94, 0.6);
            font-size: 21px;
            font-weight: 700;
        }

        .result-danger {
            padding: 20px;
            margin-top: 20px;
            text-align: center;
            border-radius: 12px;
            background-color: rgba(239, 68, 68, 0.15);
            border: 1px solid rgba(239, 68, 68, 0.6);
            font-size: 21px;
            font-weight: 700;
        }

        .footer {
            text-align: center;
            color: #94a3b8;
            margin-top: 35px;
            font-size: 14px;
        }
    </style>
    """,
    unsafe_allow_html=True
)


# -------------------- Header --------------------

st.markdown(
    '<div class="main-title">Titanic Survival Prediction</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'Enter the passenger details to predict their survival probability'
    '</div>',
    unsafe_allow_html=True
)


# -------------------- Input Form --------------------

with st.form("passenger_form"):

    st.subheader(" Passenger Details")

    col1, col2 = st.columns(2)

    with col1:
        pclass = st.selectbox(
            "Passenger Class",
            options=[1, 2, 3],
            help="1 = First class, 2 = Second class, 3 = Third class"
        )

        gender = st.selectbox(
            "Gender",
            options=["Male", "Female"]
        )

        age = st.number_input(
            "Age",
            min_value=0,
            max_value=100,
            value=25
        )

        fare = st.number_input(
            "Ticket Fare",
            min_value=0.0,
            value=32.0,
            step=1.0
        )

    with col2:
        sibsp = st.number_input(
            "Siblings / Spouse Aboard",
            min_value=0,
            max_value=10,
            value=0
        )

        parch = st.number_input(
            "Parents / Children Aboard",
            min_value=0,
            max_value=10,
            value=0
        )

        embarked_name = st.selectbox(
            "Port of Embarkation",
            options=[
                "Southampton",
                "Cherbourg",
                "Queenstown"
            ]
        )

        st.write("")
        st.info(
            "Travelling alone is calculated automatically "
            "from family details."
        )

    predict_button = st.form_submit_button(" Predict Survival")


# -------------------- Prediction --------------------

if predict_button:

    # Same encoding used by LabelEncoder in the notebook:
    # Female = 0, Male = 1
    sex_encoded = 1 if gender == "Male" else 0

    # Same encoding used in the notebook:
    # Cherbourg = 0, Queenstown = 1, Southampton = 2
    embarked_mapping = {
        "Cherbourg": 0,
        "Queenstown": 1,
        "Southampton": 2
    }

    embarked_encoded = embarked_mapping[embarked_name]

    # alone = 1 when passenger has no sibling, spouse,
    # parent or child aboard
    alone = 1 if sibsp == 0 and parch == 0 else 0

    # Column names and order must match the training data
    input_data = pd.DataFrame(
        {
            "pclass": [pclass],
            "sex": [sex_encoded],
            "age": [age],
            "sibsp": [sibsp],
            "parch": [parch],
            "fare": [fare],
            "embarked": [embarked_encoded],
            "alone": [alone]
        }
    )

    try:
        prediction = model.predict(input_data)[0]

        if hasattr(model, "predict_proba"):
            survival_probability = model.predict_proba(input_data)[0][1]
        else:
            survival_probability = None

        if prediction == 1:
            st.markdown(
                '<div class="result-success">'
                '✅ The passenger is likely to survive'
                '</div>',
                unsafe_allow_html=True
            )
        else:
            st.markdown(
                '<div class="result-danger">'
                '❌ The passenger is unlikely to survive'
                '</div>',
                unsafe_allow_html=True
            )

        if survival_probability is not None:
            st.metric(
                label="Predicted survival probability",
                value=f"{survival_probability * 100:.1f}%"
            )

        with st.expander("View encoded model input"):
            st.dataframe(input_data, use_container_width=True)

    except ValueError as error:
        st.error(f"Prediction error: {error}")


# -------------------- Footer --------------------

st.markdown(
    '<div class="footer">'
    'Built with Python, Scikit-learn and Streamlit'
    '</div>',
    unsafe_allow_html=True
)