
import streamlit as st
import pandas as pd
import joblib

# --------------------------------
# 1. Page Configuration
# --------------------------------

st.set_page_config(
    page_title="Titanic ML Dashboard",
    page_icon="🚢",
    layout="wide"
)

# --------------------------------
# 2. Custom CSS
# --------------------------------

st.markdown("""
<style>
.main {
    background-color: #f7f9fc;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
}

.hero {
    padding: 25px;
    border-radius: 15px;
    background: linear-gradient(120deg, #102a43, #246b91);
    color: white;
    margin-bottom: 25px;
}

.hero h1 {
    color: white;
    margin-bottom: 8px;
}

.hero p {
    color: #e6f1f7;
    font-size: 16px;
}

div[data-testid="stMetric"] {
    background-color: white;
    border: 1px solid #e1e8ef;
    padding: 18px;
    border-radius: 12px;
}

</style>
""", unsafe_allow_html=True)

# --------------------------------
# 3. Load Trained Model
# --------------------------------

@st.cache_resource
def load_model():
    return joblib.load("titanic_survival_model.pkl")

try:
    model = load_model()
except Exception as e:
    st.error("Unable to load the trained model.")
    st.code(str(e))
    st.stop()

# --------------------------------
# 4. Sidebar
# --------------------------------

st.sidebar.title("🚢 Titanic ML")
st.sidebar.caption("Machine Learning Dashboard")

page = st.sidebar.radio(
    "Navigation",
    ["Prediction", "About Project"]
)

st.sidebar.divider()

st.sidebar.info(
    "This application predicts passenger "
    "survival using a trained Machine Learning model."
)

# --------------------------------
# 5. Prediction Page
# --------------------------------

if page == "Prediction":

    st.markdown("""
    <div class="hero">
        <h1>🚢 Titanic Survival Prediction</h1>
        <p>Predict passenger survival using Machine Learning.</p>
    </div>
    """, unsafe_allow_html=True)

    st.subheader("Enter Passenger Details")

    with st.form("passenger_form"):

        col1, col2 = st.columns(2)

        with col1:
            st.markdown("#### Personal Information")

            pclass = st.selectbox(
                "Passenger Class",
                [1, 2, 3]
            )

            sex = st.selectbox(
                "Gender",
                ["male", "female"]
            )

            age = st.number_input(
                "Age",
                min_value=0.0,
                max_value=100.0,
                value=25.0
            )

            title = st.selectbox(
                "Passenger Title",
                ["Mr", "Mrs", "Miss", "Master", "Rare"]
            )

        with col2:
            st.markdown("#### Travel Information")

            fare = st.number_input(
                "Ticket Fare",
                min_value=0.0,
                max_value=600.0,
                value=30.0
            )

            sibsp = st.number_input(
                "Siblings / Spouses",
                min_value=0,
                max_value=10,
                value=0
            )

            parch = st.number_input(
                "Parents / Children",
                min_value=0,
                max_value=10,
                value=0
            )

            embarked = st.selectbox(
                "Port of Embarkation",
                ["S", "C", "Q"]
            )

        family_size = sibsp + parch + 1
        is_alone = int(family_size == 1)

        submitted = st.form_submit_button(
            "🚀 Predict Survival",
            type="primary",
            use_container_width=True
        )

    # --------------------------------
    # 6. Prediction
    # --------------------------------

    if submitted:

        input_data = pd.DataFrame([{
            "Pclass": pclass,
            "Sex": sex,
            "Age": age,
            "SibSp": sibsp,
            "Parch": parch,
            "Fare": fare,
            "Embarked": embarked,
            "FamilySize": family_size,
            "IsAlone": is_alone,
            "Title": title
        }])

        prediction = model.predict(input_data)[0]

        probabilities = model.predict_proba(input_data)[0]

        # Find probability corresponding to class 1
        class_index = list(model.classes_).index(1)
        survival_probability = probabilities[class_index]

        non_survival_probability = 1 - survival_probability

        st.divider()
        st.subheader("📊 Prediction Results")

        if prediction == 1:

            st.success("🎉 Passenger is predicted to survive!")

        else:

            st.error("Passenger is predicted not to survive.")

        # --------------------------------
        # 7. Result Metrics
        # --------------------------------

        metric1, metric2, metric3 = st.columns(3)

        with metric1:
            st.metric(
                "Survival Probability",
                f"{survival_probability * 100:.2f}%"
            )

        with metric2:
            st.metric(
                "Non-Survival Probability",
                f"{non_survival_probability * 100:.2f}%"
            )

        with metric3:
            st.metric(
                "Family Size",
                family_size
            )

        # --------------------------------
        # 8. Probability Visualization
        # --------------------------------

        st.subheader("Survival Probability Analysis")

        probability_data = pd.DataFrame({
            "Outcome": ["Survive", "Not Survive"],
            "Probability (%)": [
                survival_probability * 100,
                non_survival_probability * 100
            ]
        }).set_index("Outcome")

        st.bar_chart(
            probability_data,
            x_label="Outcome",
            y_label="Probability (%)"
        )

        # --------------------------------
        # 9. Passenger Summary
        # --------------------------------

        st.subheader("👤 Passenger Summary")

        st.dataframe(
            input_data,
            width="stretch"
        )

        st.caption(
            "Note: This is a machine learning prediction, "
            "not a guarantee of the actual historical outcome."
        )

    else:

        st.info(
            "Enter passenger details and click Predict Survival "
            "to view the prediction."
        )

# --------------------------------
# 10. About Project Page
# --------------------------------

elif page == "About Project":

    st.title("📚 About This Project")

    st.write(
        "Titanic Survival Prediction is a Machine Learning "
        "classification project that predicts whether a passenger "
        "would survive based on passenger information."
    )

    st.subheader("Technology Stack")

    tech1, tech2, tech3 = st.columns(3)

    tech1.metric("Language", "Python")
    tech2.metric("ML Library", "Scikit-learn")
    tech3.metric("Frontend", "Streamlit")

    st.subheader("Machine Learning Features")

    st.markdown("""
    - Passenger Class (Pclass)
    - Gender (Sex)
    - Age
    - Ticket Fare
    - Siblings / Spouses (SibSp)
    - Parents / Children (Parch)
    - Port of Embarkation
    - Family Size
    - Is Alone
    - Passenger Title
    """)

    st.subheader("Project Workflow")

    st.markdown("""
    1. Data Collection
    2. Data Cleaning
    3. Exploratory Data Analysis
    4. Feature Engineering
    5. Model Training
    6. Model Evaluation
    7. Model Deployment using Streamlit
    """)

    st.info(
        "This project demonstrates a complete "
        "Machine Learning prediction workflow."
    )
