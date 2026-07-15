import json
import pickle

import numpy as np
import pandas as pd
import streamlit as st

# --------------------------------------------------------------------------
# Page config
# --------------------------------------------------------------------------
st.set_page_config(page_title="Student Placement Predictor", page_icon="🎓", layout="centered")

# --------------------------------------------------------------------------
# Load model + metadata (cached so it only loads once)
# --------------------------------------------------------------------------
@st.cache_resource
def load_artifacts():
    with open("model/model.pkl", "rb") as f:
        model = pickle.load(f)
    with open("model/meta.json", "r") as f:
        meta = json.load(f)
    return model, meta


model, meta = load_artifacts()
categories = meta["categories"]

st.title("🎓 Student Placement Prediction System")
st.write(
    "Predict whether a student is likely to be **Placed** or **Not Placed**, "
    "based on academics, skills, and profile details. "
    "Model: tuned Random Forest (Accuracy "
    f"{meta['test_accuracy']*100:.1f}%, F1 {meta['test_f1']:.2f}, ROC-AUC {meta['test_roc_auc']:.2f})."
)

st.divider()

# --------------------------------------------------------------------------
# Input form
# --------------------------------------------------------------------------
with st.form("placement_form"):
    st.subheader("Student Profile")

    col1, col2 = st.columns(2)
    with col1:
        gender = st.selectbox("Gender", categories["Gender"])
        age = st.number_input("Age", min_value=18, max_value=30, value=22)
        city = st.selectbox("City", categories["City"])
        college_category = st.selectbox("College Category", categories["College_Category"])
        branch = st.selectbox("Branch", categories["Branch"])
        internship = st.selectbox("Internship Experience", categories["Internship"])
    with col2:
        ssc = st.slider("SSC Percentage", 40.0, 100.0, 75.0)
        hsc = st.slider("HSC Percentage", 40.0, 100.0, 75.0)
        cgpa = st.slider("CGPA (out of 10)", 4.0, 10.0, 7.5)
        backlogs = st.number_input("Active Backlogs", min_value=0, max_value=10, value=0)
        attendance = st.slider("Attendance Percentage", 40, 100, 85)

    st.subheader("Skills & Activities")
    col3, col4 = st.columns(2)
    with col3:
        hackathons = st.number_input("Hackathons Participated", min_value=0, max_value=15, value=2)
        mini_projects = st.number_input("Mini Projects Completed", min_value=0, max_value=15, value=4)
        certifications = st.number_input("Certifications", min_value=0, max_value=20, value=4)
        english_fluency = st.slider("English Fluency Score", 0, 100, 70)
    with col4:
        aptitude = st.slider("Aptitude Score", 0, 100, 65)
        coding = st.slider("Coding Score", 0, 100, 65)
        communication = st.slider("Communication Score", 0, 100, 65)
        technical = st.slider("Technical Score", 0, 100, 65)

    expected_salary = st.slider("Expected Salary (LPA)", 3.0, 20.0, 8.0)

    submitted = st.form_submit_button("🔮 Predict Placement", use_container_width=True)

# --------------------------------------------------------------------------
# Prediction
# --------------------------------------------------------------------------
if submitted:
    academic_avg = (ssc + hsc + cgpa * 10) / 3
    overall_skill_score = np.mean([aptitude, coding, communication, technical])
    activity_count = hackathons + mini_projects + certifications

    input_df = pd.DataFrame([{
        "Gender": gender,
        "Age": age,
        "City": city,
        "College_Category": college_category,
        "Branch": branch,
        "SSC_Percentage": ssc,
        "HSC_Percentage": hsc,
        "CGPA": cgpa,
        "Active_Backlogs": backlogs,
        "Attendance_Percentage": attendance,
        "Internship": internship,
        "Hackathons": hackathons,
        "Mini_Projects": mini_projects,
        "Certifications": certifications,
        "Aptitude_Score": aptitude,
        "Coding_Score": coding,
        "Communication_Score": communication,
        "Technical_Score": technical,
        "English_Fluency": english_fluency,
        "Expected_Salary_LPA": expected_salary,
        "Academic_Avg": academic_avg,
        "Overall_Skill_Score": overall_skill_score,
        "Activity_Count": activity_count,
    }])

    prediction = model.predict(input_df)[0]
    probability = model.predict_proba(input_df)[0][1]

    st.divider()
    st.subheader("Prediction Result")

    if prediction == 1:
        st.success(f"✅ **Likely to be PLACED** — probability: {probability*100:.1f}%")
    else:
        st.error(f"❌ **Likely NOT to be Placed** — probability of placement: {probability*100:.1f}%")

    st.progress(min(max(probability, 0.0), 1.0))
    st.caption(
        "This probability score reflects the model's confidence based on the profile "
        "entered above. It is a data-driven estimate, not a guarantee."
    )

    with st.expander("See input summary"):
        st.dataframe(input_df.T.rename(columns={0: "Value"}))

st.divider()
st.caption(
    "Student Placement Prediction System · Built with scikit-learn & Streamlit · "
    "Model trained on 10,000 student records."
)
