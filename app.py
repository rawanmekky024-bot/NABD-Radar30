import streamlit as st
import pandas as pd
import numpy as np
import joblib
import sklearn.compose._column_transformer as _sk_ct

# Compatibility: the saved model was trained with scikit-learn 1.6.1, which
# stored an internal helper class (_RemainderColsList) that newer scikit-learn
# versions removed. Redefining it here lets the model load on any version.
if not hasattr(_sk_ct, "_RemainderColsList"):
    class _RemainderColsList(list):
        pass
    _sk_ct._RemainderColsList = _RemainderColsList
import os

st.set_page_config(
    page_title="Radar30 | 30-Day Hospital Readmission Risk",
    page_icon="",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Styling (NABD Dark Theme Palette)
st.markdown("""
<style>
    .main-header {
        font-size: 2.1rem;
        font-weight: 700;
        color: #EAF5FF;
        margin-bottom: 0.2rem;
    }
    .brand-nabd {
        color: #F90507;
        font-weight: 800;
        letter-spacing: 0.5px;
    }
    .brand-radar {
        color: #27D3FF;
        font-weight: 700;
    }
    .sub-header {
        font-size: 1.05rem;
        color: #68C7F0;
        margin-bottom: 1.2rem;
    }
    .disclaimer-box {
        background-color: rgba(249, 5, 7, 0.12);
        border-left: 5px solid #F90507;
        padding: 0.85rem 1.1rem;
        border-radius: 6px;
        margin-bottom: 1.5rem;
        color: #EAF5FF;
        font-size: 0.95rem;
    }
    .result-card-high {
        background-color: rgba(249, 5, 7, 0.14);
        border: 1px solid rgba(249, 5, 7, 0.35);
        border-left: 6px solid #F90507;
        padding: 1.3rem;
        border-radius: 8px;
        color: #EAF5FF;
        margin-top: 1rem;
    }
    .result-card-low {
        background-color: rgba(22, 137, 179, 0.16);
        border: 1px solid rgba(54, 171, 223, 0.35);
        border-left: 6px solid #27D3FF;
        padding: 1.3rem;
        border-radius: 8px;
        color: #EAF5FF;
        margin-top: 1rem;
    }
    div.stButton > button[kind="primary"] {
        background: linear-gradient(90deg, #01427D 0%, #0B62A5 55%, #1689B3 100%);
        color: #FFFFFF;
        border: 1px solid #36ABDF;
        font-weight: 600;
        transition: all 0.2s ease;
    }
    div.stButton > button[kind="primary"]:hover {
        background: linear-gradient(90deg, #0B62A5 0%, #1689B3 55%, #36ABDF 100%);
        color: #FFFFFF;
        border-color: #27D3FF;
    }
    .stProgress > div > div > div > div {
        background: linear-gradient(90deg, #1689B3 0%, #36ABDF 60%, #27D3FF 100%);
    }
    [data-testid="stMetricValue"] {
        color: #27D3FF;
    }
    [data-testid="stMetricLabel"] {
        color: #68C7F0;
    }
</style>
""", unsafe_allow_html=True)

# Helper function to load model artifact
@st.cache_resource
def load_saved_model():
    possible_paths = [
        os.path.join(os.path.dirname(__file__), "readmission_model.pkl"),
        os.path.join(os.path.dirname(__file__), "..", "models", "readmission_model.pkl"),
        os.path.join("NABD_Readmission_Project", "models", "readmission_model.pkl"),
        os.path.join("models", "readmission_model.pkl"),
        "readmission_model.pkl"
    ]
    for p in possible_paths:
        if os.path.exists(p):
            return joblib.load(p)
    return None

model_bundle = load_saved_model()

# Header Section
st.markdown('<div class="main-header"><span class="brand-nabd">NABD</span> | <span class="brand-radar">Radar30</span>: 30-Day Hospital Readmission Risk</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-header">Prototype for Identifying Diabetic Patients at Risk of 30-Day Hospital Readmission</div>', unsafe_allow_html=True)
st.markdown('<div class="disclaimer-box"><b>Academic prototype - graduation project.</b> For education and demonstration only. Not a medical device, not for clinical use, and not medical advice. Do not enter real patient data; the preset profiles are synthetic demo cases.</div>', unsafe_allow_html=True)


if model_bundle is None:
    st.error("Error: Model file `readmission_model.pkl` could not be located. Please ensure model training has executed.")
    st.stop()

pipeline = model_bundle.get("pipeline")
selected_threshold = float(model_bundle.get("threshold", 0.55))
model_name = model_bundle.get("model_name", "XGBoost Classifier")
metrics = model_bundle.get("metrics", {})

# Sidebar: Model Details & Presets
with st.sidebar:
    st.title("Model Configuration")
    st.markdown(f"**Model:** `{model_name}`")
    st.markdown(f"**Operating Threshold:** `{selected_threshold*100:.0f}%`")
    
    st.markdown("---")
    st.subheader("Sample Clinical Profiles")
    preset = st.radio(
        "Load preset profile:",
        ["Custom Input", "Higher Risk Profile (Prior Admissions, Unstable Insulin)", "Lower Risk Profile (Elective, Discharged Home)"],
        index=0
    )

# Assign defaults based on preset
if preset == "Higher Risk Profile (Prior Admissions, Unstable Insulin)":
    default_age = "[70-80)"
    default_gender = "Female"
    default_race = "Caucasian"
    default_time = 7
    default_lab = 58
    default_proc = 2
    default_meds = 22
    default_diag_num = 9
    default_outpatient = 1
    default_emergency = 2
    default_inpatient = 3
    default_adm_type = "Emergency"
    default_adm_source = "Emergency Room"
    default_discharge = "Nursing/rehab facility"
    default_payer = "MC"
    default_specialty = "InternalMedicine"
    default_d1 = "Circulatory"
    default_d2 = "Diabetes"
    default_d3 = "Respiratory"
    default_insulin = "Up"
    default_a1c = ">8"
    default_glu = "None"
    default_med_change = "Yes"
    default_on_diab = "Yes"
    default_num_meds_taken = 3
    default_num_meds_chg = 2
elif preset == "Lower Risk Profile (Elective, Discharged Home)":
    default_age = "[40-50)"
    default_gender = "Male"
    default_race = "Caucasian"
    default_time = 2
    default_lab = 32
    default_proc = 0
    default_meds = 8
    default_diag_num = 4
    default_outpatient = 0
    default_emergency = 0
    default_inpatient = 0
    default_adm_type = "Elective"
    default_adm_source = "Physician Referral"
    default_discharge = "Home"
    default_payer = "BC"
    default_specialty = "Unknown"
    default_d1 = "Diabetes"
    default_d2 = "Other"
    default_d3 = "Other"
    default_insulin = "No"
    default_a1c = "Norm"
    default_glu = "None"
    default_med_change = "No"
    default_on_diab = "Yes"
    default_num_meds_taken = 1
    default_num_meds_chg = 0
else:
    default_age = "[60-70)"
    default_gender = "Female"
    default_race = "Caucasian"
    default_time = 4
    default_lab = 43
    default_proc = 1
    default_meds = 15
    default_diag_num = 7
    default_outpatient = 0
    default_emergency = 0
    default_inpatient = 1
    default_adm_type = "Emergency"
    default_adm_source = "Emergency Room"
    default_discharge = "Home"
    default_payer = "MC"
    default_specialty = "InternalMedicine"
    default_d1 = "Circulatory"
    default_d2 = "Diabetes"
    default_d3 = "Other"
    default_insulin = "Steady"
    default_a1c = "None"
    default_glu = "None"
    default_med_change = "No"
    default_on_diab = "Yes"
    default_num_meds_taken = 2
    default_num_meds_chg = 0

st.subheader("Patient Clinical Inputs")

tab1, tab2, tab3 = st.tabs([" Demographics & Admission", " Hospital Stay & Diagnoses", " Medications & Prior Healthcare History"])

with tab1:
    col1, col2, col3 = st.columns(3)
    with col1:
        age_options = ['[0-10)', '[10-20)', '[20-30)', '[30-40)', '[40-50)', '[50-60)', '[60-70)', '[70-80)', '[80-90)', '[90-100)']
        age = st.selectbox("Age Bracket", age_options, index=age_options.index(default_age))
        gender = st.selectbox("Gender", ["Female", "Male"], index=["Female", "Male"].index(default_gender))
        race = st.selectbox("Race", ["Caucasian", "AfricanAmerican", "Hispanic", "Asian", "Other", "Unknown"], index=["Caucasian", "AfricanAmerican", "Hispanic", "Asian", "Other", "Unknown"].index(default_race))
    with col2:
        adm_types = ["Emergency", "Urgent", "Elective", "Newborn", "Trauma Center", "Unknown"]
        admission_type = st.selectbox("Admission Type", adm_types, index=adm_types.index(default_adm_type) if default_adm_type in adm_types else 0)
        adm_sources = ["Emergency Room", "Physician Referral", "Clinic Referral", "Transfer from a hospital", "Transfer from another health care facility", "Unknown", "Other"]
        admission_source = st.selectbox("Admission Source", adm_sources, index=adm_sources.index(default_adm_source) if default_adm_source in adm_sources else 0)
    with col3:
        discharge_groups_list = ["Home", "Home health", "Nursing/rehab facility", "Other hospital/institution", "Left AMA", "Other/Unknown"]
        discharge_group = st.selectbox("Discharge Destination Group", discharge_groups_list, index=discharge_groups_list.index(default_discharge) if default_discharge in discharge_groups_list else 0)
        payer_code = st.selectbox("Payer / Insurance Code", ["MC", "MD", "HM", "UN", "BC", "SP", "CP", "SI", "DM", "CM", "PO", "WC", "Unknown"], index=0 if default_payer not in ["MC", "MD", "HM", "UN", "BC", "SP", "CP", "SI", "DM", "CM", "PO", "WC", "Unknown"] else ["MC", "MD", "HM", "UN", "BC", "SP", "CP", "SI", "DM", "CM", "PO", "WC", "Unknown"].index(default_payer))
        st.caption("Payer codes as recorded in the source dataset (MC = Medicaid, MD = Medicare, SP = Self-Pay).")
        specialties = ["InternalMedicine", "Emergency/Trauma", "Family/GeneralPractice", "Cardiology", "Surgery-General", "Nephrology", "Orthopedics", "Unknown", "Other"]
        spec_fmt = lambda s: s.replace("InternalMedicine", "Internal Medicine").replace("Family/GeneralPractice", "Family / General Practice").replace("Emergency/Trauma", "Emergency / Trauma").replace("Surgery-General", "Surgery - General")
        medical_specialty = st.selectbox("Attending Physician Specialty", specialties, index=specialties.index(default_specialty) if default_specialty in specialties else 0, format_func=spec_fmt)

with tab2:
    col4, col5 = st.columns(2)
    with col4:
        time_in_hospital = st.slider("Time in Hospital (Days)", 1, 14, default_time)
        num_lab_procedures = st.number_input("Number of Lab Procedures", 1, 132, default_lab)
        num_procedures = st.number_input("Number of Non-Lab Procedures", 0, 6, default_proc)
        num_medications = st.number_input("Number of Medications Administered", 1, 81, default_meds)
        number_diagnoses = st.number_input("Number of Recorded Diagnoses", 1, 16, default_diag_num)
    with col5:
        diag_categories = ["Circulatory", "Diabetes", "Respiratory", "Digestive", "Injury", "Genitourinary", "Musculoskeletal", "Neoplasms", "Other", "Unknown"]
        diag_1_group = st.selectbox("Primary Diagnosis Group", diag_categories, index=diag_categories.index(default_d1) if default_d1 in diag_categories else 0)
        diag_2_group = st.selectbox("Secondary Diagnosis Group", diag_categories, index=diag_categories.index(default_d2) if default_d2 in diag_categories else 0)
        diag_3_group = st.selectbox("Additional Diagnosis Group", diag_categories, index=diag_categories.index(default_d3) if default_d3 in diag_categories else 0)

with tab3:
    col6, col7 = st.columns(2)
    with col6:
        st.markdown("**Prior Healthcare Utilization (Past Year)**")
        number_outpatient = st.number_input("Prior Outpatient Visits", 0, 40, default_outpatient)
        number_emergency = st.number_input("Prior Emergency Visits", 0, 40, default_emergency)
        number_inpatient = st.number_input("Prior Inpatient Admissions", 0, 40, default_inpatient)
    with col7:
        st.markdown("**Diabetes Medications & Lab Tests**")
        insulin = st.selectbox("Insulin Status", ["No", "Steady", "Up", "Down"], index=["No", "Steady", "Up", "Down"].index(default_insulin))
        a1c_result = st.selectbox("HbA1c Test Result", ["None", "Norm", ">7", ">8"], index=["None", "Norm", ">7", ">8"].index(default_a1c))
        max_glu_serum = st.selectbox("Glucose Serum Test Result", ["None", "Norm", ">200", ">300"], index=["None", "Norm", ">200", ">300"].index(default_glu))
        med_change_yn = st.selectbox("Was Any Diabetes Medication Changed?", ["No", "Yes"], index=["No", "Yes"].index(default_med_change))
        on_diabetes_med_yn = st.selectbox("Is Patient Prescribed Diabetes Medication?", ["No", "Yes"], index=["No", "Yes"].index(default_on_diab))
        meds_taken_count = st.slider("Total Diabetes Meds Taken", 0, 6, default_num_meds_taken)
        meds_changed_count = st.slider("Total Diabetes Meds Changed", 0, 4, default_num_meds_chg)

# Map input fields to model feature schema
age_map = {'[0-10)': 5, '[10-20)': 15, '[20-30)': 25, '[30-40)': 35, '[40-50)': 45,
           '[50-60)': 55, '[60-70)': 65, '[70-80)': 75, '[80-90)': 85, '[90-100)': 95}
age_mid = age_map.get(age, 65)

number_outpatient_cap = min(number_outpatient, 3)
number_emergency_cap = min(number_emergency, 3)
number_inpatient_cap = min(number_inpatient, 3)
prior_visits_total = number_outpatient + number_emergency + number_inpatient
prior_visits_cap = min(prior_visits_total, 5)

med_change = 1 if med_change_yn == "Yes" else 0
on_diabetes_med = 1 if on_diabetes_med_yn == "Yes" else 0
insulin_changed = 1 if insulin in ['Up', 'Down'] else 0
a1c_tested = 1 if a1c_result != "None" else 0
glu_tested = 1 if max_glu_serum != "None" else 0

# Construct patient DataFrame matching exact training feature names
input_dict = {
    'age_mid': age_mid,
    'time_in_hospital': time_in_hospital,
    'num_lab_procedures': num_lab_procedures,
    'num_procedures': num_procedures,
    'num_medications': num_medications,
    'number_diagnoses': number_diagnoses,
    'number_outpatient_cap': number_outpatient_cap,
    'number_emergency_cap': number_emergency_cap,
    'number_inpatient_cap': number_inpatient_cap,
    'prior_visits_cap': prior_visits_cap,
    'meds_taken_count': meds_taken_count,
    'meds_changed_count': meds_changed_count,
    'med_change': med_change,
    'on_diabetes_med': on_diabetes_med,
    'insulin_changed': insulin_changed,
    'a1c_tested': a1c_tested,
    'glu_tested': glu_tested,
    'race': race,
    'gender': gender,
    'admission_type': admission_type,
    'admission_source': admission_source,
    'discharge_group': discharge_group,
    'payer_code': payer_code,
    'medical_specialty': medical_specialty,
    'diag_1_group': diag_1_group,
    'diag_2_group': diag_2_group,
    'diag_3_group': diag_3_group,
    'insulin': insulin,
    'A1Cresult': a1c_result,
    'max_glu_serum': max_glu_serum
}

input_df = pd.DataFrame([input_dict])

st.markdown("---")

col_btn, _ = st.columns([2, 3])
with col_btn:
    predict_clicked = st.button(" Predict 30-Day Readmission Risk", use_container_width=True, type="primary")

if predict_clicked:
    probs = pipeline.predict_proba(input_df)[0]
    readmit_prob = float(probs[1])
    is_high_risk = readmit_prob >= selected_threshold

    st.markdown("### Predicted 30-Day Readmission Risk")
    
    col_res1, col_res2 = st.columns([2, 1])
    
    with col_res1:
        if is_high_risk:
            st.markdown(f"""
            <div class="result-card-high">
                <p style="font-size: 1.25rem; font-weight: bold; color: #FF6B6D; margin-bottom: 0.3rem;">
                    Predicted probability: {readmit_prob*100:.1f}%
                </p>
                <p style="font-size: 1.4rem; font-weight: bold; color: #EAF5FF; margin-bottom: 0.5rem;">
                    Prediction:<br>Higher risk of 30-day readmission
                </p>
                <p style="font-size: 0.95rem; color: #EAF5FF; margin-bottom: 0;">
                    <em>Illustrative care pathway (demo only):</em> Flag for transition-of-care follow-up (early follow-up visit, medication reconciliation, home support).
                </p>
            </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown(f"""
            <div class="result-card-low">
                <p style="font-size: 1.25rem; font-weight: bold; color: #27D3FF; margin-bottom: 0.3rem;">
                    Predicted probability: {readmit_prob*100:.1f}%
                </p>
                <p style="font-size: 1.4rem; font-weight: bold; color: #EAF5FF; margin-bottom: 0.5rem;">
                    Prediction:<br>Lower risk of 30-day readmission
                </p>
                <p style="font-size: 0.95rem; color: #EAF5FF; margin-bottom: 0;">
                    <em>Illustrative care pathway (demo only):</em> Standard discharge with routine diabetes self-management education.
                </p>
            </div>
            """, unsafe_allow_html=True)


    with col_res2:
        st.markdown("**Risk Score Meter**")
        st.progress(readmit_prob)
        st.caption(f"Estimated Probability: **{readmit_prob*100:.2f}%**")
        st.caption(f"Operating Threshold: **{selected_threshold*100:.0f}%**")
        st.caption(f"The threshold is tuned to {selected_threshold*100:.0f}% (not 50%) to catch more at-risk patients, so scores just below it still count as lower risk.")
        st.caption("Score is the raw model output (predict_proba), shown without probability calibration; read it as a risk score, not an exact probability.")

        st.markdown("**Rule-Based Clinical Flags** (input review, not a model explanation):")
        factors = []
        if number_inpatient > 0:
            factors.append(f"• Prior Inpatient Admissions: **{number_inpatient}**")
        if discharge_group in ["Nursing/rehab facility", "Other hospital/institution"]:
            factors.append(f"• Complex Discharge: **{discharge_group}**")
        if time_in_hospital >= 7:
            factors.append(f"• Extended Stay: **{time_in_hospital} days**")
        if number_diagnoses >= 9:
            factors.append(f"• Comorbidity Burden: **{number_diagnoses} diagnoses**")
        if insulin in ["Up", "Down"]:
            factors.append(f"• Insulin Titration: **{insulin}**")
        if not factors:
            factors.append("• No high-risk utilization flags observed.")
        st.markdown("\n".join(factors))

    st.caption("Demo output for illustration only. Not clinical advice.")
