import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# ---------------------------------------------------------
# 1. PAGE CONFIGURATION & CUSTOM CSS (MODERN SAAS THEME)
# ---------------------------------------------------------
st.set_page_config(
    page_title="Student Performance Analysis & Prediction",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
    <style>
        /* Force light theme globally regardless of user OS/browser settings */
        :root {
            color-scheme: light !important;
        }
        .stApp, [data-testid="stAppViewContainer"], [data-testid="stMain"] {
            background-color: #F8FAFC !important;
            color: #1E293B !important;
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
        }
        /* Top header bar */
        header[data-testid="stHeader"] {
            background-color: #F8FAFC !important;
            color: #0F172A !important;
        }
        header[data-testid="stHeader"] * {
            color: #0F172A !important;
        }
        /* Sidebar & all text inside it */
        [data-testid="stSidebar"] {
            background-color: #FFFFFF !important;
            border-right: 1px solid #E2E8F0 !important;
        }
        [data-testid="stSidebar"] h1,
        [data-testid="stSidebar"] h2,
        [data-testid="stSidebar"] h3,
        [data-testid="stSidebar"] p,
        [data-testid="stSidebar"] span,
        [data-testid="stSidebar"] label,
        [data-testid="stSidebar"] div {
            color: #0F172A !important;
        }
        /* File uploader box in sidebar */
        [data-testid="stFileUploaderDropzone"] {
            background-color: #F8FAFC !important;
            border: 1px dashed #94A3B8 !important;
            color: #0F172A !important;
        }
        [data-testid="stFileUploaderDropzone"] * {
            color: #334155 !important;
        }
        [data-testid="stFileUploaderDropzone"] button {
            background-color: #FFFFFF !important;
            color: #2563EB !important;
            border: 1px solid #CBD5E1 !important;
        }
        /* Uploaded file pill in sidebar */
        [data-testid="stFileUploaderFile"] {
            background-color: #EFF6FF !important;
            border: 1px solid #BFDBFE !important;
            border-radius: 8px !important;
            padding: 6px 10px !important;
        }
        [data-testid="stFileUploaderFile"] * {
            color: #0F172A !important;
        }
        /* Main headings & standard text */
        h1, h2, h3, h4, p, li, label {
            color: #0F172A !important;
        }
        /* KPI Cards */
        .kpi-card {
            background-color: #FFFFFF !important;
            padding: 20px;
            border-radius: 12px;
            border: 1px solid #E2E8F0;
            box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.05);
            text-align: left;
            margin-bottom: 16px;
        }
        .kpi-title {
            font-size: 0.85rem;
            font-weight: 600;
            color: #64748B !important;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            margin-bottom: 8px;
        }
        .kpi-value {
            font-size: 2rem;
            font-weight: 700;
            color: #2563EB !important;
            margin: 0;
        }
        .kpi-sub {
            font-size: 0.8rem;
            color: #7C3AED !important;
            margin-top: 4px;
            font-weight: 500;
        }
        /* Prediction Result Card */
        .result-card {
            background: linear-gradient(135deg, #2563EB 0%, #7C3AED 100%) !important;
            color: #FFFFFF !important;
            padding: 28px;
            border-radius: 16px;
            box-shadow: 0 10px 15px -3px rgba(37, 99, 235, 0.25);
            text-align: center;
            margin-top: 20px;
        }
        .result-card * {
            color: #FFFFFF !important;
        }
        .result-label {
            font-size: 1rem;
            font-weight: 500;
            opacity: 0.9;
            margin-bottom: 8px;
        }
        .result-score {
            font-size: 3.2rem;
            font-weight: 800;
            margin: 0;
        }
        /* Info Banner */
        .info-box {
            background-color: #EFF6FF !important;
            border-left: 4px solid #2563EB;
            padding: 16px;
            border-radius: 8px;
            margin-bottom: 20px;
            color: #1E293B !important;
        }
        /* Empty State */
        .empty-state {
            background-color: #FFFFFF !important;
            border: 2px dashed #CBD5E1;
            border-radius: 16px;
            padding: 48px 24px;
            text-align: center;
            margin-top: 32px;
        }
        .empty-title {
            font-size: 1.5rem;
            font-weight: 700;
            color: #0F172A !important;
            margin-bottom: 8px;
        }
        .empty-desc {
            font-size: 1rem;
            color: #64748B !important;
            max-width: 520px;
            margin: 0 auto;
        }
    </style>
""", unsafe_allow_html=True)

sns.set_theme(style="whitegrid")
REQUIRED_COLUMNS = [
    "Student_ID", "Study_Hours", "Attendance",
    "Previous_Score", "Assignment_Score", "Final_Score"
]
NUMERIC_COLUMNS = [
    "Study_Hours", "Attendance", "Previous_Score",
    "Assignment_Score", "Final_Score"
]

# ---------------------------------------------------------
# 2. DATA LOADING & ROBUST CLEANING
# ---------------------------------------------------------
def standardize_columns(df):
    """Strips whitespace and normalizes column names case-insensitively."""
    df = df.copy()
    cleaned_map = {}
    required_lookup = {col.lower(): col for col in REQUIRED_COLUMNS}

    for col in df.columns:
        normalized = str(col).strip().replace(" ", "_").lower()
        if normalized in required_lookup:
            cleaned_map[col] = required_lookup[normalized]
        else:
            cleaned_map[col] = str(col).strip()

    return df.rename(columns=cleaned_map)


def load_data(uploaded_file):
    """Loads uploaded CSV with flexible header matching. Returns None if no file is uploaded."""
    if uploaded_file is None:
        return None, None

    try:
        df = pd.read_csv(uploaded_file)
        df = standardize_columns(df)
        missing_cols = [col for col in REQUIRED_COLUMNS if col not in df.columns]
        if missing_cols:
            st.error(f"Uploaded CSV is missing required columns: {', '.join(missing_cols)}")
            return None, None
        if len(df) < 5:
            st.error("Uploaded CSV must contain at least 5 rows for analysis and model training.")
            return None, None
        return df, uploaded_file.name
    except Exception as e:
        st.error(f"Error reading CSV file: {e}")
        return None, None


def clean_data(raw_df):
    """Cleans messy CSV data: strips units, removes duplicates, and applies mean imputation."""
    df = raw_df[REQUIRED_COLUMNS].copy()

    before_stats = {
        "rows": len(df),
        "missing": int(df.isnull().sum().sum()),
        "duplicates": int(df.duplicated().sum())
    }

    # 1. Remove duplicate rows
    df = df.drop_duplicates().reset_index(drop=True)

    # 2. Fill missing Student_IDs if any
    if df["Student_ID"].isnull().any():
        df["Student_ID"] = df["Student_ID"].fillna(
            pd.Series([f"STU_AUTO_{i+1}" for i in range(len(df))])
        )
    df["Student_ID"] = df["Student_ID"].astype(str).str.strip()

    # 3. Extract numbers from messy strings (e.g., "85%", "5.5 hrs") & apply mean imputation
    for col in NUMERIC_COLUMNS:
        if df[col].dtype == object:
            df[col] = df[col].astype(str).str.extract(r"([-+]?\d*\.?\d+)", expand=False)
        df[col] = pd.to_numeric(df[col], errors="coerce")

        if df[col].isnull().all():
            df[col] = 0.0
        elif df[col].isnull().sum() > 0:
            df[col] = df[col].fillna(df[col].mean())

    after_stats = {
        "rows": len(df),
        "missing": int(df.isnull().sum().sum()),
        "duplicates": int(df.duplicated().sum())
    }

    return df, before_stats, after_stats


@st.cache_resource
def train_model(df):
    """Trains a Linear Regression model and returns the model, test sets, predictions, and metrics."""
    features = ["Study_Hours", "Attendance", "Previous_Score", "Assignment_Score"]
    X = df[features]
    y = df["Final_Score"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = LinearRegression()
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    metrics = {
        "MAE": mean_absolute_error(y_test, y_pred),
        "MSE": mean_squared_error(y_test, y_pred),
        "R2": r2_score(y_test, y_pred)
    }

    return model, X_test, y_test, y_pred, metrics


def render_kpi(title, value, subtitle=""):
    st.markdown(f"""
        <div class="kpi-card">
            <div class="kpi-title">{title}</div>
            <div class="kpi-value">{value}</div>
            <div class="kpi-sub">{subtitle}</div>
        </div>
    """, unsafe_allow_html=True)


# ---------------------------------------------------------
# 3. SIDEBAR NAVIGATION & FILE UPLOAD
# ---------------------------------------------------------
with st.sidebar:
    st.title("🎓 Analytics Hub")
    st.caption("Student Performance Analysis & Prediction")
    st.divider()

    page = st.radio(
        "Navigation",
        ["Overview", "Data Analysis", "ML Prediction", "Predict Student Score"],
        index=0
    )

    st.divider()
    st.subheader("Dataset Upload")
    uploaded_file = st.file_uploader("Upload Student CSV", type=["csv"])
    st.caption("Required columns: Student_ID, Study_Hours, Attendance, Previous_Score, Assignment_Score, Final_Score")

# Load uploaded file; stop and show empty state if no valid CSV is uploaded
raw_df, data_source = load_data(uploaded_file)

if raw_df is None:
    st.title("Student Performance Analysis & Prediction")
    st.markdown("""
        <div class="empty-state">
            <div class="empty-title">No Dataset Uploaded Yet</div>
            <div class="empty-desc">
                Upload a student CSV file from the <strong>Dataset Upload</strong> section in the left sidebar
                to automatically clean the data, explore analytics, train the Linear Regression model, and predict student scores.
            </div>
        </div>
    """, unsafe_allow_html=True)
    st.stop()

# Clean and train once a valid CSV is uploaded
clean_df, before_stats, after_stats = clean_data(raw_df)
model, X_test, y_test, y_pred, metrics = train_model(clean_df)

# ---------------------------------------------------------
# 4. PAGE 1: OVERVIEW
# ---------------------------------------------------------
if page == "Overview":
    st.title("Student Performance Analysis & Prediction")
    st.markdown(f"""
        <div class="info-box">
            <strong>Active Dataset:</strong> {data_source} &nbsp;|&nbsp;
            <strong>Cleaned Records:</strong> {len(clean_df)} students &nbsp;|&nbsp;
            <strong>Model:</strong> Linear Regression (R² = {metrics['R2']:.2f})
        </div>
    """, unsafe_allow_html=True)

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        render_kpi("Total Students", f"{len(clean_df)}", f"{clean_df.shape[1]} features tracked")
    with col2:
        render_kpi("Avg Final Score", f"{clean_df['Final_Score'].mean():.1f}%", f"Range: {clean_df['Final_Score'].min():.1f} – {clean_df['Final_Score'].max():.1f}")
    with col3:
        render_kpi("Avg Attendance", f"{clean_df['Attendance'].mean():.1f}%", "Class participation")
    with col4:
        render_kpi("Model Accuracy (R²)", f"{metrics['R2']*100:.1f}%", f"MAE: ±{metrics['MAE']:.2f} pts")

    st.subheader("Project Summary")
    st.write(
        "This dashboard analyzes key academic indicators—**Study Hours, Attendance, Previous Scores, and Assignment Scores**—"
        "to uncover performance trends and predict final examination scores using Machine Learning."
    )

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**What You Can Do Here:**")
        st.markdown("""
        - **Data Analysis:** Inspect raw data, view automated cleaning (unit parsing, imputation & deduplication), and explore visual trends.
        - **ML Prediction:** Review Linear Regression training metrics (MAE, MSE, R²) and Actual vs. Predicted accuracy.
        - **Predict Student Score:** Enter any student's metrics to get an instant predicted final exam score.
        """)
    with c2:
        st.markdown("**Quick Dataset Preview (Top 5 Cleaned Records):**")
        st.dataframe(clean_df.head(), use_container_width=True)

# ---------------------------------------------------------
# 5. PAGE 2: DATA ANALYSIS (CLEANING & EDA)
# ---------------------------------------------------------
elif page == "Data Analysis":
    st.title("Data Cleaning & Exploratory Data Analysis")

    st.subheader("1. Dataset Overview")
    d1, d2, d3 = st.columns(3)
    with d1:
        render_kpi("Raw Rows", f"{raw_df.shape[0]}", "Before cleaning")
    with d2:
        render_kpi("Cleaned Rows", f"{clean_df.shape[0]}", "Ready for analysis")
    with d3:
        render_kpi("Columns", f"{clean_df.shape[1]}", "Features + Target")

    with st.expander("View Cleaned Dataset Table", expanded=False):
        st.dataframe(clean_df, use_container_width=True)

    st.subheader("2. Data Cleaning Summary")
    cleaning_summary = pd.DataFrame({
        "Metric": ["Total Records", "Missing Values", "Duplicate Rows"],
        "Before Cleaning": [before_stats["rows"], before_stats["missing"], before_stats["duplicates"]],
        "After Cleaning": [after_stats["rows"], after_stats["missing"], after_stats["duplicates"]],
        "Action Taken": ["Deduplicated", "Mean Imputation & Parsing", "Removed Duplicates"]
    })
    st.table(cleaning_summary)

    st.subheader("3. Key Performance Statistics")
    e1, e2, e3, e4 = st.columns(4)
    with e1:
        render_kpi("Average Final Score", f"{clean_df['Final_Score'].mean():.2f}")
    with e2:
        render_kpi("Highest Final Score", f"{clean_df['Final_Score'].max():.2f}")
    with e3:
        render_kpi("Lowest Final Score", f"{clean_df['Final_Score'].min():.2f}")
    with e4:
        render_kpi("Average Attendance", f"{clean_df['Attendance'].mean():.1f}%")

    st.subheader("4. Visual Exploratory Data Analysis")
    chart_col1, chart_col2 = st.columns(2)

    with chart_col1:
        fig, ax = plt.subplots(figsize=(6, 4))
        sns.regplot(
            data=clean_df, x="Study_Hours", y="Final_Score",
            scatter_kws={"color": "#2563EB", "alpha": 0.7},
            line_kws={"color": "#7C3AED"}, ax=ax
        )
        ax.set_title("Study Hours vs. Final Score", fontsize=12, fontweight="bold")
        ax.set_xlabel("Study Hours per Day")
        ax.set_ylabel("Final Score")
        st.pyplot(fig)

    with chart_col2:
        fig, ax = plt.subplots(figsize=(6, 4))
        sns.regplot(
            data=clean_df, x="Attendance", y="Final_Score",
            scatter_kws={"color": "#7C3AED", "alpha": 0.7},
            line_kws={"color": "#2563EB"}, ax=ax
        )
        ax.set_title("Attendance vs. Final Score", fontsize=12, fontweight="bold")
        ax.set_xlabel("Attendance (%)")
        ax.set_ylabel("Final Score")
        st.pyplot(fig)

    chart_col3, chart_col4 = st.columns(2)

    with chart_col3:
        fig, ax = plt.subplots(figsize=(6, 4))
        sns.histplot(clean_df["Final_Score"], kde=True, color="#2563EB", bins=15, ax=ax)
        ax.set_title("Final Score Distribution", fontsize=12, fontweight="bold")
        ax.set_xlabel("Final Score")
        ax.set_ylabel("Number of Students")
        st.pyplot(fig)

    with chart_col4:
        fig, ax = plt.subplots(figsize=(6, 4))
        corr = clean_df[NUMERIC_COLUMNS].corr()
        sns.heatmap(corr, annot=True, fmt=".2f", cmap="Blues", linewidths=0.5, ax=ax)
        ax.set_title("Feature Correlation Heatmap", fontsize=12, fontweight="bold")
        st.pyplot(fig)

# ---------------------------------------------------------
# 6. PAGE 3: ML PREDICTION & EVALUATION
# ---------------------------------------------------------
elif page == "ML Prediction":
    st.title("Machine Learning Model Evaluation")
    st.write("A **Linear Regression** model was trained using an 80/20 train-test split (`random_state=42`).")

    m1, m2, m3 = st.columns(3)
    with m1:
        render_kpi("Mean Absolute Error (MAE)", f"{metrics['MAE']:.2f}", "Avg prediction error (pts)")
    with m2:
        render_kpi("Mean Squared Error (MSE)", f"{metrics['MSE']:.2f}", "Squared error penalty")
    with m3:
        render_kpi("R² Score", f"{metrics['R2']:.3f}", "Variance explained (closer to 1 is better)")

    st.subheader("Actual vs. Predicted Final Scores")
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.scatter(y_test, y_pred, color="#2563EB", alpha=0.8, edgecolors="#FFFFFF", s=70, label="Test Students")
    min_val = min(y_test.min(), y_pred.min())
    max_val = max(y_test.max(), y_pred.max())
    ax.plot([min_val, max_val], [min_val, max_val], color="#7C3AED", linestyle="--", linewidth=2, label="Perfect Prediction Line")
    ax.set_title("Actual vs. Predicted Final Scores (Test Set)", fontsize=13, fontweight="bold")
    ax.set_xlabel("Actual Final Score")
    ax.set_ylabel("Predicted Final Score")
    ax.legend()
    st.pyplot(fig)

    st.subheader("Feature Importance (Model Coefficients)")
    coef_df = pd.DataFrame({
        "Feature": ["Study_Hours", "Attendance", "Previous_Score", "Assignment_Score"],
        "Coefficient (Impact on Final Score)": np.round(model.coef_, 3)
    })
    st.table(coef_df)

# ---------------------------------------------------------
# 7. PAGE 4: PREDICT STUDENT SCORE
# ---------------------------------------------------------
elif page == "Predict Student Score":
    st.title("Predict Student Final Score")
    st.write("Adjust the student's academic metrics below and click **Predict** to estimate their final examination score.")

    with st.form("prediction_form"):
        col1, col2 = st.columns(2)
        with col1:
            study_hours = st.number_input("Study Hours (per day)", min_value=0.0, max_value=16.0, value=5.0, step=0.5)
            attendance = st.slider("Attendance (%)", min_value=0, max_value=100, value=85)
        with col2:
            previous_score = st.number_input("Previous Exam Score (0–100)", min_value=0.0, max_value=100.0, value=75.0, step=1.0)
            assignment_score = st.number_input("Assignment Score (0–100)", min_value=0.0, max_value=100.0, value=80.0, step=1.0)

        submitted = st.form_submit_button("Predict Final Score", use_container_width=True)

    if submitted:
        input_data = pd.DataFrame([[study_hours, attendance, previous_score, assignment_score]],
                                  columns=["Study_Hours", "Attendance", "Previous_Score", "Assignment_Score"])
        raw_prediction = model.predict(input_data)[0]
        predicted_score = float(np.clip(raw_prediction, 0, 100))

        if predicted_score >= 85:
            grade_msg = "Excellent Performance Expected"
        elif predicted_score >= 70:
            grade_msg = "Good Performance Expected"
        elif predicted_score >= 50:
            grade_msg = "Average Performance — Room to Improve"
        else:
            grade_msg = "At Risk — Needs Academic Support"

        st.markdown(f"""
            <div class="result-card">
                <div class="result-label">Predicted Final Examination Score</div>
                <div class="result-score">{predicted_score:.1f} / 100</div>
                <div style="margin-top: 10px; font-size: 1rem; opacity: 0.95;">{grade_msg}</div>
            </div>
        """, unsafe_allow_html=True)