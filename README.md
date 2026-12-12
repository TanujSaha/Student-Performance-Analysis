# Student Performance Analysis & Prediction System

A data science and machine learning web application built with **Python** and **Streamlit** that cleans raw student academic data, performs Exploratory Data Analysis (EDA), trains a Linear Regression model, and predicts final examination scores in real time.

Live link: https://student-performance-analysis-ddvkcuiu7jinbwtzhy4xs8.streamlit.app/

## Features

- **Automated Data Cleaning:** Handles unpreprocessed CSV files by normalizing column headers, stripping attached units (e.g., `85%`, `6.4 hrs`), removing duplicate records, auto-filling missing student IDs, and applying mean imputation for missing numerical values.
- **Interactive Dashboard:** Clean light-theme SaaS layout with KPI cards, dataset preview, and before/after cleaning summaries.
- **Exploratory Data Analysis (EDA):** Visualizes study hours vs. final score, attendance vs. final score, final score distribution, and a feature correlation heatmap.
- **Machine Learning Model:** Trains an 80/20 split **Linear Regression** model (`random_state=42`) and evaluates performance using **MAE**, **MSE**, and **R²** alongside an Actual vs. Predicted scatter plot and feature coefficients.
- **Live Score Predictor:** Interactive form to input study hours, attendance, previous exam score, and assignment score to get an instant predicted final score.

## Tech Stack

- **Frontend & App Framework:** Streamlit
- **Data Processing:** Pandas, NumPy
- **Visualization:** Matplotlib, Seaborn
- **Machine Learning:** Scikit-learn

## Expected CSV Columns

The app automatically normalizes spaces and capitalization for the required columns:
- `Student_ID`
- `Study_Hours`
- `Attendance`
- `Previous_Score`
- `Assignment_Score`
- `Final_Score`

## Project Structure

```text
Student_Performance_Analysis/
├── .streamlit/
│   └── config.toml
├── app.py
├── requirements.txt
├── .gitignore
└── README.md
