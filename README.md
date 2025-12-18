# sleep
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import os
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas
from reportlab.lib.utils import simpleSplit
from io import BytesIO

# File path (unchanged)
FILE_PATH = r"C:\Users\bhail\Downloads\Sleep_health_and_lifestyle_dataset.csv"

# Required columns (unchanged)
REQUIRED_COLUMNS = [
    'Person ID', 'Gender', 'Age', 'Occupation', 'Sleep Duration', 
    'Quality of Sleep', 'Physical Activity Level', 'Stress Level', 
    'BMI Category', 'Blood Pressure', 'Heart Rate', 'Daily Steps', 'Sleep Disorder'
]

# Load and validate (same robust loading as before)
print("Attempting to load dataset...")
if not os.path.exists(FILE_PATH):
    print(f"Error: File not found at {FILE_PATH}.")
    exit(1)

try:
    df = pd.read_csv(FILE_PATH)
    print(f"Dataset loaded! Shape: {df.shape}")
    df.columns = df.columns.str.strip().str.replace(' ', '_')
    print("Cleaned columns:", list(df.columns))
    
    # Rename/fix columns if needed (add mappings as before)
    column_mapping = {  # Expand if your CSV differs
        'Person_ID': 'Person_ID', 'Sleep_Duration': 'Sleep_Duration', 'Quality_of_Sleep': 'Quality_of_Sleep',
        'Physical_Activity_Level': 'Physical_Activity_Level', 'Stress_Level': 'Stress_Level',
        'BMI_Category': 'BMI_Category', 'Blood_Pressure': 'Blood_Pressure', 'Heart_Rate': 'Heart_Rate',
        'Daily_Steps': 'Daily_Steps', 'Sleep_Disorder': 'Sleep_Disorder'
    }
    df = df.rename(columns=column_mapping)
    
    missing_cols = [col for col in REQUIRED_COLUMNS if col.replace(' ', '_') not in df.columns]
    if missing_cols:
        print(f"Missing: {missing_cols}. Available: {list(df.columns)}")
        exit(1)
    
    print("\nFirst 3 rows:")
    print(df.head(3).to_string())
    
    # Clean numerics
    numeric_cols = ['Age', 'Sleep_Duration', 'Quality_of_Sleep', 'Stress_Level', 'Heart_Rate', 'Daily_Steps']
    for col in numeric_cols:
        key = col.replace(' ', '_')
        if key in df.columns:
            df[key] = pd.to_numeric(df[key], errors='coerce').fillna(df[key].median() if not df[key].isna().all() else 0)
    
    print("Data ready.\n")
    
except Exception as e:
    print(f"Load error: {e}")
    exit(1)

# 1. EDA Module
def perform_eda(df):
    """Generates EDA insights and visualizations."""
    print("=== EDA Insights ===")
    
    # Summary stats
    print(df[['Sleep_Duration', 'Quality_of_Sleep', 'Stress_Level', 'Daily_Steps', 'Heart_Rate']].describe())
    
    # Correlations
    corr_cols = ['Age', 'Sleep_Duration', 'Quality_of_Sleep', 'Stress_Level', 'Daily_Steps', 'Heart_Rate']
    corr_df = df[corr_cols].corr()
    plt.figure(figsize=(8, 6))
    sns.heatmap(corr_df, annot=True, cmap='coolwarm', center=0)
    plt.title('Correlation Heatmap: Key Variables')
    plt.savefig('eda_correlations.png', dpi=150)
    plt.show()
    
    # Group by Occupation (avg sleep/stress)
    occ_stats = df.groupby('Occupation')[['Sleep_Duration', 'Stress_Level', 'Quality_of_Sleep']].mean()
    print("\nAverage Sleep/Stress by Occupation:")
    print(occ_stats)
    
    # Group by Sleep Disorder
    disorder_stats = df.groupby('Sleep_Disorder')[['Sleep_Duration', 'Stress_Level', 'Daily_Steps']].mean()
    print("\nStats by Sleep Disorder:")
    print(disorder_stats)
    
    # Distribution plot (e.g., Sleep Duration by Gender)
    plt.figure(figsize=(10, 6))
    sns.boxplot(data=df, x='Gender', y='Sleep_Duration')
    plt.title('Sleep Duration Distribution by Gender')
    plt.savefig('eda_gender_sleep.png', dpi=150)
    plt.show()
    
    print("EDA plots saved.")

# 2. ML Prediction Model
ml_model = None
def train_ml_model(df):
    """Trains RandomForest to predict Quality of Sleep."""
    global ml_model
    features = ['Age', 'Sleep_Duration', 'Physical_Activity_Level', 'Stress_Level', 'Daily_Steps', 'Heart_Rate']
    target = 'Quality_of_Sleep'
    
    df_ml = df[features + [target]].copy()
    # Encode categorical
    df_ml['Physical_Activity_Level'] = df_ml['Physical_Activity_Level'].map({'Low':1, 'Medium':2, 'High':3}).fillna(2)
    df_ml = df_ml.dropna()
    
    if len(df_ml) < 10:
        print("Warning: Insufficient data for ML. Skipping.")
        return None
    
    X = df_ml.drop(target, axis=1)
    y = df_ml[target]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    ml_model = RandomForestRegressor(n_estimators=100, random_state=42)
    ml_model.fit(X_train, y_train)
    
    y_pred = ml_model.predict(X_test)
    mse = mean_squared_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    print(f"ML Model Trained! MSE: {mse:.2f}, R²: {r2:.2f} (higher is better)")
    
    return ml_model

def predict_sleep_quality(profile_data):
    """Predicts Quality of Sleep for a profile."""
    if ml_model is None:
        return "N/A (Model not trained)"
    features = ['Age', 'Sleep_Duration', 'Physical_Activity_Level', 'Stress_Level', 'Daily_Steps', 'Heart_Rate']
    profile_ml = {}
    for feat in features:
        val = profile_data.get(feat.replace(' ', '_'), profile_data.get(feat, 0))
        if feat == 'Physical_Activity_Level':
            val = {'Low':1, 'Medium':2, 'High':3}.get(str(val).strip().title(), 2)
        else:
            val = float(val) if pd.notna(val) else 0
        profile_ml[feat] = [val]
    
    pred_df = pd.DataFrame(profile_ml)
    pred = ml_model.predict(pred_df)[0]
    return round(pred, 1)

# 3. PDF Export
def export_pdf_report(person_id, report_text, recs_text):
    """Exports report to PDF."""
    filename = f'report_{person_id}.pdf'
    c = canvas.Canvas(filename, pagesize=letter)
    width, height = letter
    
    # Title
    c.drawString(100, height - 100, f"Health Report for Person ID: {person_id}")
    
    # Report text (split lines)
    y = height - 150
    lines = report_text.split('\n')
    for line in lines:
        if y < 100:  # New page if needed
            c.showPage()
            y = height - 100
        text_lines = simpleSplit(c, line, 'Helvetica', 10, width - 200)
        for tline in text_lines:
            c.drawString(100, y, tline)
            y -= 15
    
    # Recommendations
    c.drawString(100, y - 20, "Sleep Recommendations:")
    y -= 40
    rec_lines = recs_text.split('\n')
    for line in rec_lines:
        if y < 100:
            c.showPage()
            y = height - 100
        text_lines = simpleSplit(c, line, 'Helvetica', 9, width - 200)
        for tline in text_lines:
            c.drawString(100, y, tline)
            y -= 12
    
    c.save()
    print(f"PDF saved: {filename}")

# 4. Enhanced Visualization
def enhanced_visualize(df):
    """Multi-panel dashboard."""
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    
    # Sleep vs. Stress
    axes[0,0].scatter(df['Stress_Level'], df['Sleep_Duration'], c=df['Age'], cmap='viridis', s=df['Daily_Steps']/200)
    axes[0,0].set_xlabel('Stress Level')
    axes[0,0].set_ylabel('Sleep Duration')
    axes[0,0].set_title('Sleep vs. Stress (Color: Age, Size: Steps)')
    
    # BMI by Gender
    sns.countplot(data=df, x='BMI_Category', hue='Gender', ax=axes[0,1])
    axes[0,1].set_title('BMI Category Distribution by Gender')
    
    # Activity vs. Steps
    sns.boxplot(data=df, x='Physical_Activity_Level', y='Daily_Steps', ax=axes[1,0])
    axes[1,0].set_title('Daily Steps by Activity Level')
    
    # Heart Rate by Sleep Disorder
    sns.boxplot(data=df, x='Sleep_Disorder', y='Heart_Rate', ax=axes[1,1])
    axes[1,1].set_title('Heart Rate by Sleep Disorder')
    axes[1,1].tick_params(axis='x', rotation=45)
    
    plt.tight_layout()
    plt.savefig('eda_dashboard.png', dpi=150)
    plt.show()
    print("Dashboard saved as 'eda_dashboard.png'")

# Updated Report Function (integrates ML prediction)
def generate_health_risk_report(person_id, profile_data):
    # (Same as before, but add ML prediction)
    # ... [Insert the full generate_health_risk_report from previous script here for brevity]
    
    # Add to report:
    predicted_quality = predict_sleep_quality(profile_data)
    report += f"Predicted Sleep Quality (ML): {predicted_quality}/10\n"  # Insert after profile section
    
    return report

# Sleep Recommendation (unchanged from previous)
def sleep_recommendation(daily_steps, stress_level, physical_activity):
    # ... [Insert the full function from previous script]
    pass

# Main Execution
if __name__ == "__main__":
    print("=== Enhanced Sleep Health Project ===")
    
    # Run EDA
    perform_eda(df)
    
    # Train ML
    train_ml_model(df)
    
    # Process rows (first 5 for demo)
    num_rows = min(5, len(df))
    for idx, row in df.head(num_rows).iterrows():
        person_id = row.get('Person_ID', idx + 1)
        report = generate_health_risk_report(person_id, row)
        print(report)
        
        recs = sleep_recommendation(row.get('Daily_Steps', 0), row.get('Stress_Level', 5), row.get('Physical_Activity_Level', 'Medium'))
        recs_text = f"- Target: {recs['target_sleep_duration']}\n" + '\n'.join([f"  * {imp}" for imp in recs['improvements']])
        print("Sleep Recommendations:\n" + recs_text)
        
        # Export PDF
        export_pdf_report(person_id, report, recs_text)
        
        print("\n" + "="*60 + "\n")
    
    # Enhanced viz
    enhanced_visualize(df)
    
    # Interactive (unchanged)
    print("\n=== Interactive Prediction ===")
    new_age = int(input("Age (default 30): ") or 30)
    new_steps = int(input("Daily Steps (default 8000): ") or 8000)
    new_stress = int(input("Stress Level (1-10, default 5): ") or 5)
    new_activity = input("Activity Level (Low/Medium/High, default Medium): ") or "Medium"
    new_sleep_dur = float(input("Sleep Duration (default 7): ") or 7)
    new_heart = int(input("Heart Rate (default 70): ") or 70)
    
    new_profile = {'Age': new_age, 'Sleep_Duration': new_sleep_dur, 'Physical_Activity_Level': new_activity,
                   'Stress_Level': new_stress, 'Daily_Steps': new_steps, 'Heart_Rate': new_heart}
    pred = predict_sleep_quality(new_profile)
    print(f"\nPredicted Sleep Quality: {pred}/10")
    new_recs = sleep_recommendation(new_steps, new_stress, new_activity)
    print("Recommendations:\n" + recs_text)  # Reuse format
    
    print("\nProject complete! Check PDFs and plots.")
