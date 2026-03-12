import pandas as pd
import mysql.connector
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import joblib

# ✅ DATABASE CONNECTION
db = mysql.connector.connect(
    host="localhost",
    user="root",
    password="31053",
    database="social_media_analysis"
)

# ✅ CENTRAL MAPPING - Ensures consistency between train and predict
MAPPING = {
    'engagement_level': {'Low': 0, 'Medium': 1, 'High': 2},
    'anxiety_level': {'Low': 0, 'Medium': 1, 'High': 2},
    'sentiment': {'Negative': 0, 'Neutral': 1, 'Positive': 2},
    'social_comparison': {'Rarely': 0, 'Occasionally': 1, 'Often': 2},
    'validation_dependency': {'Low': 0, 'Medium': 1, 'High': 2},
    'privacy_awareness': {'Low': 0, 'Medium': 1, 'High': 2}
}

def load_model():
    return joblib.load("analysis/trained_model.pkl")

def train_model():
    query = """
    SELECT screen_time,
           sleep_hours,
           physical_activity,
           engagement_level,
           anxiety_level,
           sentiment,
           social_comparison,
           validation_dependency,
           privacy_awareness,
           overall_score
    FROM users_data
    """
    df = pd.read_sql(query, db)

    if len(df) < 10:
        print("❌ Not enough data to train ML model")
        return

    # ✅ Convert categorical → numeric using fixed MAPPING
    for col, mapper in MAPPING.items():
        if col in df.columns:
            df[col] = df[col].map(mapper).fillna(0)

    # ✅ Features & Target
    X = df.drop(columns=['overall_score'])
    y = df['overall_score'].apply(lambda x:
                                  "High Impact" if x >= 70 else
                                  "Moderate Impact" if x >= 40 else
                                  "Low Impact")

    # ✅ Train/Test Split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # ✅ Random Forest Model - FIXED (Removed probability=True)
    model = RandomForestClassifier(
        n_estimators=150,
        random_state=42
    )

    model.fit(X_train, y_train)
    preds = model.predict(X_test)
    accuracy = accuracy_score(y_test, preds)

    print("✅ ML Model Trained Successfully")
    print("🎯 Accuracy:", round(accuracy, 3))

    # ✅ Save Model
    joblib.dump(model, "analysis/trained_model.pkl")

def predict_impact(user_data):
    model = joblib.load("analysis/trained_model.pkl")
    df = pd.DataFrame([user_data])

    # ✅ Apply the SAME mapping to the incoming user data before predicting
    for col, mapper in MAPPING.items():
        if col in df.columns:
            df[col] = df[col].map(mapper).fillna(0)

    prediction = model.predict(df)[0]
    return prediction