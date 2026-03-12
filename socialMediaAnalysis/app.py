import matplotlib
matplotlib.use('Agg')

import smtplib
from email.mime.text import MIMEText

from flask import Flask, render_template, request, send_file
import mysql.connector
import pandas as pd

from analysis.model import *
# ✅ IMPORT THE MAPPING AND ML FUNCTIONS
from analysis.ml_model import MAPPING, predict_impact, load_model

# ✅ APP INIT
app = Flask(__name__)

# ✅ DATABASE CONNECTION
db = mysql.connector.connect(
    host="localhost",
    user="root",
    password="31053",
    database="social_media_analysis"
)

cursor = db.cursor()

# ✅ DASHBOARD
@app.route('/')
def dashboard():
    cursor.execute("SELECT overall_score, screen_time FROM users_data")
    rows = cursor.fetchall()

    if not rows:
        return render_template('dashboard.html',
                               total_users=0,
                               avg_impact=0,
                               high_risk_pct=0,
                               trend="No data available")

    df = pd.DataFrame(rows, columns=['overall', 'screen'])

    total_users = len(df)
    avg_impact = round(df['overall'].mean(), 1)
    high_risk_pct = round((df['overall'] >= 70).mean() * 100, 1)

    trend = (
        "Average screen time is increasing among high-impact users."
        if df[df['overall'] >= 70]['screen'].mean() > df['screen'].mean()
        else "Screen usage patterns appear balanced across users."
    )

    return render_template('dashboard.html',
                           total_users=total_users,
                           avg_impact=avg_impact,
                           high_risk_pct=high_risk_pct,
                           trend=trend)

# ✅ FORM
@app.route('/form')
def form():
    return render_template('form.html')

# ✅ SUBMIT → IMPACT ENGINE
@app.route('/submit', methods=['POST'])
def submit():
    data = request.form
    feelings = data.get('user_feelings', '')

    sentiment = analyze_sentiment(feelings)

    behavioural = behavioural_score(
        float(data['screen_time']),
        float(data['sleep_hours']),
        int(data['physical_activity']),
        data['engagement_level']
    )

    psychological = psychological_score(
        data['anxiety_level'],
        sentiment,
        data['social_comparison'],
        data['validation_dependency']
    )

    emotional = emotional_score(
        sentiment,
        data['engagement_level']
    )

    overall = int((behavioural + psychological + emotional) / 3)

    # ✅ ML Prediction using the updated function
    ml_input = {
        "screen_time": float(data['screen_time']),
        "sleep_hours": float(data['sleep_hours']),
        "physical_activity": int(data['physical_activity']),
        "engagement_level": data['engagement_level'],
        "anxiety_level": data['anxiety_level'],
        "sentiment": sentiment,
        "social_comparison": data['social_comparison'],
        "validation_dependency": data['validation_dependency'],
        "privacy_awareness": data['privacy_awareness']
    }

    ml_prediction = predict_impact(ml_input)

    query = """
    INSERT INTO users_data
    (name, email, age, gender, screen_time, sleep_hours,
     physical_activity, platform_used, engagement_level,
     anxiety_level, social_comparison, validation_dependency,
     privacy_awareness, user_feelings, sentiment,
     behavioural_score, psychological_score, emotional_score, overall_score)
    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
    """

    values = (
        data['name'], data['email'], data['age'], data['gender'],
        data['screen_time'], data['sleep_hours'], data['physical_activity'],
        data['platform_used'], data['engagement_level'], data['anxiety_level'],
        data['social_comparison'], data['validation_dependency'],
        data['privacy_awareness'], feelings, sentiment,
        behavioural, psychological, emotional, overall
    )

    cursor.execute(query, values)
    db.commit()

    send_risk_notification(data['email'], data['name'], overall)

    return render_template(
        'result.html',
        behavioural=behavioural,
        psychological=psychological,
        emotional=emotional,
        overall=overall,
        behavioural_cat=category(behavioural),
        psychological_cat=category(psychological),
        emotional_cat=category(emotional),
        overall_cat=category(overall),
        ml_prediction=ml_prediction
    )

# ✅ VISUALIZATION CENTER
@app.route('/visualization')
def visualization():
    cursor.execute("""
        SELECT behavioural_score, psychological_score, emotional_score, overall_score
        FROM users_data
    """)
    rows = cursor.fetchall()
    if not rows: return "No Data Available"

    df = pd.DataFrame(rows, columns=['Behavioural','Psychological','Emotional','Overall'])
    impact_counts = df['Overall'].apply(category).value_counts().to_dict()
    total = len(df)
    impact_percent = {
        "High Impact": round((impact_counts.get("High Impact", 0) / total) * 100, 1),
        "Moderate Impact": round((impact_counts.get("Moderate Impact", 0) / total) * 100, 1),
        "Low Impact": round((impact_counts.get("Low Impact", 0) / total) * 100, 1)
    }
    summary = df.mean().to_dict()
    return render_template('visualization.html', impact_percent=impact_percent, summary=summary)

# ✅ IMPACT INTELLIGENCE
@app.route('/intelligence')
def intelligence():
    cursor.execute("""
        SELECT user_id, name, behavioural_score, psychological_score, emotional_score, overall_score
        FROM users_data
    """)
    rows = cursor.fetchall()
    processed = []
    for row in rows:
        processed.append({
            "user_id": row[0], "name": row[1],
            "behavioural": f"{row[2]} ({category(row[2])})",
            "psychological": f"{row[3]} ({category(row[3])})",
            "emotional": f"{row[4]} ({category(row[4])})",
            "overall": f"{row[5]} ({category(row[5])})",
            "threat": threat_level(row[5])
        })
    return render_template('intelligence.html', rows=processed)

# ✅ METRICS ENGINE 🔥
from sklearn.metrics import confusion_matrix, accuracy_score, precision_score, recall_score, f1_score
from sklearn.preprocessing import label_binarize
from sklearn.metrics import roc_curve, auc
import numpy as np

@app.route('/metrics')
def metrics():
    cursor.execute("""
        SELECT screen_time, sleep_hours, physical_activity, engagement_level,
               anxiety_level, sentiment, social_comparison, validation_dependency,
               privacy_awareness, overall_score
        FROM users_data
    """)
    rows = cursor.fetchall()

    if len(rows) < 10:
        return "Not enough data for ML evaluation"

    df = pd.DataFrame(rows, columns=[
        'screen_time','sleep_hours','physical_activity',
        'engagement_level','anxiety_level','sentiment',
        'social_comparison','validation_dependency',
        'privacy_awareness','overall_score'
    ])

    # ✅ UPDATED: Use the MAPPING from ml_model.py instead of cat.codes
    for col, mapper in MAPPING.items():
        if col in df.columns:
            df[col] = df[col].map(mapper).fillna(0)

    X = df.drop(columns=['overall_score'])
    y = df['overall_score'].apply(lambda x:
                                  "High Impact" if x >= 70 else
                                  "Moderate Impact" if x >= 40 else
                                  "Low Impact")

    model = load_model()
    preds = model.predict(X)

    accuracy = round(accuracy_score(y, preds), 3)
    precision = round(precision_score(y, preds, average='weighted'), 3)
    recall = round(recall_score(y, preds, average='weighted'), 3)
    f1 = round(f1_score(y, preds, average='weighted'), 3)

    matrix = confusion_matrix(y, preds).tolist()
    metric_percent = {"Accuracy": accuracy * 100, "Precision": precision * 100, "Recall": recall * 100, "F1 Score": f1 * 100}

    classes = ["Low Impact","Moderate Impact","High Impact"]
    y_bin = label_binarize(y, classes=classes)
    probs = model.predict_proba(X)

    fpr, tpr, roc_auc = {}, {}, {}
    for i in range(len(classes)):
        fpr[i], tpr[i], _ = roc_curve(y_bin[:, i], probs[:, i])
        roc_auc[i] = auc(fpr[i], tpr[i])

    roc_data = {"fpr": fpr[0].tolist(), "tpr": tpr[0].tolist(), "auc": round(roc_auc[0], 3)}
    feature_importance = {"labels": list(X.columns), "values": model.feature_importances_.tolist()}
    overall_counts = y.value_counts().to_dict()

    return render_template(
        'metrics.html',
        accuracy=accuracy, precision=precision, recall=recall, f1=f1,
        matrix=matrix, metric_percent=metric_percent,
        roc_data=roc_data, feature_importance=feature_importance,
        overall_counts=overall_counts
    )

# ✅ DATA VIEWER & EXPORTS (Remaining the same)
@app.route('/data')
def data():
    cursor.execute("SELECT * FROM users_data")
    rows = cursor.fetchall()
    columns = [desc[0] for desc in cursor.description]
    return render_template('data.html', rows=rows, columns=columns)

@app.route('/filtered-data')
def filtered_data():
    filter_type = request.args.get('type')
    base_query = "SELECT * FROM users_data"
    if filter_type == "high": base_query += " WHERE overall_score >= 70"
    elif filter_type == "medium": base_query += " WHERE overall_score BETWEEN 40 AND 69"
    elif filter_type == "low": base_query += " WHERE overall_score < 40"
    cursor.execute(base_query)
    rows = cursor.fetchall()
    columns = [desc[0] for desc in cursor.description]
    return render_template('data.html', rows=rows, columns=columns)

@app.route('/export')
def export():
    filter_type = request.args.get('type')
    base_query = "SELECT * FROM users_data"
    if filter_type == "high": base_query += " WHERE overall_score >= 70"
    elif filter_type == "medium": base_query += " WHERE overall_score BETWEEN 40 AND 69"
    elif filter_type == "low": base_query += " WHERE overall_score < 40"
    cursor.execute(base_query)
    rows = cursor.fetchall()
    columns = [desc[0] for desc in cursor.description]
    df = pd.DataFrame(rows, columns=columns)
    filename = f"export_{filter_type}.csv" if filter_type else "export_full_dataset.csv"
    df.to_csv(filename, index=False)
    return send_file(filename, as_attachment=True)

def send_risk_notification(email, name, overall_score):
    threat = threat_level(overall_score)
    if threat == "Healthy Usage Pattern": return
    subject = "Digital Behaviour Alert"
    body = f"Hello {name},\n\nYour recent behaviour analysis indicates:\nOverall Impact Score: {overall_score}\nThreat Classification: {threat}\n\nRecommendation:\nMaintain a balanced digital lifestyle.\n\nRegards,\nSocial Media Behaviour Analytics System"
    msg = MIMEText(body)
    msg['Subject'], msg['From'], msg['To'] = subject, "rajeswari3155@gmail.com", email
    try:
        server = smtplib.SMTP("smtp.gmail.com", 587)
        server.starttls()
        server.login("rajeswari3155@gmail.com", "ogwm nryf mara irkh")
        server.send_message(msg)
        server.quit()
        print("✅ Email Sent Successfully")
    except Exception as e: print("❌ Email Error:", e)

@app.route('/chatbot', methods=['POST'])
def chatbot():
    user_msg = request.json.get("message", "").lower()
    reply, redirect = "I'm here to help 😊", None
    if "platform" in user_msg: reply = "This platform analyzes behavioural, psychological, and emotional impact of social media usage."
    elif "result" in user_msg: reply, redirect = "Opening your results dashboard...", "/intelligence"
    elif "data" in user_msg: reply, redirect = "Opening dataset viewer...", "/data"
    elif "chart" in user_msg or "visual" in user_msg: reply, redirect = "Opening visualization center...", "/visualization"
    elif "metric" in user_msg or "performance" in user_msg: reply, redirect = "Opening algorithm performance dashboard...", "/metrics"
    elif "help" in user_msg or "how" in user_msg: reply = "Simple Steps 😊<br><br>1️⃣ Fill the Data Entry Form<br>2️⃣ View Your Impact Report<br>3️⃣ Explore Visualizations<br>4️⃣ Check Algorithm Performance"
    return {"reply": reply, "redirect": redirect}

if __name__ == '__main__':
    app.run(debug=True)