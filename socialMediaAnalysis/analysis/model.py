from analysis.model import *
from analysis.ml_model import predict_impact

# ✅ IMPACT INTELLIGENCE ENGINE

def analyze_sentiment(text):

    text = text.lower()

    negative_words = ['stress', 'anxious', 'tired', 'overwhelmed', 'bad', 'sad']
    positive_words = ['happy', 'relaxed', 'good', 'enjoy', 'fine', 'great']

    if any(word in text for word in negative_words):
        return "Negative"

    elif any(word in text for word in positive_words):
        return "Positive"

    else:
        return "Neutral"


# ✅ Behavioural Impact Score
def behavioural_score(screen_time, sleep_hours, physical_activity, engagement):

    score = 0

    if screen_time > 7:
        score += 40
    elif screen_time > 4:
        score += 25
    else:
        score += 10

    if sleep_hours < 6:
        score += 30
    elif sleep_hours < 7:
        score += 20
    else:
        score += 5

    if physical_activity < 30:
        score += 25
    else:
        score += 10

    if engagement == "High":
        score += 20
    elif engagement == "Medium":
        score += 10

    return score


# ✅ Psychological Impact Score
def psychological_score(anxiety, sentiment, comparison, validation):

    score = 0

    if anxiety == "High":
        score += 40
    elif anxiety == "Medium":
        score += 25
    else:
        score += 10

    if sentiment == "Negative":
        score += 35
    elif sentiment == "Neutral":
        score += 15

    if comparison == "Yes":
        score += 15

    if validation == "Yes":
        score += 15

    return score


# ✅ Emotional Impact Score
def emotional_score(sentiment, engagement):

    score = 0

    if sentiment == "Negative":
        score += 50
    elif sentiment == "Neutral":
        score += 25
    else:
        score += 10

    if engagement == "High":
        score += 20

    return score


# ✅ Score → Category Converter
def category(score):

    if score >= 70:
        return "High Impact"
    elif score >= 40:
        return "Moderate Impact"
    else:
        return "Low Impact"


# ✅ Threat Classification Engine 🔥

def threat_level(overall_score):

    if overall_score >= 70:
        return "Digital Dependency Risk"

    elif overall_score >= 40:
        return "Behavioural Risk"

    else:
        return "Healthy Usage Pattern"