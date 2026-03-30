from flask import Flask, request, jsonify, render_template
from flask_cors import CORS
import pickle
import pandas as pd
import re
import os
import csv
from datetime import datetime

app = Flask(__name__)
CORS(app)

# ── CSV Feedback Log Setup ────────────────────────────────────────────────────
FEEDBACK_CSV = "feedback_log.csv"

# Columns in the order they'll appear in the CSV
CSV_COLUMNS = [
    "timestamp",
    # Input features
    "tenure", "monthly_charges", "total_charges", "num_products",
    "contract_type", "payment_method", "internet_service",
    "online_security", "tech_support", "streaming_tv",
    # Feedback text
    "feedback_text",
    # Sentiment analysis results
    "sentiment_label", "sentiment_compound", "sentiment_confidence",
    # Model prediction results
    "prediction", "churn_probability",
    # Optional: user-confirmed actual label (filled later for retraining)
    "actual_label",
]

def _ensure_csv_header():
    """Create the CSV with headers if it doesn't already exist."""
    if not os.path.exists(FEEDBACK_CSV):
        with open(FEEDBACK_CSV, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
            writer.writeheader()

def log_to_csv(input_data: dict, feedback_text: str,
               sentiment_result: dict, prediction: str, probability: float):
    """Append one prediction + feedback row to the CSV log."""
    _ensure_csv_header()

    row = {
        "timestamp":            datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S"),
        # Input features (use .get so missing keys don't crash)
        "tenure":               input_data.get("tenure", ""),
        "monthly_charges":      input_data.get("monthly_charges", ""),
        "total_charges":        input_data.get("total_charges", ""),
        "num_products":         input_data.get("num_products", ""),
        "contract_type":        input_data.get("contract_type", ""),
        "payment_method":       input_data.get("payment_method", ""),
        "internet_service":     input_data.get("internet_service", ""),
        "online_security":      input_data.get("online_security", ""),
        "tech_support":         input_data.get("tech_support", ""),
        "streaming_tv":         input_data.get("streaming_tv", ""),
        # Feedback
        "feedback_text":        feedback_text,
        # Sentiment
        "sentiment_label":      sentiment_result.get("label", ""),
        "sentiment_compound":   sentiment_result.get("compound", ""),
        "sentiment_confidence": sentiment_result.get("confidence", ""),
        # Prediction
        "prediction":           prediction,
        "churn_probability":    round(probability, 4),
        # Actual label left blank — to be filled manually for retraining
        "actual_label":         "",
    }

    with open(FEEDBACK_CSV, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
        writer.writerow(row)


# ── Load trained pipeline ─────────────────────────────────────────────────────
with open("churn_pipeline_v1.pkl", "rb") as f:
    model = pickle.load(f)

# Optional SHAP explainability
try:
    import shap
    SHAP_AVAILABLE = True
    xgb_clf = model.named_steps['clf']
    preprocessor = model.named_steps['pre']
    explainer = shap.TreeExplainer(xgb_clf)
except:
    SHAP_AVAILABLE = False

# ── Sentiment Analysis (VADER + rule-based fallback) ──────────────────────────
try:
    from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
    _vader = SentimentIntensityAnalyzer()
    VADER_AVAILABLE = True
except ImportError:
    VADER_AVAILABLE = False

DOMAIN_POSITIVE = [
    r'\bgreat\b', r'\bexcellent\b', r'\bamazing\b', r'\bhappy\b', r'\blove\b',
    r'\bperfect\b', r'\bfast\b', r'\breliable\b', r'\brecommend\b', r'\bsatisfied\b',
    r'\bawesome\b', r'\bfantastic\b', r'\bworth\b', r'\bimproved\b', r'\bquick\b',
]
DOMAIN_NEGATIVE = [
    r'\bslow\b', r'\bterrible\b', r'\bworst\b', r'\bawful\b', r'\bfrustrat\w*\b',
    r'\bdisappoint\w*\b', r'\bcancel\b', r'\bleav\w*\b', r'\bexpensive\b', r'\bovercharg\w*\b',
    r'\boutage\b', r'\bdown\b', r'\bbroken\b', r'\bunreliable\b', r'\bstill waiting\b',
    r'\bno help\b', r'\bwasted\b', r'\bscam\b', r'\bcheat\w*\b', r'\bswitch\w*\b',
]

def _domain_boost(text: str) -> float:
    t = text.lower()
    pos = sum(1 for p in DOMAIN_POSITIVE if re.search(p, t))
    neg = sum(1 for n in DOMAIN_NEGATIVE if re.search(n, t))
    raw = (pos - neg) * 0.06
    return max(-0.3, min(0.3, raw))

def analyze_sentiment(text: str) -> dict:
    if not text or not text.strip():
        return {"compound": 0.0, "label": "Neutral", "confidence": 0.5,
                "pos": 0.0, "neu": 1.0, "neg": 0.0}

    if VADER_AVAILABLE:
        scores = _vader.polarity_scores(text)
        compound = scores['compound']
        pos, neu, neg = scores['pos'], scores['neu'], scores['neg']
    else:
        t = text.lower()
        pos_hits = sum(1 for p in DOMAIN_POSITIVE if re.search(p, t))
        neg_hits = sum(1 for n in DOMAIN_NEGATIVE if re.search(n, t))
        total = pos_hits + neg_hits or 1
        pos = pos_hits / total
        neg = neg_hits / total
        neu = max(0.0, 1.0 - pos - neg)
        compound = (pos_hits - neg_hits) / max(total, 3) * 0.9

    boost = _domain_boost(text)
    compound = max(-1.0, min(1.0, compound + boost))

    if compound >= 0.12:
        label = "Positive"
    elif compound <= -0.12:
        label = "Negative"
    else:
        label = "Neutral"

    confidence = round(min(abs(compound) / 0.5, 1.0) * 0.6 + 0.4, 3)

    return {
        "compound":   round(compound, 4),
        "label":      label,
        "confidence": confidence,
        "pos":        round(pos, 3),
        "neu":        round(neu, 3),
        "neg":        round(neg, 3),
    }


# ── Routes ────────────────────────────────────────────────────────────────────

@app.route("/")
def home():
    return render_template("index.html")


@app.route("/sentiment", methods=["POST"])
def sentiment():
    """Standalone sentiment endpoint — called live as user types."""
    data = request.json or {}
    text = data.get("feedback", "")
    result = analyze_sentiment(text)
    return jsonify(result)


@app.route("/predict", methods=["POST"])
def predict():
    data = request.json
    feedback_text = data.pop("feedback", "")

    # ── Sentiment ────────────────────────────────────────────────────────────
    sentiment_result = analyze_sentiment(feedback_text)
    sentiment_score  = sentiment_result["compound"]

    df = pd.DataFrame([data])

    # ── Model prediction ─────────────────────────────────────────────────────
    try:
        df_with_sent = df.copy()
        df_with_sent["sentiment_score"] = sentiment_score
        pred      = model.predict(df_with_sent)[0]
        pred_prob = float(model.predict_proba(df_with_sent)[0][1])
    except Exception:
        pred      = model.predict(df)[0]
        pred_prob = float(model.predict_proba(df)[0][1])

    prediction_label = "Churn" if pred == 1 else "No Churn"

    # ── Log to CSV ───────────────────────────────────────────────────────────
    try:
        log_to_csv(
            input_data=data,
            feedback_text=feedback_text,
            sentiment_result=sentiment_result,
            prediction=prediction_label,
            probability=pred_prob,
        )
    except Exception as csv_err:
        # Never let CSV logging break the prediction response
        app.logger.warning(f"CSV logging failed: {csv_err}")

    # ── SHAP ─────────────────────────────────────────────────────────────────
    if SHAP_AVAILABLE:
        X_trans = model.named_steps['pre'].transform(df)
        shap_values = explainer.shap_values(X_trans)[0]
        cat_cols = model.named_steps['pre'].transformers_[1][1]['ohe'].get_feature_names_out(
            model.named_steps['pre'].transformers_[1][2]
        )
        num_cols = model.named_steps['pre'].transformers_[0][2]
        all_features = list(num_cols) + list(cat_cols)
        feature_importances = {k: float(v) for k, v in zip(all_features, shap_values)}
        feature_importances["Customer Sentiment"] = round(-sentiment_score * 0.15, 4)
    else:
        feature_importances = {col: 0 for col in df.columns}
        feature_importances["Customer Sentiment"] = round(-sentiment_score * 0.15, 4)

    return jsonify({
        "prediction":  prediction_label,
        "probability": pred_prob,
        "importances": feature_importances,
        "sentiment":   sentiment_result,
    })


@app.route("/feedback/download", methods=["GET"])
def download_feedback():
    """Download the feedback CSV directly from the browser."""
    from flask import send_file
    _ensure_csv_header()
    return send_file(
        FEEDBACK_CSV,
        mimetype="text/csv",
        as_attachment=True,
        download_name="feedback_log.csv",
    )


@app.route("/feedback/stats", methods=["GET"])
def feedback_stats():
    """Quick summary stats on collected feedback (useful for monitoring)."""
    _ensure_csv_header()
    try:
        df = pd.read_csv(FEEDBACK_CSV)
        stats = {
            "total_records":    len(df),
            "churn_count":      int((df["prediction"] == "Churn").sum()),
            "no_churn_count":   int((df["prediction"] == "No Churn").sum()),
            "sentiment_counts": df["sentiment_label"].value_counts().to_dict(),
            "avg_churn_prob":   round(df["churn_probability"].mean(), 4) if len(df) else 0,
            "labeled_count":    int(df["actual_label"].notna().sum()),
        }
    except Exception as e:
        stats = {"error": str(e)}
    return jsonify(stats)


if __name__ == "__main__":
    _ensure_csv_header()   # pre-create the file with headers on startup
    app.run(debug=True)