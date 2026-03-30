from flask import Flask, request, jsonify, render_template, send_file
from flask_cors import CORS
import pickle
import pandas as pd
import re
import os
import csv
from datetime import datetime

app = Flask(__name__)
CORS(app)

# ── CSV Feedback Log Setup ─────────────────────────────────────────────────────
FEEDBACK_CSV = "feedback_log.csv"

CSV_COLUMNS = [
    "timestamp",
    "tenure", "monthly_charges", "total_charges", "num_products",
    "contract_type", "payment_method", "internet_service",
    "online_security", "tech_support", "streaming_tv",
    "feedback_text",
    "sentiment_label", "sentiment_compound", "sentiment_confidence",
    "sentiment_method",          # NEW: which layer produced the final label
    "prediction", "churn_probability",
    "actual_label",
]

def _ensure_csv_header():
    if not os.path.exists(FEEDBACK_CSV):
        with open(FEEDBACK_CSV, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
            writer.writeheader()

def log_to_csv(input_data, feedback_text, sentiment_result, prediction, probability):
    _ensure_csv_header()
    row = {
        "timestamp":            datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S"),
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
        "feedback_text":        feedback_text,
        "sentiment_label":      sentiment_result.get("label", ""),
        "sentiment_compound":   sentiment_result.get("compound", ""),
        "sentiment_confidence": sentiment_result.get("confidence", ""),
        "sentiment_method":     sentiment_result.get("method", ""),
        "prediction":           prediction,
        "churn_probability":    round(probability, 4),
        "actual_label":         "",
    }
    with open(FEEDBACK_CSV, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
        writer.writerow(row)


# ── Load trained pipeline ──────────────────────────────────────────────────────
with open("churn_pipeline_v1.pkl", "rb") as f:
    model = pickle.load(f)

try:
    import shap
    SHAP_AVAILABLE = True
    xgb_clf        = model.named_steps["clf"]
    preprocessor   = model.named_steps["pre"]
    explainer      = shap.TreeExplainer(xgb_clf)
except Exception:
    SHAP_AVAILABLE = False


# ══════════════════════════════════════════════════════════════════════════════
#  HYBRID SENTIMENT ENGINE
# ══════════════════════════════════════════════════════════════════════════════

# ── Layer 1: VADER ─────────────────────────────────────────────────────────────
try:
    from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
    _vader        = SentimentIntensityAnalyzer()
    VADER_AVAILABLE = True
except ImportError:
    VADER_AVAILABLE = False

# ── Layer 2: Twitter-RoBERTa ───────────────────────────────────────────────────
ROBERTA_AVAILABLE = False
_roberta_pipeline = None

try:
    from transformers import pipeline as hf_pipeline
    _roberta_pipeline = hf_pipeline(
        "text-classification",
        model="cardiffnlp/twitter-roberta-base-sentiment-latest",
        top_k=None,           # return all 3 label scores
        truncation=True,
        max_length=512,
    )
    ROBERTA_AVAILABLE = True
    print("[HybridSentiment] Twitter-RoBERTa loaded OK")
except Exception as e:
    print(f"[HybridSentiment] RoBERTa not available: {e}")

# ── Layer 3: Domain keyword rules (telecom / churn specific) ───────────────────
DOMAIN_POSITIVE = [
    r"\bgreat\b", r"\bexcellent\b", r"\bamazing\b", r"\bhappy\b", r"\blove\b",
    r"\bperfect\b", r"\bfast\b", r"\breliable\b", r"\brecommend\b", r"\bsatisfied\b",
    r"\bawesome\b", r"\bfantastic\b", r"\bworth\b", r"\bimproved\b", r"\bquick\b",
    r"\bseamless\b", r"\binstant\b", r"\bflawless\b", r"\bresponsive\b", r"\bhelpful\b",
]
DOMAIN_NEGATIVE = [
    r"\bslow\b", r"\bterrible\b", r"\bworst\b", r"\bawful\b", r"\bfrustrat\w*\b",
    r"\bdisappoint\w*\b", r"\bcancel\b", r"\bleav\w*\b", r"\bexpensive\b",
    r"\bovercharg\w*\b", r"\boutage\b", r"\bdown\b", r"\bbroken\b", r"\bunreliable\b",
    r"\bstill waiting\b", r"\bno help\b", r"\bwasted\b", r"\bscam\b",
    r"\bcheat\w*\b", r"\bswitch\w*\b", r"\bshock\w*\b", r"\bunacceptable\b",
    r"\bignor\w*\b", r"\bnever again\b", r"\bno signal\b", r"\bdisconnect\w*\b",
]

# Strong churn-intent phrases (domain override)
CHURN_INTENT = [
    r"\bcancel\w*\b", r"\bswitching to\b", r"\bswitch provider\b",
    r"\bleaving\b", r"\bmoving to\b", r"\bgoing to\b.*\bcompetitor\b",
    r"\bnever coming back\b", r"\bfed up\b", r"\bquit\w*\b",
]

def _domain_score(text: str):
    """Returns (delta, found_churn_intent:bool, pos_hits, neg_hits)."""
    t = text.lower()
    pos  = sum(1 for p in DOMAIN_POSITIVE if re.search(p, t))
    neg  = sum(1 for n in DOMAIN_NEGATIVE if re.search(n, t))
    churn = any(re.search(c, t) for c in CHURN_INTENT)
    raw  = (pos - neg) * 0.08
    return max(-0.4, min(0.4, raw)), churn, pos, neg


# ── Layer 4: LLM fallback (Claude API via Anthropic) ──────────────────────────
LLM_AVAILABLE = False
try:
    import anthropic
    _anthropic_client = anthropic.Anthropic()   # reads ANTHROPIC_API_KEY from env
    LLM_AVAILABLE = True
    print("[HybridSentiment] Anthropic LLM fallback ready")
except Exception as e:
    print(f"[HybridSentiment] LLM fallback not available: {e}")

_LLM_SYSTEM = (
    "You are a sentiment classifier for telecom customer feedback. "
    "Respond with ONLY a JSON object — no extra text — with keys: "
    "label (Positive|Negative|Neutral), compound (-1.0 to 1.0), confidence (0.0 to 1.0). "
    "Be especially accurate with sarcasm, irony, and mixed emotions."
)

def _llm_sentiment(text: str) -> dict | None:
    """Call Claude API for ambiguous / low-confidence cases."""
    if not LLM_AVAILABLE:
        return None
    try:
        msg = _anthropic_client.messages.create(
            model="claude-sonnet-4-20250514",
            max_tokens=80,
            system=_LLM_SYSTEM,
            messages=[{"role": "user", "content": f'Classify this feedback: "{text}"'}],
        )
        import json
        raw = msg.content[0].text.strip()
        data = json.loads(raw)
        return {
            "compound":   float(data.get("compound", 0.0)),
            "label":      data.get("label", "Neutral"),
            "confidence": float(data.get("confidence", 0.7)),
            "pos": 1.0 if data.get("label") == "Positive" else 0.0,
            "neu": 1.0 if data.get("label") == "Neutral"  else 0.0,
            "neg": 1.0 if data.get("label") == "Negative" else 0.0,
        }
    except Exception as e:
        app.logger.warning(f"LLM sentiment failed: {e}")
        return None


# ── VADER helper ───────────────────────────────────────────────────────────────
def _vader_score(text: str) -> dict:
    if VADER_AVAILABLE:
        s = _vader.polarity_scores(text)
        compound = s["compound"]
        pos, neu, neg = s["pos"], s["neu"], s["neg"]
    else:
        t = text.lower()
        ph = sum(1 for p in DOMAIN_POSITIVE if re.search(p, t))
        nh = sum(1 for n in DOMAIN_NEGATIVE if re.search(n, t))
        total = ph + nh or 1
        pos = ph / total; neg = nh / total; neu = max(0.0, 1 - pos - neg)
        compound = (ph - nh) / max(total, 3) * 0.9

    label = "Positive" if compound >= 0.12 else ("Negative" if compound <= -0.12 else "Neutral")
    confidence = round(min(abs(compound) / 0.5, 1.0) * 0.5 + 0.3, 3)
    return {"compound": round(compound, 4), "label": label, "confidence": confidence,
            "pos": round(pos, 3), "neu": round(neu, 3), "neg": round(neg, 3)}


# ── RoBERTa helper ─────────────────────────────────────────────────────────────
_ROBERTA_MAP = {"positive": "Positive", "negative": "Negative", "neutral": "Neutral",
                "POSITIVE": "Positive", "NEGATIVE": "Negative", "NEUTRAL": "Neutral",
                "LABEL_0": "Negative", "LABEL_1": "Neutral", "LABEL_2": "Positive"}

def _roberta_score(text: str) -> dict | None:
    if not ROBERTA_AVAILABLE:
        return None
    try:
        results = _roberta_pipeline(text[:512])[0]   # list of {label, score}
        scores  = {_ROBERTA_MAP.get(r["label"], r["label"]): r["score"] for r in results}
        pos_s   = scores.get("Positive", 0.0)
        neg_s   = scores.get("Negative", 0.0)
        neu_s   = scores.get("Neutral",  0.0)
        compound = round(pos_s - neg_s, 4)
        label    = max(scores, key=scores.get)
        confidence = round(max(pos_s, neg_s, neu_s), 3)
        return {"compound": compound, "label": label, "confidence": confidence,
                "pos": round(pos_s, 3), "neu": round(neu_s, 3), "neg": round(neg_s, 3)}
    except Exception as e:
        app.logger.warning(f"RoBERTa inference failed: {e}")
        return None


# ── MASTER HYBRID FUNCTION ─────────────────────────────────────────────────────
#
#  Decision logic:
#  1. Run RoBERTa → if confidence >= ROBERTA_THRESHOLD → use it directly
#  2. VADER + domain boost calculated in parallel
#  3. If RoBERTa low-confidence but RoBERTa & VADER AGREE → weighted ensemble
#  4. If churn-intent domain keywords found → trust domain boost
#  5. All else → call LLM fallback; if LLM unavailable → ensemble of VADER+domain
#
ROBERTA_THRESHOLD = 0.65   # use RoBERTa alone above this confidence
ENSEMBLE_WEIGHTS  = {"roberta": 0.55, "vader": 0.25, "domain": 0.20}

def analyze_sentiment(text: str) -> dict:
    if not text or not text.strip():
        return {"compound": 0.0, "label": "Neutral", "confidence": 0.5,
                "pos": 0.0, "neu": 1.0, "neg": 0.0, "method": "empty"}

    # ── Layer 2: RoBERTa ──────────────────────────────────────────────────────
    roberta = _roberta_score(text)

    # Fast path: RoBERTa is confident
    if roberta and roberta["confidence"] >= ROBERTA_THRESHOLD:
        roberta["method"] = "roberta"
        return roberta

    # ── Layer 1: VADER ────────────────────────────────────────────────────────
    vader = _vader_score(text)

    # ── Layer 3: Domain rules ─────────────────────────────────────────────────
    domain_delta, churn_intent, pos_hits, neg_hits = _domain_score(text)
    domain_compound = max(-1.0, min(1.0, vader["compound"] + domain_delta))
    domain_label    = ("Positive" if domain_compound >= 0.12
                       else ("Negative" if domain_compound <= -0.12 else "Neutral"))

    # Agreement check: RoBERTa + VADER agree → weighted ensemble (no LLM needed)
    if roberta and roberta["label"] == vader["label"]:
        w_r = ENSEMBLE_WEIGHTS["roberta"]
        w_v = ENSEMBLE_WEIGHTS["vader"]
        w_d = ENSEMBLE_WEIGHTS["domain"]
        compound = round(
            w_r * roberta["compound"] +
            w_v * vader["compound"] +
            w_d * domain_compound,
            4
        )
        label      = roberta["label"]          # both agree → same label
        confidence = round(
            w_r * roberta["confidence"] +
            w_v * vader["confidence"] +
            0.6 * w_d,
            3
        )
        return {"compound": compound, "label": label, "confidence": confidence,
                "pos": round(w_r*roberta["pos"] + w_v*vader["pos"], 3),
                "neu": round(w_r*roberta["neu"] + w_v*vader["neu"], 3),
                "neg": round(w_r*roberta["neg"] + w_v*vader["neg"], 3),
                "method": "ensemble_agree"}

    # Strong churn-intent domain signal (cancel/switch/leaving etc.)
    if churn_intent:
        return {"compound": round(domain_compound - 0.15, 4),
                "label": "Negative",
                "confidence": 0.82,
                "pos": 0.05, "neu": 0.10, "neg": 0.85,
                "method": "domain_churn_intent"}

    # ── Layer 4: LLM fallback for genuinely ambiguous text ────────────────────
    llm = _llm_sentiment(text)
    if llm:
        llm["method"] = "llm_fallback"
        return llm

    # ── Final fallback: VADER + domain ensemble (no RoBERTa, no LLM) ─────────
    compound   = round(0.6 * vader["compound"] + 0.4 * domain_compound, 4)
    label      = ("Positive" if compound >= 0.12
                  else ("Negative" if compound <= -0.12 else "Neutral"))
    confidence = round(min(abs(compound) / 0.5, 1.0) * 0.55 + 0.35, 3)
    return {"compound": compound, "label": label, "confidence": confidence,
            "pos": round(vader["pos"], 3), "neu": round(vader["neu"], 3),
            "neg": round(vader["neg"], 3), "method": "vader_domain_fallback"}


# ══════════════════════════════════════════════════════════════════════════════
#  ROUTES
# ══════════════════════════════════════════════════════════════════════════════

@app.route("/")
def home():
    return render_template("index.html")


@app.route("/sentiment", methods=["POST"])
def sentiment():
    """Live sentiment endpoint — called as the user types feedback."""
    data   = request.json or {}
    text   = data.get("feedback", "")
    result = analyze_sentiment(text)
    return jsonify(result)


@app.route("/predict", methods=["POST"])
def predict():
    data          = request.json
    feedback_text = data.pop("feedback", "")

    # ── Hybrid sentiment ──────────────────────────────────────────────────────
    sentiment_result = analyze_sentiment(feedback_text)
    sentiment_score  = sentiment_result["compound"]

    df = pd.DataFrame([data])

    # ── Model prediction ──────────────────────────────────────────────────────
    try:
        df_with_sent                 = df.copy()
        df_with_sent["sentiment_score"] = sentiment_score
        pred      = model.predict(df_with_sent)[0]
        pred_prob = float(model.predict_proba(df_with_sent)[0][1])
    except Exception:
        pred      = model.predict(df)[0]
        pred_prob = float(model.predict_proba(df)[0][1])

    prediction_label = "Churn" if pred == 1 else "No Churn"

    # ── CSV logging ───────────────────────────────────────────────────────────
    try:
        log_to_csv(
            input_data=data,
            feedback_text=feedback_text,
            sentiment_result=sentiment_result,
            prediction=prediction_label,
            probability=pred_prob,
        )
    except Exception as csv_err:
        app.logger.warning(f"CSV logging failed: {csv_err}")

    # ── SHAP explainability ───────────────────────────────────────────────────
    if SHAP_AVAILABLE:
        X_trans      = model.named_steps["pre"].transform(df)
        shap_values  = explainer.shap_values(X_trans)[0]
        cat_cols     = model.named_steps["pre"].transformers_[1][1]["ohe"].get_feature_names_out(
                           model.named_steps["pre"].transformers_[1][2])
        num_cols     = model.named_steps["pre"].transformers_[0][2]
        all_features = list(num_cols) + list(cat_cols)
        feature_importances = {k: float(v) for k, v in zip(all_features, shap_values)}
    else:
        feature_importances = {col: 0 for col in df.columns}

    # Sentiment contribution to churn (negative sentiment → higher churn risk)
    feature_importances["Customer Sentiment"] = round(-sentiment_score * 0.15, 4)

    return jsonify({
        "prediction":        prediction_label,
        "probability":       pred_prob,
        "importances":       feature_importances,
        "sentiment":         sentiment_result,
        "sentiment_method":  sentiment_result.get("method", "unknown"),
    })


@app.route("/feedback/download", methods=["GET"])
def download_feedback():
    _ensure_csv_header()
    return send_file(FEEDBACK_CSV, mimetype="text/csv",
                     as_attachment=True, download_name="feedback_log.csv")


@app.route("/feedback/stats", methods=["GET"])
def feedback_stats():
    _ensure_csv_header()
    try:
        df = pd.read_csv(FEEDBACK_CSV)
        stats = {
            "total_records":      len(df),
            "churn_count":        int((df["prediction"] == "Churn").sum()),
            "no_churn_count":     int((df["prediction"] == "No Churn").sum()),
            "sentiment_counts":   df["sentiment_label"].value_counts().to_dict(),
            "avg_churn_prob":     round(df["churn_probability"].mean(), 4) if len(df) else 0,
            "labeled_count":      int(df["actual_label"].notna().sum()),
            # NEW: breakdown of which sentiment layer fired
            "sentiment_methods":  df["sentiment_method"].value_counts().to_dict()
                                  if "sentiment_method" in df.columns else {},
        }
    except Exception as e:
        stats = {"error": str(e)}
    return jsonify(stats)


@app.route("/health", methods=["GET"])
def health():
    """Quick status check — tells you which layers are active."""
    return jsonify({
        "status":           "ok",
        "vader":            VADER_AVAILABLE,
        "roberta":          ROBERTA_AVAILABLE,
        "llm_fallback":     LLM_AVAILABLE,
        "shap":             SHAP_AVAILABLE,
        "roberta_threshold": ROBERTA_THRESHOLD,
        "ensemble_weights": ENSEMBLE_WEIGHTS,
    })


if __name__ == "__main__":
    _ensure_csv_header()
    app.run(debug=True)