from flask import Flask, request, jsonify, render_template
from flask_cors import CORS
import pickle
import pandas as pd

app = Flask(__name__)
CORS(app)

# Load trained pipeline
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

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    data = request.json
    df = pd.DataFrame([data])

    # Make prediction
    pred = model.predict(df)[0]
    pred_prob = float(model.predict_proba(df)[0][1])  # convert to Python float

    # SHAP feature importance or dummy values
    if SHAP_AVAILABLE:
        X_trans = model.named_steps['pre'].transform(df)
        shap_values = explainer.shap_values(X_trans)[0]
        cat_cols = model.named_steps['pre'].transformers_[1][1]['ohe'].get_feature_names_out(
            model.named_steps['pre'].transformers_[1][2]
        )
        num_cols = model.named_steps['pre'].transformers_[0][2]
        all_features = list(num_cols) + list(cat_cols)
        feature_importances = {k: float(v) for k,v in zip(all_features, shap_values)}
    else:
        feature_importances = {col: 0 for col in df.columns}

    return jsonify({
        "prediction": "Churn" if pred==1 else "No Churn",
        "probability": pred_prob,
        "importances": feature_importances
    })

if __name__ == "__main__":
    app.run(debug=True)