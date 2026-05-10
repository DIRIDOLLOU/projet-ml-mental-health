from flask import Flask, request, jsonify, send_from_directory
import joblib, numpy as np, json

app = Flask(__name__)

# Chargement du modèle et des infos features
model = joblib.load('../models/rf_model.joblib')

with open('../src/model_info.json', 'r') as f:
    model_info = json.load(f)

FEATURES = model_info['feature_names']
DEFAULTS = model_info['defaults']

@app.route('/')
def index():
    return send_from_directory('.', 'formulaire.html')

@app.route('/predict', methods=['POST'])
def predict():
    data = request.json
    input_values = [data.get(col, DEFAULTS[col]) for col in FEATURES]
    X = np.array(input_values).reshape(1, -1)
    prediction = int(model.predict(X)[0])
    proba = float(model.predict_proba(X)[0][prediction])
    return jsonify({'prediction': prediction, 'confidence': round(proba * 100)})

if __name__ == '__main__':
    app.run(debug=True)