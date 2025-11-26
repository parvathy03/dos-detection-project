# app.py
from flask import Flask, render_template, request
import joblib
import numpy as np
import pandas as pd

app = Flask(__name__)

# Load the model and scaler when the server starts
print("Loading model and scaler...")
model = joblib.load('trained_model/dos_model.joblib')
scaler = joblib.load('trained_model/scaler.joblib')
print("Model loaded successfully!")

# Get the actual feature names that the model was trained on
# We need to use ALL features that were used during training, not just top 6
X_numeric_columns = joblib.load('trained_model/feature_names.joblib')  # We'll save this in training

# For the form, we'll still show only top 6 features, but send default values for others
top_feature_names = [
    'Total Fwd Packets',
    'Total Backward Packets', 
    'Total Length of Fwd Packets',
    'Total Length of Bwd Packets',
    'Flow Duration',
    'Flow IAT Mean'
]

@app.route('/')
def home():
    return render_template('dashboard.html', feature_names=top_feature_names)

@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Create a DataFrame with ALL features the model expects (78 features)
        # Start with default values (0.0) for all features
        feature_dict = {feature: 0.0 for feature in X_numeric_columns}
        
        # Update with the 6 features from the form
        for feature in top_feature_names:
            value = request.form.get(feature, '0.0')
            try:
                feature_dict[feature] = float(value)
            except ValueError:
                feature_dict[feature] = 0.0
        
        # Convert to DataFrame with correct column order
        input_df = pd.DataFrame([feature_dict])[X_numeric_columns]
        
        # Scale the features
        scaled_features = scaler.transform(input_df)
        
        # Make prediction
        prediction = model.predict(scaled_features)
        prediction_proba = model.predict_proba(scaled_features)
        
        # Map the prediction
        if prediction[0] == 0:
            output = "🟢 BENIGN TRAFFIC"
            confidence = prediction_proba[0][0] * 100
        else:
            output = "🔴 DOS ATTACK DETECTED!"
            confidence = prediction_proba[0][1] * 100
        
        result_text = f"{output} (Confidence: {confidence:.2f}%)"
        
    except Exception as e:
        result_text = f"Error: {str(e)}"
    
    return render_template('dashboard.html',
                         prediction_text=result_text,
                         feature_names=top_feature_names)

if __name__ == '__main__':
    app.run(debug=True)