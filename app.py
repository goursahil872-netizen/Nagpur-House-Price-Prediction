from flask import Flask, render_template, request, jsonify
import joblib
import numpy as np
import pandas as pd
import os
from datetime import datetime

app = Flask(__name__)

# Global variable to store the model
model = None

def load_model():
    """Load your trained ML model"""
    global model
    try:
        # Update this path to match your actual model filename
        model_path ='model.pkl'
        model = joblib.load(model_path)
        print("✅ Model loaded successfully!")
        return True
    except Exception as e:
        print(f"❌ Error loading model: {e}")
        return False

# Load model when app starts
model_loaded = load_model()

@app.route('/')
def home():
    return render_template('index.html', model_loaded=model_loaded)

@app.route('/predict', methods=['POST'])
def predict():
    if not model_loaded:
        return render_template('result.html', 
                             prediction_text="Error: Model not loaded. Please check the model file.",
                             error=True)

    try:
        # Get all form data
        form_data = request.form
        
        # Extract and convert features - ADJUST THESE BASED ON YOUR MODEL'S FEATURES!
        # This is the most important part - match your model's expected input features
        features = [
            float(form_data.get('square_footage', 0)),
            int(form_data.get('bedrooms', 0)),
            int(form_data.get('bathrooms', 0)),
            int(form_data.get('year_built', 2000)),
            float(form_data.get('lot_size', 0)),
            int(form_data.get('garage', 0)),
            int(form_data.get('stories', 1)),
            float(form_data.get('location_score', 5.0))
        ]
        
        # Create feature array - ensure this matches your model's training data order!
        feature_array = np.array([features])
        
        # Make prediction
        prediction = model.predict(feature_array)[0]
        
        # Format prediction
        formatted_prediction = f"${prediction:,.2f}"
        
        # Prepare features for display
        features_display = {
            'square_footage': f"{features[0]:,} sq ft",
            'bedrooms': features[1],
            'bathrooms': features[2],
            'year_built': features[3],
            'lot_size': f"{features[4]:,} sq ft",
            'garage': f"{features[5]} cars",
            'stories': features[6],
            'location_score': f"{features[7]}/10"
        }
        
        return render_template('result.html', 
                             prediction_text=formatted_prediction,
                             features=features_display,
                             error=False)

    except Exception as e:
        return render_template('result.html', 
                             prediction_text=f"Error: {str(e)}",
                             error=True)

@app.route('/api/predict', methods=['POST'])
def api_predict():
    """API endpoint for programmatic access"""
    if not model_loaded:
        return jsonify({"error": "Model not loaded"}), 500
    
    try:
        data = request.get_json()
        
        # Extract features from JSON - adjust based on your model
        features = [
            data['square_footage'],
            data['bedrooms'],
            data['bathrooms'],
            data['year_built'],
            data['lot_size'],
            data['garage'],
            data['stories'],
            data['location_score']
        ]
        
        feature_array = np.array([features])
        prediction = model.predict(feature_array)[0]
        
        return jsonify({
            "predicted_price": float(prediction),
            "currency": "USD",
            "timestamp": datetime.now().isoformat()
        })
    
    except Exception as e:
        return jsonify({"error": str(e)}), 400

@app.route('/health')
def health_check():
    return jsonify({
        "status": "healthy" if model_loaded else "error",
        "model_loaded": model_loaded,
        "timestamp": datetime.now().isoformat()
    })

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)