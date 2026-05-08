from flask import Flask, request, render_template, jsonify
import joblib
import os
import numpy as np
from collections import Counter
from feature_extraction import extract_features

app = Flask(__name__)

# --- 1. Load the Trained Model ---
# Ensure 'best_model.pkl' is in the same folder
if os.path.exists('best_model.pkl'):
    model = joblib.load('best_model.pkl')
else:
    print("WARNING: 'best_model.pkl' not found. Run train_models.py first!")
    model = None

# --- 2. Route: Landing Page ---
@app.route('/')
def home():
    return render_template('home.html')

# --- 3. Route: Dashboard (Metrics) ---
@app.route('/dashboard')
def dashboard():
    # Check if we have training data stats
    if os.path.exists('Y_data.npy'):
        try:
            y = np.load('Y_data.npy')
            total_files = len(y)
            counts = Counter(y)
            
            # CRITICAL FIX: Convert NumPy types to standard Python types for JSON
            labels = [str(k) for k in counts.keys()]
            values = [int(v) for v in counts.values()]
        except Exception as e:
            print(f"Error reading dataset: {e}")
            total_files = 0
            labels, values = [], []
    else:
        total_files = 0
        labels, values = [], []

    return render_template('dashboard.html', 
                           total=total_files, 
                           labels=labels, 
                           values=values)

# --- 4. Route: Detector (Live & Upload) ---
@app.route('/detector', methods=['GET', 'POST'])
def detector():
    if request.method == 'POST':
        file = None
        
        # Check if file is in request
        if 'file' in request.files:
            file = request.files['file']

        if file and file.filename != '':
            # Save file temporarily
            temp_path = "temp_upload.wav"
            file.save(temp_path)
            
            result = None
            try:
                # Extract features
                features = extract_features(temp_path)
                
                if features is not None:
                    # Reshape for model (1 sample, N features)
                    features = features.reshape(1, -1)
                    
                    # Predict
                    if model:
                        prediction = model.predict(features)[0]
                        result = prediction.upper()
                    else:
                        result = "MODEL_ERROR"
                else:
                    result = "Start/End Silence" # Audio might be too short/silent
                    
            except Exception as e:
                print(f"Prediction Error: {e}")
                result = "Error"
            
            # Clean up temp file
            if os.path.exists(temp_path):
                os.remove(temp_path)

            # --- HANDLE RESPONSE TYPE ---
            # If the request came from JavaScript (Live Recorder), return JSON
            if 'application/json' in request.headers.get('Accept', ''):
                return jsonify({'emotion': result})
            
            # If the request came from standard HTML Form, reload page
            return render_template('detector.html', prediction_text=result)

    return render_template('detector.html')

# --- 5. Route: About Page ---
@app.route('/about')
def about():
    return render_template('about.html')

if __name__ == "__main__":
    app.run(debug=True)