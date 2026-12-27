import os
import joblib
import numpy as np
import pandas as pd
from datetime import datetime, timezone
from flask import Flask, request, jsonify, render_template
from flask_sqlalchemy import SQLAlchemy
from google import genai

app = Flask(__name__)

# --- Database Configurations ---
app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///predictions.db'
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False
db = SQLAlchemy(app)

# Updated Database Schema explicitly matching all metrics from the image dataset
class PredictionLog(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    timestamp = db.Column(db.DateTime, default=lambda: datetime.now(timezone.utc))
    
    student_id = db.Column(db.String(50))
    age = db.Column(db.Integer)
    gender = db.Column(db.String(20))
    course = db.Column(db.String(100))
    year_of_study = db.Column(db.String(20))
    cgpa_4pt = db.Column(db.Float)
    sleep_hours = db.Column(db.Integer)
    study_hours = db.Column(db.Integer)
    physical_activity_days = db.Column(db.Integer)
    on_campus = db.Column(db.String(5))
    part_time_job = db.Column(db.String(5))
    financial_stress = db.Column(db.String(20))
    social_support = db.Column(db.String(20))
    history_depression = db.Column(db.String(5))
    history_anxiety = db.Column(db.String(5))
    history_panic_attacks = db.Column(db.String(5))
    seek_treatment = db.Column(db.String(5))
    
    # Outputs matching model metrics
    predicted_group = db.Column(db.String(50))
    predicted_score = db.Column(db.Integer)

with app.app_context():
    db.create_all()

# --- Machine Learning Model Pipeline Global Handlers ---
model_pipeline = None
num_cols = []
cat_cols = []
le_rg_classes = None

def load_artifacts():
    global model_pipeline, num_cols, cat_cols, le_rg_classes
    model_path = "mental_health_model_artifacts.pkl"
    if os.path.exists(model_path):
        artifacts = joblib.load(model_path)
        model_pipeline = artifacts['pipeline']
        num_cols = artifacts['num_cols']
        cat_cols = artifacts['cat_cols']
        le_rg_classes = artifacts['le_rg_classes']
        print("Model and preprocessing artifacts successfully initialized.")
    else:
        print(f"CRITICAL ERROR: {model_path} not found.")

load_artifacts()

# --- Initialize Gemini GenAI Client ---
try:
    GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
    if not GEMINI_API_KEY:
        raise ValueError("GEMINI_API_KEY environment variable is not set")
    ai_client = genai.Client(api_key=GEMINI_API_KEY)
    print("Gemini client initialized successfully.")
except Exception as e:
    print(f"LLM Initialization Warning: {e}")
    ai_client = None

# --- Application Web Routes ---
@app.route('/', methods=['GET'])
def index():
    try:
        return render_template('index.html')
    except Exception as e:
        return f"Template Error: Make sure 'index.html' is inside a folder named 'templates'. Details: {str(e)}", 500

@app.route('/predict', methods=['POST'])
def predict():
    if model_pipeline is None:
        return jsonify({"error": "Machine Learning model is not initialized on the server."}), 500
    try:
        json_data = request.get_json(force=True)
        if not json_data:
            return jsonify({"error": "Empty payload received."}), 400
            
        if isinstance(json_data, dict):
            json_data = [json_data]
            
        input_df = pd.DataFrame(json_data)
        
        # Safe pipeline features alignment mapping 
        # (Translates front-end key formats to back-end features array safely)
        if 'physical_activity_days_per_week' in input_df.columns:
            input_df['physical_activity_days'] = input_df['physical_activity_days_per_week']
            
        for col in num_cols:
            if col in input_df.columns:
                input_df[col] = pd.to_numeric(input_df[col], errors='coerce').fillna(0)
            else:
                input_df[col] = 0
                
        for col in cat_cols:
            if col in input_df.columns:
                input_df[col] = input_df[col].astype(str).fillna("Unknown")
            else:
                input_df[col] = "Unknown"
                
        processed_df = input_df[num_cols + cat_cols]
        raw_predictions = model_pipeline.predict(processed_df)
        
        output_results = []
        for i in range(len(processed_df)):
            record_prediction = {}
            
            if raw_predictions.ndim > 1 and raw_predictions.shape[1] == 2:
                rg_encoded_val = int(raw_predictions[i, 0])
                rs_val = int(raw_predictions[i, 1])
                
                if le_rg_classes is not None and rg_encoded_val < len(le_rg_classes):
                    record_prediction['predicted_risk_group'] = str(le_rg_classes[rg_encoded_val])
                else:
                    record_prediction['predicted_risk_group'] = rg_encoded_val
                record_prediction['predicted_risk_score'] = rs_val
            else:
                val = raw_predictions[i]
                record_prediction['prediction'] = int(val) if isinstance(val, (np.integer, int)) else float(val)
                
            output_results.append(record_prediction)
            
            # Save fully auditable metrics profile matching your picture dataset schema
            try:
                log_entry = PredictionLog(
                    student_id=str(input_df.loc[i, 'student_id']) if 'student_id' in input_df.columns else "Unknown",
                    age=int(input_df.loc[i, 'age']) if 'age' in input_df.columns else None,
                    gender=str(input_df.loc[i, 'gender']) if 'gender' in input_df.columns else "Unknown",
                    course=str(input_df.loc[i, 'course']) if 'course' in input_df.columns else "Unknown",
                    year_of_study=str(input_df.loc[i, 'year_of_study']) if 'year_of_study' in input_df.columns else "Unknown",
                    cgpa_4pt=float(input_df.loc[i, 'cgpa_4pt']) if 'cgpa_4pt' in input_df.columns else None,
                    sleep_hours=int(input_df.loc[i, 'sleep_hours']) if 'sleep_hours' in input_df.columns else None,
                    study_hours=int(input_df.loc[i, 'study_hours']) if 'study_hours' in input_df.columns else None,
                    physical_activity_days=int(input_df.loc[i, 'physical_activity_days_per_week']) if 'physical_activity_days_per_week' in input_df.columns else None,
                    on_campus=str(input_df.loc[i, 'on_campus']) if 'on_campus' in input_df.columns else "No",
                    part_time_job=str(input_df.loc[i, 'part_time_job']) if 'part_time_job' in input_df.columns else "No",
                    financial_stress=str(input_df.loc[i, 'financial_stress']) if 'financial_stress' in input_df.columns else "Unknown",
                    social_support=str(input_df.loc[i, 'social_support']) if 'social_support' in input_df.columns else "Unknown",
                    history_depression=str(input_df.loc[i, 'depression']) if 'depression' in input_df.columns else "No",
                    history_anxiety=str(input_df.loc[i, 'anxiety']) if 'anxiety' in input_df.columns else "No",
                    history_panic_attacks=str(input_df.loc[i, 'panic_attack']) if 'panic_attack' in input_df.columns else "No",
                    seek_treatment=str(input_df.loc[i, 'seek_treatment']) if 'seek_treatment' in input_df.columns else "No",
                    predicted_group=str(record_prediction.get('predicted_risk_group', record_prediction.get('prediction', 'Unknown'))),
                    predicted_score=record_prediction.get('predicted_risk_score', None)
                )
                db.session.add(log_entry)
                db.session.commit()
            except Exception as db_err:
                print(f"Database logging warning: {str(db_err)}")
            
        return jsonify({"status": "success", "results": output_results})
    except Exception as e:
        return jsonify({"error": f"An error occurred during prediction processing: {str(e)}"}), 400

# --- Secure, Thread-Safe LLM Integration Endpoint ---
@app.route('/generate-advice', methods=['POST'])
def generate_advice():
    if ai_client is None:
        return jsonify({"error": "LLM client is not initialized or configured on the server."}), 500
    try:
        data = request.get_json(force=True) or {}
        age = data.get('age', 'Not specified')
        gender = data.get('gender', 'Not specified')
        risk_group = data.get('predicted_risk_group', 'Unknown Risk Category')
        risk_score = data.get('predicted_risk_score', 'Not specified')

        prompt = f"""
        You are a compassionate, professional university mental health support assistant. 
        A student has just completed a screening questionnaire with the following results:
        - Age: {age}
        - Gender: {gender}
        - Predicted Risk Category: {risk_group}
        - Severity Score: {risk_score}

        Provide 3 specific, encouraging, actionable self-care or coping strategies tailored to their profile. 
        Keep the response concise, constructive, and empathetic. 
        Always include a supportive disclaimer urging them to connect with university counseling services if they need formal support.
        """

        response = ai_client.models.generate_content(
            model='gemini-2.5-flash',
            contents=prompt,
        )
        return jsonify({"status": "success", "personalized_advice": response.text})
    except Exception as e:
        return jsonify({"error": f"Failed to generate LLM advice: {str(e)}"}), 500

@app.route('/health', methods=['GET'])
def health_check():
    return jsonify({
        "status": "healthy",
        "model_loaded": model_pipeline is not None,
        "llm_loaded": ai_client is not None
    }), 200

if __name__ == '__main__':
    from waitress import serve
    print("Starting production WSGI server on http://localhost:5000...")
    serve(app, host='0.0.0.0', port=5000)