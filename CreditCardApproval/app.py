import os
import joblib
import pandas as pd
import numpy as np
import json
from flask import Flask, render_template, request, redirect, url_for, session, jsonify, flash
from werkzeug.security import generate_password_hash, check_password_hash
from database import db, User, PredictionHistory
from functools import wraps

app = Flask(__name__)
app.config['SECRET_KEY'] = 'supersecretkey_for_credit_card_app'
app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///app.db'
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False

db.init_app(app)

# Create Database tables
with app.app_context():
    db.create_all()

# Load Models
try:
    model = joblib.load('model.pkl')
    scaler = joblib.load('scaler.pkl')
    encoders = joblib.load('encoder.pkl')
except:
    print("Warning: Model files not found. Please train the model first.")
    model, scaler, encoders = None, None, None

def login_required(f):
    @wraps(f)
    def decorated_function(*args, **kwargs):
        if 'user_id' not in session:
            flash('Please log in to access this page.', 'warning')
            return redirect(url_for('login'))
        return f(*args, **kwargs)
    return decorated_function

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/register', methods=['GET', 'POST'])
def register():
    if request.method == 'POST':
        username = request.form.get('username')
        email = request.form.get('email')
        password = request.form.get('password')
        
        user_exists = User.query.filter_by(username=username).first()
        if user_exists:
            flash('Username already exists.', 'danger')
            return redirect(url_for('register'))
            
        hashed_pw = generate_password_hash(password, method='pbkdf2:sha256')
        new_user = User(username=username, email=email, password_hash=hashed_pw)
        db.session.add(new_user)
        db.session.commit()
        
        flash('Registration successful. Please log in.', 'success')
        return redirect(url_for('login'))
        
    return render_template('register.html')

@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        username = request.form.get('username')
        password = request.form.get('password')
        
        user = User.query.filter_by(username=username).first()
        if user and check_password_hash(user.password_hash, password):
            session['user_id'] = user.id
            session['username'] = user.username
            flash('Login successful.', 'success')
            return redirect(url_for('dashboard'))
        else:
            flash('Invalid username or password.', 'danger')
            
    return render_template('login.html')

@app.route('/logout')
def logout():
    session.clear()
    flash('You have been logged out.', 'info')
    return redirect(url_for('login'))

@app.route('/predict', methods=['GET', 'POST'])
@login_required
def predict():
    if request.method == 'POST':
        try:
            # Extract basic data
            age = int(request.form.get('age'))
            gender = request.form.get('gender')
            marital_status = request.form.get('marital_status')
            family_members = int(request.form.get('family_members'))
            employment_type = request.form.get('employment_type')
            occupation = request.form.get('occupation')
            years_employment = int(request.form.get('years_employment'))
            work_experience = int(request.form.get('work_experience'))
            
            # Financial data
            annual_income = float(request.form.get('annual_income'))
            existing_loans = int(request.form.get('existing_loans'))
            loan_amount = float(request.form.get('loan_amount'))
            monthly_expenses = float(request.form.get('monthly_expenses'))
            credit_utilization = float(request.form.get('credit_utilization'))
            
            # Credit history
            credit_inquiries = int(request.form.get('credit_inquiries'))
            previous_defaults = int(request.form.get('previous_defaults'))
            payment_history_str = request.form.get('payment_history') # 'Good Credit' or 'Bad Credit'
            outstanding_debt = float(request.form.get('outstanding_debt'))
            credit_score = int(request.form.get('credit_score'))
            
            # Feature Engineering
            debt_to_income = outstanding_debt / (annual_income + 1)
            loan_to_income = loan_amount / (annual_income + 1)
            credit_utilization_pct = credit_utilization * 100
            
            risk_category = 'Low'
            if credit_score < 580: risk_category = 'High'
            elif credit_score < 670: risk_category = 'Medium'
            
            payment_hist_val = 1 if payment_history_str == 'Good Credit' else 0
            
            # Create DataFrame for processing
            input_data = pd.DataFrame([{
                'Age': age,
                'Gender': gender,
                'Marital_Status': marital_status,
                'Family_Members': family_members,
                'Employment_Type': employment_type,
                'Occupation': occupation,
                'Years_of_Employment': years_employment,
                'Work_Experience': work_experience,
                'Annual_Income': annual_income,
                'Existing_Loans': existing_loans,
                'Loan_Amount': loan_amount,
                'Monthly_Expenses': monthly_expenses,
                'Credit_Utilization_Ratio': credit_utilization,
                'Number_of_Credit_Inquiries': credit_inquiries,
                'Previous_Defaults': previous_defaults,
                'Payment_History': payment_hist_val,
                'Outstanding_Debt': outstanding_debt,
                'Credit_Score': credit_score,
                'Debt_to_Income_Ratio': debt_to_income,
                'Loan_to_Income_Ratio': loan_to_income,
                'Credit_Utilization_Percentage': credit_utilization_pct,
                'Risk_Category': risk_category
            }])
            
            # Apply Encoders
            for col in ['Gender', 'Marital_Status', 'Employment_Type', 'Occupation', 'Risk_Category']:
                # Handle unseen labels just in case
                if input_data[col].values[0] not in encoders[col].classes_:
                    input_data[col] = encoders[col].transform([encoders[col].classes_[0]])
                else:
                    input_data[col] = encoders[col].transform(input_data[col])
            
            # Scale
            X_scaled = scaler.transform(input_data)
            
            # Predict
            prob = model.predict_proba(X_scaled)[0][1] # Probability of Approval
            prediction = 'Approved' if prob > 0.5 else 'Rejected'
            
            # Save to history
            history = PredictionHistory(
                user_id=session['user_id'],
                age=age,
                gender=gender,
                marital_status=marital_status,
                prediction_result=prediction,
                probability=prob * 100,
                risk_level=risk_category
            )
            db.session.add(history)
            db.session.commit()
            
            if request.headers.get('Accept') == 'application/json':
                return jsonify({
                    'status': 'success',
                    'prediction': prediction,
                    'probability': round(prob * 100, 2),
                    'risk_level': risk_category
                })
                
            return render_template('predict.html', 
                                   result=prediction, 
                                   probability=round(prob * 100, 2), 
                                   risk_level=risk_category)
                                   
        except Exception as e:
            if request.headers.get('Accept') == 'application/json':
                return jsonify({'status': 'error', 'message': str(e)}), 400
            flash(f'An error occurred: {str(e)}', 'danger')
            return redirect(url_for('predict'))
            
    return render_template('predict.html')

@app.route('/dashboard')
@login_required
def dashboard():
    # Admin / User Dashboard metrics
    total_predictions = PredictionHistory.query.count()
    approved = PredictionHistory.query.filter_by(prediction_result='Approved').count()
    rejected = PredictionHistory.query.filter_by(prediction_result='Rejected').count()
    recent = PredictionHistory.query.order_by(PredictionHistory.created_at.desc()).limit(10).all()
    
    # Load model metrics from JSON
    model_metrics = {}
    if os.path.exists('model_metrics.json'):
        with open('model_metrics.json', 'r') as f:
            model_metrics = json.load(f)
            
    return render_template('dashboard.html', 
                           total=total_predictions,
                           approved=approved,
                           rejected=rejected,
                           recent=recent,
                           metrics=model_metrics)

@app.route('/analytics')
@login_required
def analytics():
    # Return page or JSON data
    return render_template('analytics.html')

@app.route('/api/analytics-data')
def analytics_data():
    if not os.path.exists('model_metrics.json') or not os.path.exists('feature_importance.json'):
        return jsonify({'error': 'Data not found'})
        
    with open('model_metrics.json', 'r') as f:
        metrics = json.load(f)
        
    with open('feature_importance.json', 'r') as f:
        feature_importance = json.load(f)
        
    return jsonify({
        'metrics': metrics,
        'feature_importance': feature_importance
    })

if __name__ == '__main__':
    app.run(debug=True)
