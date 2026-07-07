# Credit Card Approval Prediction System

An end-to-end Machine Learning web application that predicts whether a credit card application will be approved or rejected based on applicant financial and demographic information.

## Features
- **User Authentication**: Secure registration and login.
- **Credit Card Prediction**: Form to input personal, financial, and credit history details, providing real-time approval predictions with confidence scores.
- **Admin Dashboard**: Overview of predictions, approval rates, and model accuracy.
- **Analytics**: Visualizations including pie charts, bar charts, and feature importance graphs.
- **Machine Learning Models**: Logistic Regression, Decision Tree, Random Forest, and XGBoost. The best model is automatically selected for predictions.

## Setup Instructions

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Generate Synthetic Dataset
```bash
python dataset/generate_data.py
```

### 3. Train Machine Learning Models
```bash
python train_model.py
```
This script will preprocess the data, train multiple models, select the best one, and generate `model.pkl`, `scaler.pkl`, and `encoder.pkl`.

### 4. Run the Web Application
```bash
python app.py
```
Navigate to `http://127.0.0.1:5000` in your web browser.

### 5. IBM Watson Deployment
Configure your IBM Cloud credentials in `deploy.py` and run:
```bash
python deploy.py
```
