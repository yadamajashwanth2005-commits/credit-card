import pandas as pd
import numpy as np
import os
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
import json

def load_data():
    path = os.path.join('dataset', 'credit_card_dataset.csv')
    return pd.read_csv(path)

def preprocess_and_engineer_features(df):
    df = df.copy()
    
    # Feature Engineering
    df['Debt_to_Income_Ratio'] = df['Outstanding_Debt'] / (df['Annual_Income'] + 1)
    df['Loan_to_Income_Ratio'] = df['Loan_Amount'] / (df['Annual_Income'] + 1)
    df['Credit_Utilization_Percentage'] = df['Credit_Utilization_Ratio'] * 100
    
    # Risk Category (Based on Credit Score)
    def categorize_risk(score):
        if score < 580: return 'High'
        elif score < 670: return 'Medium'
        else: return 'Low'
    df['Risk_Category'] = df['Credit_Score'].apply(categorize_risk)
    
    # Convert Payment History classes
    df['Payment_History'] = df['Payment_History'].map({'Good Credit': 1, 'Bad Credit': 0})
    
    # Target Variable
    df['Approval_Status'] = df['Approval_Status'].map({'Approved': 1, 'Rejected': 0})
    
    return df

def train_models():
    print("Loading dataset...")
    df = load_data()
    
    print("Preprocessing data...")
    df = preprocess_and_engineer_features(df)
    
    # Identify categorical and numerical columns
    categorical_cols = ['Gender', 'Marital_Status', 'Employment_Type', 'Occupation', 'Risk_Category']
    
    # Label Encoding (Saving encoders for inference)
    encoders = {}
    for col in categorical_cols:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col])
        encoders[col] = le
        
    X = df.drop('Approval_Status', axis=1)
    y = df['Approval_Status']
    
    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Feature Scaling
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Models
    models = {
        'Logistic Regression': LogisticRegression(random_state=42, max_iter=1000),
        'Decision Tree': DecisionTreeClassifier(random_state=42),
        'Random Forest': RandomForestClassifier(random_state=42, n_estimators=100),
        'XGBoost': XGBClassifier(random_state=42, use_label_encoder=False, eval_metric='logloss')
    }
    
    results = {}
    best_model = None
    best_f1 = -1
    best_model_name = ""
    
    print("Training models...")
    for name, model in models.items():
        model.fit(X_train_scaled, y_train)
        y_pred = model.predict(X_test_scaled)
        
        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred)
        rec = recall_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        cm = confusion_matrix(y_test, y_pred).tolist()
        
        results[name] = {
            'Accuracy': acc,
            'Precision': prec,
            'Recall': rec,
            'F1_Score': f1,
            'Confusion_Matrix': cm
        }
        
        print(f"--- {name} ---")
        print(f"Accuracy: {acc:.4f} | Precision: {prec:.4f} | Recall: {rec:.4f} | F1: {f1:.4f}")
        
        if f1 > best_f1:
            best_f1 = f1
            best_model = model
            best_model_name = name
            
    print(f"\nBest Model Selected: {best_model_name} with F1 Score: {best_f1:.4f}")
    
    # Feature Importance for Random Forest / XGBoost
    if best_model_name in ['Random Forest', 'XGBoost']:
        feature_importance = best_model.feature_importances_
    elif best_model_name == 'Decision Tree':
        feature_importance = best_model.feature_importances_
    else:
        # Logistic regression coefs
        feature_importance = np.abs(best_model.coef_[0])
        
    importance_df = pd.DataFrame({'Feature': X.columns, 'Importance': feature_importance})
    importance_df = importance_df.sort_values(by='Importance', ascending=False)
    
    # Save model and artifacts
    joblib.dump(best_model, 'model.pkl')
    joblib.dump(scaler, 'scaler.pkl')
    joblib.dump(encoders, 'encoder.pkl')
    print("Saved model.pkl, scaler.pkl, encoder.pkl")
    
    # Save results to JSON for dashboard
    with open('model_metrics.json', 'w') as f:
        json.dump(results, f, indent=4)
        
    with open('feature_importance.json', 'w') as f:
        json.dump(importance_df.head(10).to_dict(orient='records'), f, indent=4)

if __name__ == '__main__':
    train_models()
