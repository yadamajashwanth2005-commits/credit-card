import pandas as pd
import numpy as np
import random
import os

def generate_synthetic_data(num_samples=5000):
    np.random.seed(42)
    random.seed(42)
    
    # Demographics
    age = np.random.randint(21, 65, num_samples)
    gender = np.random.choice(['Male', 'Female', 'Other'], num_samples, p=[0.48, 0.48, 0.04])
    marital_status = np.random.choice(['Single', 'Married', 'Divorced', 'Widowed'], num_samples, p=[0.4, 0.45, 0.1, 0.05])
    family_members = np.where(marital_status == 'Single', np.random.randint(1, 3, num_samples), np.random.randint(2, 6, num_samples))
    
    # Employment
    employment_type = np.random.choice(['Salaried', 'Self-Employed', 'Business', 'Unemployed'], num_samples, p=[0.5, 0.2, 0.2, 0.1])
    occupation = np.random.choice(['IT', 'Finance', 'Healthcare', 'Education', 'Retail', 'Other'], num_samples)
    years_of_employment = np.random.randint(0, 40, num_samples)
    work_experience = years_of_employment + np.random.randint(0, 5, num_samples)
    
    # Financials
    annual_income = np.where(
        employment_type == 'Unemployed', 
        np.random.randint(0, 10000, num_samples),
        np.random.randint(30000, 150000, num_samples)
    )
    existing_loans = np.random.randint(0, 5, num_samples)
    loan_amount = existing_loans * np.random.randint(5000, 50000, num_samples)
    monthly_expenses = np.random.randint(1000, 5000, num_samples) + (annual_income / 12) * np.random.uniform(0.1, 0.4, num_samples)
    credit_utilization_ratio = np.random.uniform(0.0, 0.9, num_samples)
    
    # Credit History
    credit_inquiries = np.random.randint(0, 10, num_samples)
    previous_defaults = np.random.choice([0, 1, 2], num_samples, p=[0.8, 0.15, 0.05])
    payment_history = np.where(previous_defaults > 0, 'Bad Credit', 'Good Credit')
    outstanding_debt = loan_amount * np.random.uniform(0.2, 0.8, num_samples)
    credit_score = np.random.randint(300, 850, num_samples)
    
    # Ensure reasonable correlations
    # Higher income -> better credit score
    credit_score = np.clip(credit_score + (annual_income / 1000), 300, 850).astype(int)
    # Defaults -> worse credit score
    credit_score = np.where(previous_defaults > 0, credit_score - 150, credit_score)
    credit_score = np.clip(credit_score, 300, 850)
    
    df = pd.DataFrame({
        'Age': age,
        'Gender': gender,
        'Marital_Status': marital_status,
        'Family_Members': family_members,
        'Employment_Type': employment_type,
        'Occupation': occupation,
        'Years_of_Employment': years_of_employment,
        'Work_Experience': work_experience,
        'Annual_Income': annual_income,
        'Existing_Loans': existing_loans,
        'Loan_Amount': loan_amount,
        'Monthly_Expenses': monthly_expenses,
        'Credit_Utilization_Ratio': credit_utilization_ratio,
        'Number_of_Credit_Inquiries': credit_inquiries,
        'Previous_Defaults': previous_defaults,
        'Payment_History': payment_history,
        'Outstanding_Debt': outstanding_debt,
        'Credit_Score': credit_score
    })
    
    # Target Variable: Approval_Status
    # Base approval probability based on credit score, income, defaults, etc.
    score_prob = (credit_score - 300) / 550
    debt_income_ratio = outstanding_debt / (annual_income + 1)
    
    approval_prob = score_prob - (debt_income_ratio * 0.5) - (previous_defaults * 0.3) - (credit_inquiries * 0.02)
    approval_prob = np.clip(approval_prob, 0, 1)
    
    # Convert to Approved (1) or Rejected (0)
    approval_status = (np.random.rand(num_samples) < approval_prob).astype(int)
    df['Approval_Status'] = np.where(approval_status == 1, 'Approved', 'Rejected')
    
    return df

if __name__ == '__main__':
    print("Generating synthetic credit card dataset...")
    df = generate_synthetic_data(10000)
    output_path = os.path.join(os.path.dirname(__file__), 'credit_card_dataset.csv')
    df.to_csv(output_path, index=False)
    print(f"Dataset saved to {output_path}")
    print(df.head())
    print("Class Distribution:")
    print(df['Approval_Status'].value_counts())
