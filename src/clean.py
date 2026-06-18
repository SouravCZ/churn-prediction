import pandas as pd
import numpy as np

def load_data(path):
    df = pd.read_csv(path)
    return df

def clean_data(df):
    # Fix TotalCharges — replace spaces with NaN, convert to float
    df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
    
    # Drop the 11 rows with NaN TotalCharges
    df.dropna(subset=['TotalCharges'], inplace=True)
    
   
    # Encode Churn to binary (only if present — not available during prediction)
    if 'Churn' in df.columns:
    df['Churn'] = df['Churn'].map({'Yes': 1, 'No': 0})
    
    # Consolidate "No internet service" and "No phone service" to "No"
    no_service_cols = [
        'MultipleLines', 'OnlineSecurity', 'OnlineBackup',
        'DeviceProtection', 'TechSupport', 'StreamingTV', 'StreamingMovies'
    ]
    for col in no_service_cols:
        df[col] = df[col].replace({'No internet service': 'No', 'No phone service': 'No'})
    
    # Drop customerID — not a feature
    df.drop(columns=['customerID'], inplace=True)
    
    df.reset_index(drop=True, inplace=True)
    
    return df

if __name__ == '__main__':
    df = load_data('../data/WA_Fn-UseC_-Telco-Customer-Churn.csv')
    df = clean_data(df)
    print(df.shape)
    print(df.dtypes)
    df.to_csv('../data/cleaned_churn.csv', index=False)
    print("Saved to ../data/cleaned_churn.csv")