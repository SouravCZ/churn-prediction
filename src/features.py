import pandas as pd
import numpy as np

def engineer_features(df):
    # Tenure group — buckets tenure into readable bands
    bins = [0, 12, 24, 48, 60, 72]
    labels = ['0-1yr', '1-2yr', '2-4yr', '4-5yr', '5-6yr']
    df['tenure_group'] = pd.cut(df['tenure'], bins=bins, labels=labels, include_lowest=True)

    # Charges per tenure — avoid division by zero
    df['charges_per_tenure'] = df['MonthlyCharges'] / (df['tenure'] + 1)

    # Number of services subscribed
    service_cols = [
        'PhoneService', 'MultipleLines', 'OnlineSecurity', 'OnlineBackup',
        'DeviceProtection', 'TechSupport', 'StreamingTV', 'StreamingMovies'
    ]
    df['num_services'] = df[service_cols].apply(lambda row: (row == 'Yes').sum(), axis=1)

    # Is month-to-month contract
    df['is_month_to_month'] = (df['Contract'] == 'Month-to-month').astype(int)

    return df

def encode_features(df):
    # One-hot encode categorical columns
    cat_cols = df.select_dtypes(include='object').columns.tolist()
    df = pd.get_dummies(df, columns=cat_cols, drop_first=True)

    # Encode tenure_group (it's a category dtype)
    if 'tenure_group' in df.columns:
        df['tenure_group'] = df['tenure_group'].astype(str)
        df = pd.get_dummies(df, columns=['tenure_group'], drop_first=True)

    return df

if __name__ == '__main__':
    df = pd.read_csv('../data/cleaned_churn.csv')
    df = engineer_features(df)
    df = encode_features(df)
    print(df.shape)
    print(df.columns.tolist())
    df.to_csv('../data/featured_churn.csv', index=False)
    print("Saved to ../data/featured_churn.csv")