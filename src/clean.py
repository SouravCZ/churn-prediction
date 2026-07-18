import pandas as pd


def load_data(path):
    return pd.read_csv(path)


def clean_data(df):
    df = df.copy()
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df = df.dropna(subset=["TotalCharges"])

    if "Churn" in df.columns:
        df["Churn"] = df["Churn"].map({"Yes": 1, "No": 0})

    no_service_cols = [
        "MultipleLines", "OnlineSecurity", "OnlineBackup", "DeviceProtection",
        "TechSupport", "StreamingTV", "StreamingMovies",
    ]
    for column in no_service_cols:
        if column in df.columns:
            df[column] = df[column].replace(
                {"No internet service": "No", "No phone service": "No"}
            )

    df = df.drop(columns=["customerID"], errors="ignore")
    return df.reset_index(drop=True)


if __name__ == "__main__":
    cleaned = clean_data(load_data("../data/WA_Fn-UseC_-Telco-Customer-Churn.csv"))
    cleaned.to_csv("../data/cleaned_churn.csv", index=False)
