import pandas as pd
import numpy as np
import shap
import joblib
import matplotlib.pyplot as plt

def load_model_and_data(model_path, data_path):
    model = joblib.load(model_path)
    df = pd.read_csv(data_path)
    X = df.drop(columns=['Churn'])
    y = df['Churn']
    return model, X, y

def get_shap_explainer(model, X):
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X)
    return explainer, shap_values

def plot_summary(shap_values, X):
    shap.summary_plot(shap_values[:, :, 1], X, show=False)
    plt.tight_layout()
    plt.savefig('../models/shap_summary.png', dpi=150)
    plt.close()
    print("Summary plot saved to ../models/shap_summary.png")

def get_top_reasons(shap_values, X, index=0, top_n=5):
    # For a single prediction, return top N features driving the decision
    sv = shap_values[index, :, 1]
    feature_names = X.columns.tolist()
    pairs = sorted(zip(feature_names, sv), key=lambda x: abs(x[1]), reverse=True)
    top = pairs[:top_n]
    return top

if __name__ == '__main__':
    model, X, y = load_model_and_data('../models/rf_model.pkl', '../data/featured_churn.csv')
    explainer, shap_values = get_shap_explainer(model, X)

    print("SHAP values shape:", shap_values.shape)

    plot_summary(shap_values, X)

    # Show top reasons for first customer
    top_reasons = get_top_reasons(shap_values, X, index=0)
    print("\nTop SHAP reasons for customer 0:")
    for feature, value in top_reasons:
        direction = "increases" if value > 0 else "decreases"
        print(f"  {feature}: {value:.4f} ({direction} churn risk)")
        