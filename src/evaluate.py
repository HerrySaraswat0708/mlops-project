import argparse
import pandas as pd
import yaml
import joblib
import json
import os
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

def evaluate_model(config_path):
    """
    Evaluates the model on the test set and logs metrics.

    Args:
        config_path (str): Path to the parameters configuration file.
    """
    with open(config_path) as f:
        config = yaml.safe_load(f)

    # Load test data
    print("Loading test data...")
    test_df = pd.read_csv("data/processed/test.csv")

    # Load the model
    model_path = "models/model.joblib"
    print(f"Loading model from {model_path}...")
    model = joblib.load(model_path)

    # Separate features and target
    target_col = 'MedHouseVal'
    X_test = test_df.drop(target_col, axis=1)
    y_test = test_df[target_col]

    # Make predictions
    print("Making predictions on the test set...")
    predictions = model.predict(X_test)

    # Calculate metrics
    # rmse = mean_squared_error(y_test, predictions, squared=False)
    mae = mean_absolute_error(y_test, predictions)
    r2 = r2_score(y_test, predictions)

    print("\nEvaluation Metrics:")
    # print(f"  RMSE: {rmse:.4f}")
    print(f"  MAE: {mae:.4f}")
    print(f"  R2 Score: {r2:.4f}")

    # Save metrics to a JSON file
    scores_file = "scores.json"
    with open(scores_file, 'w') as f:
        json.dump({
            # 'rmse': rmse,
            'mae': mae,
            'r2_score': r2
        }, f, indent=4)
        
    print(f"\nMetrics saved to {scores_file}")

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Evaluate the trained model.")
    parser.add_argument('--config', type=str, default="C:\\Users\\harry\\Desktop\\mlops-project\\params.yml", help='Path to the config file.')
    args = parser.parse_args()
    evaluate_model(args.config)