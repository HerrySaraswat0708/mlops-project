import argparse
import pandas as pd
import yaml
from sklearn.linear_model import ElasticNet
import joblib
import os

def train_model(config_path):
    """
    Trains the machine learning model and saves it.

    Args:
        config_path (str): Path to the parameters configuration file.
    """
    with open(config_path) as f:
        config = yaml.safe_load(f)

    # Load training data
    print("Loading training data...")
    train_df = pd.read_csv("data/processed/train.csv")

    # Separate features and target
    target_col = 'MedHouseVal'
    X_train = train_df.drop(target_col, axis=1)
    y_train = train_df[target_col]

    # Get model parameters from the config file
    alpha = config['training']['alpha']
    l1_ratio = config['training']['l1_ratio']
    random_state = config['training']['random_state']
    
    print(f"Training ElasticNet model with alpha={alpha}, l1_ratio={l1_ratio}")
    model = ElasticNet(
        alpha=alpha,
        l1_ratio=l1_ratio,
        random_state=random_state
    )
    model.fit(X_train, y_train)

    # Create models directory if it doesn't exist
    models_dir = "models"
    os.makedirs(models_dir, exist_ok=True)

    # Save the model
    model_path = os.path.join(models_dir, "model.joblib")
    joblib.dump(model, model_path)
    
    print(f"Model saved successfully at {model_path}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Train a model.")
    parser.add_argument('--config', type=str, default="C:\\Users\\harry\\Desktop\\mlops-project\\params.yml", help='Path to the config file.')
    args = parser.parse_args()
    train_model(args.config)