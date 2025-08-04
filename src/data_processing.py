import argparse
import pandas as pd
import yaml
from sklearn.model_selection import train_test_split
import os

def process_data(config_path):
    """
    Loads raw data, splits it into train and test sets, and saves them.

    Args:
        config_path (str): Path to the parameters configuration file.
    """
    with open(config_path) as f:
        config = yaml.safe_load(f)

    print("Loading raw data...")
    df = pd.read_csv("C:\\Users\\harry\\Desktop\\mlops-project\\data\\raw\\housing.csv")

    # Get parameters from the config file
    test_split_ratio = config['data_processing']['test_split_ratio']
    random_state = config['data_processing']['random_state']

    print(f"Splitting data with test ratio: {test_split_ratio}")
    train, test = train_test_split(
        df,
        test_size=test_split_ratio,
        random_state=random_state
    )

    # Create processed data directory if it doesn't exist
    processed_dir = "C:\\Users\\harry\\Desktop\\mlops-project\\data\\processed"
    os.makedirs(processed_dir, exist_ok=True)

    # Save the processed files
    train.to_csv(os.path.join(processed_dir, "train.csv"), index=False)
    test.to_csv(os.path.join(processed_dir, "test.csv"), index=False)
    
    print("Train and test data saved successfully in data/processed/")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Process raw data into train and test sets.")
    # In our dvc.yaml we don't need this, but it's good practice
    parser.add_argument('--config', type=str, default="C:\\Users\\harry\\Desktop\\mlops-project\\params.yml", help='Path to the config file.')
    args = parser.parse_args()
    process_data(args.config)