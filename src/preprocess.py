"""
preprocess.py
Handles data loading, feature engineering, train/test splitting,
scaling, and SMOTE oversampling.
"""

import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from imblearn.over_sampling import SMOTE


DATA_PATH = Path(__file__).resolve().parents[1] / "data" / "creditcard.csv"
RANDOM_STATE = 42
TEST_SIZE = 0.2


def load_data(path: Path = DATA_PATH) -> pd.DataFrame:
    if not Path(path).exists():
        raise FileNotFoundError(
            f"Dataset not found at {path}.\n"
            "Download creditcard.csv from https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud "
            "and place it in the data/ directory."
        )
    return pd.read_csv(path)


def get_class_distribution(df: pd.DataFrame) -> dict:
    counts = df['Class'].value_counts()
    total = len(df)
    return {
        'legitimate': {'count': int(counts[0]), 'pct': round(counts[0] / total * 100, 3)},
        'fraud':      {'count': int(counts[1]), 'pct': round(counts[1] / total * 100, 3)},
    }


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df['Hour'] = (df['Time'] % 86400) // 3600
    df['Amount_log1p'] = np.log1p(df['Amount'])
    df = df.drop(columns=['Time', 'Amount'])
    return df


def split_data(
    df: pd.DataFrame,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE
):
    X = df.drop(columns=['Class'])
    y = df['Class']
    return train_test_split(X, y, test_size=test_size, random_state=random_state, stratify=y)


def scale_features(X_train: pd.DataFrame, X_test: pd.DataFrame):
    scaler = StandardScaler()
    X_train_scaled = pd.DataFrame(
        scaler.fit_transform(X_train),
        columns=X_train.columns,
        index=X_train.index
    )
    X_test_scaled = pd.DataFrame(
        scaler.transform(X_test),
        columns=X_test.columns,
        index=X_test.index
    )
    return X_train_scaled, X_test_scaled, scaler


def apply_smote(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    random_state: int = RANDOM_STATE,
    sampling_strategy: float = 0.1
):
    print(f"Before SMOTE: {y_train.value_counts().to_dict()}")
    smote = SMOTE(sampling_strategy=sampling_strategy, random_state=random_state)
    X_res, y_res = smote.fit_resample(X_train, y_train)
    print(f"After SMOTE:  {pd.Series(y_res).value_counts().to_dict()}")
    return pd.DataFrame(X_res, columns=X_train.columns), pd.Series(y_res, name='Class')


def get_pipeline_output(path: Path = DATA_PATH) -> dict:
    df = load_data(path)
    df = engineer_features(df)
    X_train, X_test, y_train, y_test = split_data(df)
    X_train_scaled, X_test_scaled, scaler = scale_features(X_train, X_test)
    X_train_smote, y_train_smote = apply_smote(X_train_scaled, y_train)
    return {
        'X_train_raw':    X_train,
        'X_test_raw':     X_test,
        'y_train':        y_train,
        'y_test':         y_test,
        'X_train_scaled': X_train_scaled,
        'X_test_scaled':  X_test_scaled,
        'scaler':         scaler,
        'X_train_smote':  X_train_smote,
        'y_train_smote':  y_train_smote,
        'class_dist':     get_class_distribution(df),
        'feature_names':  list(X_train.columns),
    }
