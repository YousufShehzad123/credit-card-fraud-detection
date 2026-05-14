"""
models.py
Define, train, and persist multiple classifiers.
All models receive SMOTE-resampled scaled training data and are evaluated
on the original (un-resampled) scaled test data.
"""

import time
import joblib
from pathlib import Path
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from xgboost import XGBClassifier


OUTPUTS_DIR = Path(__file__).resolve().parents[1] / "outputs"
RANDOM_STATE = 42


def get_model_definitions() -> dict:
    return {
        'Logistic Regression': LogisticRegression(
            C=0.01,
            solver='lbfgs',
            max_iter=1000,
            class_weight='balanced',
            random_state=RANDOM_STATE,
        ),
        'Random Forest': RandomForestClassifier(
            n_estimators=200,
            max_depth=12,
            min_samples_leaf=4,
            class_weight='balanced_subsample',
            n_jobs=-1,
            random_state=RANDOM_STATE,
        ),
        'XGBoost': XGBClassifier(
            n_estimators=300,
            max_depth=6,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            scale_pos_weight=577,
            eval_metric='aucpr',
            tree_method='hist',
            random_state=RANDOM_STATE,
            verbosity=0,
        ),
        'Neural Network': MLPClassifier(
            hidden_layer_sizes=(64, 32),
            activation='relu',
            solver='adam',
            alpha=0.001,
            batch_size=256,
            max_iter=300,
            early_stopping=True,
            validation_fraction=0.1,
            n_iter_no_change=15,
            random_state=RANDOM_STATE,
            verbose=False,
        ),
    }


def train_all_models(X_train, y_train, verbose: bool = True) -> dict:
    models = get_model_definitions()
    fitted = {}
    for name, model in models.items():
        if verbose:
            print(f"Training {name}...", end=" ", flush=True)
        t0 = time.time()
        model.fit(X_train, y_train)
        elapsed = time.time() - t0
        if verbose:
            print(f"done ({elapsed:.1f}s)")
        fitted[name] = model
    return fitted


def train_single_model(name: str, X_train, y_train):
    models = get_model_definitions()
    if name not in models:
        raise KeyError(f"Unknown model '{name}'. Choose from: {list(models.keys())}")
    model = models[name]
    model.fit(X_train, y_train)
    return model


def save_models(fitted_models: dict, output_dir: Path = OUTPUTS_DIR) -> None:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    for name, model in fitted_models.items():
        filename = name.replace(' ', '_').lower() + '.joblib'
        path = output_dir / filename
        joblib.dump(model, path)
        print(f"Saved: {path}")


def load_models(output_dir: Path = OUTPUTS_DIR) -> dict:
    output_dir = Path(output_dir)
    paths = list(output_dir.glob("*.joblib"))
    if not paths:
        raise FileNotFoundError(
            f"No saved models found in {output_dir}. Run 02_modeling.ipynb first."
        )
    loaded = {}
    for path in paths:
        name = path.stem.replace('_', ' ').title()
        loaded[name] = joblib.load(path)
    return loaded
