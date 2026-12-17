import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GroupShuffleSplit


def load_and_split_blocks(
    csv_path: str,
    feature_cols: list[str],
    target_col: str = "blister_blight_risk",
    group_col: str = "block_id",
    test_size: float = 0.20,
    random_state: int = 42,
):
    """Load dataset and perform an 80/20 train-test split grouped by field block."""
    df = pd.read_csv(csv_path)
    df = df.dropna(subset=feature_cols + [target_col, group_col]).copy()

    X = df[feature_cols]
    y = df[target_col].astype(int)
    groups = df[group_col]

    splitter = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=random_state)
    train_idx, test_idx = next(splitter.split(X, y, groups=groups))

    # Verify zero block overlap between train and test sets
    train_blocks = set(groups.iloc[train_idx])
    test_blocks = set(groups.iloc[test_idx])
    assert len(train_blocks.intersection(test_blocks)) == 0, "Spatial block leakage detected!"

    return (
        X.iloc[train_idx],
        X.iloc[test_idx],
        y.iloc[train_idx],
        y.iloc[test_idx],
    )


def train_random_forest(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    n_estimators: int = 300,
    max_depth: int | None = None,
    min_samples_leaf: int = 2,
    random_state: int = 42,
) -> RandomForestClassifier:
    """Train a Random Forest classifier."""
    rf = RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        min_samples_leaf=min_samples_leaf,
        class_weight="balanced",
        n_jobs=-1,
        random_state=random_state,
    )
    rf.fit(X_train, y_train)
    return rf


def evaluate_with_threshold(
    model: RandomForestClassifier,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    threshold: float = 0.50,
):
    """
    Evaluate predicted probabilities at a given probability threshold.
    Lower threshold -> higher disease sensitivity (recall).
    Higher threshold -> higher precision (fewer false positives).
    """
    y_prob = model.predict_proba(X_test)[:, 1]
    y_pred = (y_prob >= threshold).astype(int)

    print(f"\n--- Random Forest Evaluation (Threshold = {threshold:.2f}) ---")
    print(f"ROC-AUC   : {roc_auc_score(y_test, y_prob):.4f}")
    print(f"Precision : {precision_score(y_test, y_pred, zero_division=0):.4f}")
    print(f"Recall    : {recall_score(y_test, y_pred, zero_division=0):.4f}")
    print(f"F1-Score  : {f1_score(y_test, y_pred, zero_division=0):.4f}")
    print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))
    print("\nClassification Report:\n", classification_report(y_test, y_pred, zero_division=0))

    return y_prob, y_pred


def print_feature_importance(model: RandomForestClassifier, feature_cols: list[str], top_n: int = 10):
    """Display top most important features."""
    importances = pd.Series(model.feature_importances_, index=feature_cols).sort_values(ascending=False)
    print(f"\n--- Top {top_n} Feature Importances ---")
    print(importances.head(top_n))


if __name__ == "__main__":
    DATA_PATH = "data/blister_blight_features.csv"
    FEATURE_COLS = [
        "ndvi",
        "ndwi",
        "ndre",
        "lst_celsius",
        "vpd_kpa",
        "rainfall_mm",
        "temp_mean_c",
        "elevation_m",
        "slope_deg",
    ]
    TARGET_COL = "blister_blight_risk"
    GROUP_COL = "block_id"

    X_train, X_test, y_train, y_test = load_and_split_blocks(
        csv_path=DATA_PATH,
        feature_cols=FEATURE_COLS,
        target_col=TARGET_COL,
        group_col=GROUP_COL,
        test_size=0.20,
        random_state=42,
    )

    rf_model = train_random_forest(X_train, y_train)
    evaluate_with_threshold(rf_model, X_test, y_test, threshold=0.50)

    # Example comparison for higher sensitivity (e.g., wet/monsoon season)
    evaluate_with_threshold(rf_model, X_test, y_test, threshold=0.35)

    print_feature_importance(rf_model, FEATURE_COLS)

    joblib.dump({"model": rf_model, "features": FEATURE_COLS}, "models/rf_blister_blight.joblib")
    print("\nSaved Random Forest model to models/rf_blister_blight.joblib")