import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.callbacks import EarlyStopping


def build_sequences(
    df: pd.DataFrame,
    feature_cols: list[str],
    target_col: str = "blister_blight_risk",
    group_col: str = "block_id",
    time_col: str = "date",
    seq_len: int = 6,
):
    """
    Build sliding time-series windows (samples, seq_len, num_features) per block_id.
    Returns X_seq, y_seq, block_groups.
    """
    df = df.copy()
    df[time_col] = pd.to_datetime(df[time_col])
    df = df.sort_values([group_col, time_col]).reset_index(drop=True)

    X_list, y_list, grp_list = [], [], []

    for block_id, block_df in df.groupby(group_col):
        block_df = block_df.reset_index(drop=True)
        feat_vals = block_df[feature_cols].values
        targ_vals = block_df[target_col].astype(int).values

        if len(block_df) < seq_len:
            continue

        for i in range(len(block_df) - seq_len + 1):
            window_x = feat_vals[i : i + seq_len]
            # Label corresponds to the end of the sequence window
            window_y = targ_vals[i + seq_len - 1]
            X_list.append(window_x)
            y_list.append(window_y)
            grp_list.append(block_id)

    return (
        np.array(X_list, dtype=np.float32),
        np.array(y_list, dtype=np.int32),
        np.array(grp_list),
    )


def split_sequences_by_block(
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    test_size: float = 0.20,
    random_state: int = 42,
):
    """80/20 train-test split grouped by block_id."""
    splitter = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=random_state)
    train_idx, test_idx = next(splitter.split(X, y, groups=groups))

    assert len(set(groups[train_idx]).intersection(set(groups[test_idx]))) == 0

    return X[train_idx], X[test_idx], y[train_idx], y[test_idx]


def scale_sequences(X_train: np.ndarray, X_test: np.ndarray):
    """Fit StandardScaler on training sequences only, then transform train & test."""
    n_train, seq_len, n_features = X_train.shape
    n_test = X_test.shape[0]

    scaler = StandardScaler()
    X_train_2d = X_train.reshape(-1, n_features)
    X_test_2d = X_test.reshape(-1, n_features)

    X_train_scaled = scaler.fit_transform(X_train_2d).reshape(n_train, seq_len, n_features)
    X_test_scaled = scaler.transform(X_test_2d).reshape(n_test, seq_len, n_features)

    return X_train_scaled, X_test_scaled, scaler


def build_lstm_model(seq_len: int, n_features: int, lstm_units: int = 64, dropout_rate: float = 0.2):
    """Build a binary classification LSTM model for disease risk forecasting."""
    tf.keras.utils.set_random_seed(42)

    model = models.Sequential([
        layers.Input(shape=(seq_len, n_features)),
        layers.LSTM(lstm_units, return_sequences=True),
        layers.Dropout(dropout_rate),
        layers.LSTM(lstm_units // 2, return_sequences=False),
        layers.Dropout(dropout_rate),
        layers.Dense(32, activation="relu"),
        layers.Dense(1, activation="sigmoid"),
    ])

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="binary_crossentropy",
        metrics=["accuracy", tf.keras.metrics.AUC(name="auc")],
    )
    return model


def evaluate_lstm_with_threshold(
    model: tf.keras.Model,
    X_test: np.ndarray,
    y_test: np.ndarray,
    threshold: float = 0.50,
):
    """Evaluate LSTM probability predictions at a configurable threshold."""
    y_prob = model.predict(X_test, verbose=0).ravel()
    y_pred = (y_prob >= threshold).astype(int)

    print(f"\n--- LSTM Evaluation (Threshold = {threshold:.2f}) ---")
    print(f"ROC-AUC   : {roc_auc_score(y_test, y_prob):.4f}")
    print(f"Precision : {precision_score(y_test, y_pred, zero_division=0):.4f}")
    print(f"Recall    : {recall_score(y_test, y_pred, zero_division=0):.4f}")
    print(f"F1-Score  : {f1_score(y_test, y_pred, zero_division=0):.4f}")
    print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))
    print("\nClassification Report:\n", classification_report(y_test, y_pred, zero_division=0))

    return y_prob, y_pred


if __name__ == "__main__":
    DATA_PATH = "data/blister_blight_timeseries.csv"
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
    TIME_COL = "date"
    SEQ_LEN = 6

    df = pd.read_csv(DATA_PATH)
    df = df.dropna(subset=FEATURE_COLS + [TARGET_COL, GROUP_COL, TIME_COL]).copy()

    X_seq, y_seq, groups_seq = build_sequences(
        df=df,
        feature_cols=FEATURE_COLS,
        target_col=TARGET_COL,
        group_col=GROUP_COL,
        time_col=TIME_COL,
        seq_len=SEQ_LEN,
    )

    X_train, X_test, y_train, y_test = split_sequences_by_block(
        X_seq, y_seq, groups_seq, test_size=0.20, random_state=42
    )
    X_train_sc, X_test_sc, scaler = scale_sequences(X_train, X_test)

    lstm_model = build_lstm_model(seq_len=SEQ_LEN, n_features=len(FEATURE_COLS))

    early_stop = EarlyStopping(
        monitor="val_loss",
        patience=8,
        restore_best_weights=True,
    )

    lstm_model.fit(
        X_train_sc,
        y_train,
        validation_split=0.20,
        epochs=50,
        batch_size=32,
        callbacks=[early_stop],
        verbose=1,
    )

    evaluate_lstm_with_threshold(lstm_model, X_test_sc, y_test, threshold=0.50)

    lstm_model.save("models/lstm_blister_blight.keras")
    joblib.dump({"scaler": scaler, "features": FEATURE_COLS, "seq_len": SEQ_LEN}, "models/lstm_meta.joblib")
    print("\nSaved LSTM model to models/lstm_blister_blight.keras")