"""Split, preprocesamiento numérico y visualización de resultados."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

TARGET = "SalePrice"


def split_train_val_test(
    df: pd.DataFrame,
    target: str = TARGET,
    train_size: float = 0.70,
    val_size: float = 0.15,
    test_size: float = 0.15,
    random_state: int = 42,
):
    """Separa un dataframe en train / val / test (70 / 15 / 15 por defecto).

    Acepta cualquier conjunto de features: usa todas las columnas salvo
    ``target`` (siempre ``SalePrice`` en este proyecto).
    """
    if target not in df.columns:
        raise ValueError(f"El dataframe no tiene la columna objetivo '{target}'.")
    if not np.isclose(train_size + val_size + test_size, 1.0):
        raise ValueError("train_size + val_size + test_size debe sumar 1.")

    X = df.drop(columns=[target])
    y = df[target]

    X_train, X_temp, y_train, y_temp = train_test_split(
        X,
        y,
        test_size=(1 - train_size),
        random_state=random_state,
    )
    relative_test = test_size / (val_size + test_size)
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp,
        y_temp,
        test_size=relative_test,
        random_state=random_state,
    )
    return X_train, X_val, X_test, y_train, y_val, y_test


def _numeric_features(X: pd.DataFrame) -> pd.DataFrame:
    """Quita ListingId y deja solo columnas numéricas."""
    X = X.drop(columns=["ListingId"], errors="ignore")
    return X.select_dtypes(include=np.number)


def numeric_preprocessor(
    X_train: pd.DataFrame,
    X_val: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_val: pd.Series,
    y_test: pd.Series,
):
    """Prepara los splits numéricos para una red en Keras.

    Elimina ``ListingId``, descarta columnas categóricas (strings) y
    estandariza el resto con StandardScaler (fit solo en train).
    Devuelve arrays ``float32`` listos para ``model.fit`` / ``model.evaluate``.
    """
    X_train_num = _numeric_features(X_train)
    X_val_num = _numeric_features(X_val)
    X_test_num = _numeric_features(X_test)

    scaler = StandardScaler()
    X_train_arr = scaler.fit_transform(X_train_num).astype(np.float32)
    X_val_arr = scaler.transform(X_val_num).astype(np.float32)
    X_test_arr = scaler.transform(X_test_num).astype(np.float32)

    y_train_arr = np.asarray(y_train, dtype=np.float32)
    y_val_arr = np.asarray(y_val, dtype=np.float32)
    y_test_arr = np.asarray(y_test, dtype=np.float32)

    return X_train_arr, X_val_arr, X_test_arr, y_train_arr, y_val_arr, y_test_arr, scaler


def onehot_encode(columns, X_train, X_val, X_test):
    """One-hot para categóricas de baja cardinalidad (sin orden natural).

    El encoder se ajusta solo con train. Categorías no vistas en val/test
    quedan como todo ceros (``handle_unknown="ignore"``) en vez de romper.
    """
    encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False, dtype=np.float32)
    train_arr = encoder.fit_transform(X_train[columns])
    val_arr = encoder.transform(X_val[columns])
    test_arr = encoder.transform(X_test[columns])
    return train_arr, val_arr, test_arr, encoder


def ordinal_encode_for_embedding(column, X_train, X_val, X_test):
    """Índice entero para una columna de alta cardinalidad que va a un Embedding.

    A diferencia de meter el entero directo como feature numérica, acá el
    índice es solo una clave para buscar un vector en la tabla de embedding:
    no implica orden ni distancia entre categorías. Se ajusta solo con train;
    las categorías no vistas caen en un bucket extra ("desconocido").
    """
    encoder = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
    train_idx = encoder.fit_transform(X_train[[column]]).astype(np.int32).ravel()
    val_idx = encoder.transform(X_val[[column]]).astype(np.int32).ravel()
    test_idx = encoder.transform(X_test[[column]]).astype(np.int32).ravel()

    vocab_size = len(encoder.categories_[0])
    oov_index = vocab_size  # bucket para categorías no vistas en train
    val_idx[val_idx == -1] = oov_index
    test_idx[test_idx == -1] = oov_index
    return train_idx, val_idx, test_idx, encoder, vocab_size + 1


def regression_metrics(y_true, y_pred):
    """Calcula MAE, RMSE y MAPE. MAPE se reporta en porcentaje."""
    y_true = np.asarray(y_true).ravel()
    y_pred = np.asarray(y_pred).ravel()
    mae = float(np.mean(np.abs(y_true - y_pred)))
    rmse = float(np.sqrt(np.mean((y_true - y_pred) ** 2)))
    mape = float(np.mean(np.abs((y_true - y_pred) / y_true)) * 100)
    print(f"MAE:  ${mae:,.0f}")
    print(f"RMSE: ${rmse:,.0f}")
    print(f"MAPE: {mape:.2f}%")
    return mae, rmse, mape


def plot_loss(hist):
    """Grafica la pérdida de train y validación."""
    plt.figure(figsize=(8, 5))
    plt.plot(hist.history["loss"], label="train")
    plt.plot(hist.history["val_loss"], label="validación")
    plt.xlabel("Época")
    plt.ylabel("MSE")
    plt.title("Pérdida de entrenamiento y validación")
    plt.legend()
    plt.tight_layout()
    plt.show()


def plot_actual_vs_predicted(y_true, y_pred, target_name="SalePrice"):
    """Grafica valores reales vs predichos."""
    y_true = np.asarray(y_true).ravel()
    y_pred = np.asarray(y_pred).ravel()
    lims = [min(y_true.min(), y_pred.min()), max(y_true.max(), y_pred.max())]

    plt.figure(figsize=(6, 6))
    plt.scatter(y_true, y_pred, alpha=0.5)
    plt.plot(lims, lims, color="black", linestyle="--", label="predicción perfecta")
    plt.xlabel(f"{target_name} real")
    plt.ylabel(f"{target_name} predicho")
    plt.title("Valores reales vs predichos (test)")
    plt.legend()
    plt.tight_layout()
    plt.show()


def plot_residuals(y_true, y_pred, target_name="SalePrice"):
    """Grafica residuos vs predichos y el histograma de residuos."""
    y_true = np.asarray(y_true).ravel()
    y_pred = np.asarray(y_pred).ravel()
    residuos = y_true - y_pred

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    axes[0].scatter(y_pred, residuos, alpha=0.5)
    axes[0].axhline(0, color="black", linestyle="--")
    axes[0].set_xlabel(f"{target_name} predicho")
    axes[0].set_ylabel("Residuo (real − predicho)")
    axes[0].set_title("Residuos vs predichos")
    axes[1].hist(residuos, bins=25, edgecolor="white")
    axes[1].axvline(0, color="black", linestyle="--")
    axes[1].set_xlabel("Residuo (real − predicho)")
    axes[1].set_ylabel("Frecuencia")
    axes[1].set_title("Distribución de residuos")
    plt.tight_layout()
    plt.show()
