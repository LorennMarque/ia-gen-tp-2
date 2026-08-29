"""Preparación de datos: house-prices-extended → house_price_clean."""

from pathlib import Path

import numpy as np
import pandas as pd

# --- Rutas ---
RAW_PATH = Path("data/raw/house-prices-extended.csv")
CLEAN_PATH = Path("data/clean/house_price_clean.csv")


def prepare_house_prices(
    input_path: Path = RAW_PATH,
    output_path: Path = CLEAN_PATH,
) -> pd.DataFrame:
    """Limpia e ingenieriza features del dataset de precios de casas."""

    # --- Carga ---
    df = pd.read_csv(input_path).copy()

    # --- LotFrontage: flag de NA + imputación por mediana ---
    df["is_lotfrontage_na"] = df["LotFrontage"].isna().astype(int)
    df["LotFrontage"] = df["LotFrontage"].fillna(df["LotFrontage"].median())

    # --- MonthSold: transformación cíclica sen/cos ---
    angle = 2 * np.pi * df["MonthSold"] / 12
    df["MonthSold_sin"] = np.sin(angle)
    df["MonthSold_cos"] = np.cos(angle)
    df = df.drop(columns=["MonthSold"])

    # --- CentralAir: N/Y → 0/1 ---
    df["CentralAir"] = df["CentralAir"].map({"N": 0, "Y": 1})

    # --- Guardado ---
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    return df


if __name__ == "__main__":
    clean = prepare_house_prices()
    print(f"Guardado {CLEAN_PATH} ({clean.shape[0]} filas × {clean.shape[1]} columnas)")
