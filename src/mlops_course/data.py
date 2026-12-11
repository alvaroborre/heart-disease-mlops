"""Carga, y partición de datos del caso de enfermedad."""

import hashlib
import json
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

NUMERICAS = ["age", "trestbps", "chol", "thalach", "oldpeak"]
CATEGORICAS = ["sex", "cp", "fbs", "restecg", "exang", "slope", "ca", "thal"]
FEATURES = NUMERICAS + CATEGORICAS
TARGET = "target"

CATEGORIAS = {
    "sex": [0, 1],
    "cp": [1, 2, 3, 4],
    "fbs": [0, 1],
    "restecg": [0, 1, 2],
    "exang": [0, 1],
    "slope": [1, 2, 3],
    "ca": [0, 1, 2, 3],
    "thal": [3, 6, 7],
}


def load_data(ruta: str | Path, es_entrenamiento: bool = True) -> pd.DataFrame:
    """Lee el CSV y comprueba que contiene las columnas esperadas.
    Args:
        ruta: Ruta al archivo CSV.
        es_entrenamiento: Indica si los datos que se cargan son de entrenamiento
        (contendránel target). Por defecto es True.

    Returns:
        DataFrame con los datos cargados.
    """
    df = pd.read_csv(ruta)

    # Comprobamos las columnas faltantes si es para entrenamiento o prediccion
    if es_entrenamiento:
        lista_columnas = [*FEATURES, TARGET]
    else:
        lista_columnas = [*FEATURES]

    columnas_faltantes = [c for c in lista_columnas if c not in df.columns]

    if columnas_faltantes:
        raise ValueError(
            f"Faltan columnas en el CSV cuya ruta es {ruta}: {columnas_faltantes}"
        )

    return df


def verificar_hash(ruta_csv: str | Path, ruta_metadatos: str | Path) -> dict:
    """Comprueba que el CSV es la copia oficial comparando su hash SHA-256.

    Returns:
        dict con archivo, versión y hash de los datos (para los metadatos).

    Raises:
        ValueError: si el hash no coincide (el CSV se ha modificado).
    """
    meta = json.loads(Path(ruta_metadatos).read_text(encoding="utf-8"))
    hash_actual = hashlib.sha256(Path(ruta_csv).read_bytes()).hexdigest()
    if hash_actual != meta["csv_sha256"]:
        raise ValueError(
            f"El CSV {ruta_csv} no coincide con la versión {meta['version']}: "
            f"hash {hash_actual} distinto de {meta['csv_sha256']}"
        )
    return {
        "archivo": Path(ruta_csv).name,
        "version": meta["version"],
        "sha256": hash_actual,
    }


def split_data(
    df: pd.DataFrame, test_size: float, semilla: int
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Partición de datos80/20, estratificada.

    Solo se separa test. La selección de modelo y de umbral se hace con
    validación cruzada dentro de train, así que no hace falta un conjunto
    de validación aparte.

    Args:
        df: DataFrame con los datos completos.
        test_size: Fracción reservada para el conjunto de test.
        semilla: Semilla para la aleatoriedad.

    Returns:
        Tupla (train, test).
    """
    df_train, df_test = train_test_split(
        df, test_size=test_size, stratify=df[TARGET], random_state=semilla
    )
    return df_train, df_test


def x_y(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Separa features y target."""
    X = df[FEATURES]
    y = df[TARGET]
    return X, y
