"""Construcción del pipeline de entrenamiento.

`build_estimator` es una *factory simple*: una función que construye el
clasificador indicado en la configuración y falla de forma explícita si el tipo
no está soportado. No hace falta una jerarquía de clases para esto.
"""

from typing import Any

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.impute import SimpleImputer
from sklearn.dummy import DummyClassifier

from mlops_course.data import CATEGORIAS, CATEGORICAS, NUMERICAS

ESTIMADORES = {
    "regresion_logistica": LogisticRegression,
    "random_forest": RandomForestClassifier,
    "decision_tree": DecisionTreeClassifier,
    "dummy": DummyClassifier
}


def build_estimator(tipo: str, parametros: dict[str, Any] | None = None):
    """Factory simple: devuelve el clasificador sin entrenar."""
    if tipo not in ESTIMADORES:
        raise ValueError(
            f"Tipo de modelo no soportado: {tipo!r}. Usa {list(ESTIMADORES)}"
        )
    return ESTIMADORES[tipo](**(parametros or {}))


def build_pipeline(tipo: str, parametros: dict[str, Any] | None = None) -> Pipeline:
    """Preprocesamiento + clasificador en un único objeto.

    Imputación, escalado y one-hot están dentro del pipeline, así que se
    ajustan solo con los datos de `fit` (train): no hay fuga hacia test.
    """
    #   al tener ausentes en 'ca' y 'thal', hay que imputar antes de StandarScaler
    # y OneHotEncoder
    numericas = Pipeline(                                   
        [
            ("imputar", SimpleImputer(strategy="median")), 
            ("escalar", StandardScaler()),                  
        ]
    )
    categoricas = Pipeline(                                 
        [
            ("imputar", SimpleImputer(strategy="most_frequent")),  
            (
                "codificar",
                OneHotEncoder(                              
                    categories=[[float(v) for v in CATEGORIAS[c]] for c in CATEGORICAS],
                    handle_unknown="ignore",
                ),
            ),
        ]
    )
    preprocesamiento = ColumnTransformer(                   
        [                                                   
            ("numericas", numericas, NUMERICAS),            
            ("categoricas", categoricas, CATEGORICAS),
        ]
    )

    pipeline = Pipeline(
        [
            ("preprocesamiento", preprocesamiento),
            ("clasificador", build_estimator(tipo, parametros)),
        ]
    )

    return pipeline
