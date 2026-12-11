"""Contrato de entrada/salida del servicio de predicción.

Lo comparten la API (valida la entrada y la respuesta) y la interfaz Streamlit
(valida la respuesta recibida). Solo depende de Pydantic: la UI no necesita
importar scikit-learn ni cargar el modelo.
"""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

# Paciente de ejemplo
EJEMPLO_VALIDO = {
    "age": 63,
    "sex": 1,
    "cp": 1,
    "trestbps": 145,
    "chol": 233,
    "fbs": 1,
    "restecg": 2,
    "thalach": 150,
    "exang": 0,
    "oldpeak": 2.3,
    "slope": 3,
    "ca": 0,
    "thal": 6,
}


class Paciente(BaseModel):
    """Una fila de entrada: las 13 variables predictoras (nunca `target`)."""

    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={"examples": [EJEMPLO_VALIDO]},
    )

    # Numéricas
    age: int = Field(ge=18, le=100, description="Edad en años")
    trestbps: int = Field(
        ge=60, le=250, description="Presión arterial en reposo (mmHg)"
    )
    chol: int = Field(ge=80, le=700, description="Colesterol sérico (mg/dl)")
    thalach: int = Field(ge=50, le=250, description="Frecuencia cardíaca máxima")
    oldpeak: float = Field(
        ge=0, le=10, allow_inf_nan=False, description="Depresión del ST por ejercicio"
    )

    # Categóricas
    sex: Literal[0, 1] = Field(description="0 mujer, 1 hombre")
    cp: Literal[1, 2, 3, 4] = Field(
        description="Dolor torácico: 1 típica, 2 atípica, 3 no anginoso, 4 asintomático"
    )
    fbs: Literal[0, 1] = Field(description="Glucemia en ayunas > 120 mg/dl")
    restecg: Literal[0, 1, 2] = Field(description="ECG en reposo")
    exang: Literal[0, 1] = Field(description="Angina inducida por ejercicio")
    slope: Literal[1, 2, 3] = Field(description="Pendiente del ST")

    # `ca` y `thal` admiten null (desconocido), como en los datos de entrenamiento:
    ca: Literal[0, 1, 2, 3] | None = Field(
        description="Vasos coloreados (null si se desconoce)"
    )
    thal: Literal[3, 6, 7] | None = Field(
        description="3 normal, 6 defecto fijo, 7 reversible (null si se desconoce)"
    )


class Prediccion(BaseModel):
    """Representa la respuesta validada de POST /predict."""

    # Literal limita la clase a los dos valores posibles del problema binario.
    prediccion: Literal[0, 1] = Field(description="1 = presencia de enfermedad")
    # Las probabilidades y el umbral deben ser números finitos entre 0 y 1.
    probabilidad: float = Field(ge=0, le=1, allow_inf_nan=False)
    umbral: float = Field(ge=0, le=1, allow_inf_nan=False)
    # Una versión no vacía permite identificar qué modelo generó la respuesta.
    model_version: int


class Persona(BaseModel):
    nombre: str
    edad: int = Field(ge=0, le=120)
    altura: float
