import json

import joblib
import pandas as pd
import pytest
from pydantic import ValidationError

from mlops_course.config import load_config, resolve_path
from mlops_course.data import CATEGORIAS, FEATURES
from mlops_course.models import build_estimator, build_pipeline
from mlops_course.predict import load_model, predict_df
from mlops_course.schemas import Paciente, Prediccion

EJEMPLO = {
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


def pendiente(funcion, *args):
    """Ejecuta `funcion`; si es un TODO sin resolver, salta el test."""
    try:
        return funcion(*args)
    except NotImplementedError as error:
        pytest.skip(str(error))


@pytest.fixture
def datos_pequenos() -> pd.DataFrame:
    """40 pacientes inventados, con todos los códigos de cada categórica."""
    filas = []
    for i in range(40):
        fila = {
            "age": 30 + i,
            "trestbps": 110 + i,
            "chol": 180 + 2 * i,
            "thalach": 120 + i,
            "oldpeak": (i % 5) * 0.5,
        }
        for col, codigos in CATEGORIAS.items():
            fila[col] = codigos[i % len(codigos)]
        fila["target"] = int(i < 20)
        filas.append(fila)
    return pd.DataFrame(filas)


def test_configuracion_dev_sin_rutas_absolutas():
    cfg = load_config("dev")
    assert cfg["entorno"] == "dev"
    assert not cfg["datos"]["ruta"].startswith("/")
    assert resolve_path(cfg["datos"]["ruta"]).exists()


def test_factory_rechaza_tipos_desconocidos():
    with pytest.raises(ValueError, match="no soportado"):
        build_estimator("modelo_inventado")


def test_pipeline_devuelve_probabilidad_y_clase(datos_pequenos):
    model = pendiente(build_pipeline, "regresion_logistica", {"max_iter": 500})
    model.fit(datos_pequenos[FEATURES], datos_pequenos["target"])
    resultado = pendiente(predict_df, model, datos_pequenos, 0.5)
    assert list(resultado.columns) == ["probabilidad", "prediccion"]
    assert len(resultado) == len(datos_pequenos)
    assert resultado["probabilidad"].between(0, 1).all()
    assert set(resultado["prediccion"]) <= {0, 1}


def test_pipeline_tolera_ausentes(datos_pequenos):
    model = pendiente(build_pipeline, "regresion_logistica", {"max_iter": 500})
    model.fit(datos_pequenos[FEATURES], datos_pequenos["target"])
    nueva = datos_pequenos.head(1).assign(ca=None, thal=None)
    assert pendiente(predict_df, model, nueva, 0.5).shape == (1, 2)


def test_artefacto_guardado_se_carga_y_predice(datos_pequenos, tmp_path):
    # Guardamos un modelo y sus metadatos en una carpeta temporal
    model = build_pipeline("regresion_logistica", {"max_iter": 500})
    model.fit(datos_pequenos[FEATURES], datos_pequenos["target"])
    joblib.dump(model, tmp_path / "model.joblib")
    (tmp_path / "metadata.json").write_text(
        json.dumps({"model_version": 0, "umbral": 0.45}), encoding="utf-8"
    )
    cfg = {
        "artefactos": {
            "modelo": str(tmp_path / "model.joblib"),
            "metadatos": str(tmp_path / "metadata.json"),
        }
    }
    # Lo cargamos con la misma función que usan el batch y la API
    modelo, metadatos = load_model(cfg)
    resultado = predict_df(modelo, datos_pequenos, metadatos["umbral"])
    assert len(resultado) == len(datos_pequenos)


def test_contrato_de_entrada_acepta_el_ejemplo():
    assert Paciente(**EJEMPLO).age == 63


@pytest.mark.parametrize(
    "cambio",
    [
        {"age": 250},
        {"oldpeak": -1},
        {"cp": 5},
        {"target": 1},
        {"campo_extra": 1},
    ],
)
def test_contrato_de_entrada_rechaza_valores_invalidos(cambio):
    with pytest.raises(ValidationError):
        Paciente(**(EJEMPLO | cambio))


def test_contrato_de_salida():
    Prediccion(prediccion=1, probabilidad=0.7, umbral=0.45, model_version=3)
    with pytest.raises(ValidationError):
        Prediccion(prediccion=1, probabilidad=1.7, umbral=0.45, model_version=3)
