# Proyecto final MLOps — Heart Disease (UCI Cleveland)

Clasificación binaria de **presencia de enfermedad cardíaca** con un flujo MLOps
reproducible: datos verificados por hash, pipeline de scikit-learn, experimentos
en MLflow, predicción batch y API HTTP sobre el mismo artefacto.

> **Uso exclusivamente académico.** No es una herramienta de diagnóstico.

| | |
|---|---|
| **Autores** | ⟨Nombre Apellido 1⟩ · ⟨Nombre Apellido 2⟩ |
| **Repositorio** | ⟨https://github.com/usuario/repo⟩ |
| **Commit de entrega** | ⟨hash del commit⟩ |

## 1. Datos

- **Fuente:** UCI Machine Learning Repository, *Heart Disease*, subconjunto Cleveland
  (Janosi, Steinbrunn, Pfisterer y Detrano, 1989). DOI 10.24432/C52P4X. Licencia **CC BY 4.0**.
- **Archivo:** `data/alt/heart_disease.csv`, copia común **cleveland-binary-v1**
  (diccionario y transformaciones en `data/alt/README.md`).
- **SHA-256:** `6d2db9bce9b8181df4f149b4ed34d8873682e093026bcb52e86eae1e8b7fdd58`.
  El entrenamiento lo comprueba contra `data/alt/heart_disease.metadata.json` y se
  detiene si el CSV ha cambiado.
- **Tamaño:** 303 pacientes, 13 variables predictoras y `target` (0 = ausencia,
  1 = presencia): 164 / 139.
- **Partición:** 80 % train / 20 % test, estratificada, semilla 42 → 242 / 61 filas.

**EDA** (`notebooks/alt_heart_disease.ipynb`): se revisaron columnas, tipos, ausentes
y duplicados. Hay 4 valores faltantes en `ca` y 2 en `thal`, que se imputan dentro del pipeline.
**No hay filas duplicadas**.

## 2. Estructura

```text
configs/            dev.yaml y preprod.yaml: datos, modelo, umbral, candidatos, rutas
data/alt/           CSV común, metadatos con el hash y README de datos
data/ejemplos/      entradas de ejemplo para el batch (válida y con errores)
docs/               ejemplos de peticiones a la API
notebooks/          EDA (exploración; no forma parte del flujo)
reports/            evidencias: comparación de modelos, umbrales y predicciones
src/mlops_course/
  config.py         carga de la configuración y rutas relativas a la raíz
  data.py           carga, verificación del hash y partición
  models.py         pipeline: imputación + escalado / one-hot + clasificador
  train.py          validación cruzada, comparación, umbrales, MLflow y artefacto
  predict.py        carga del artefacto y predicción batch con validación
  schemas.py        contrato de entrada/salida (Pydantic)
  api.py            API FastAPI: GET /health y POST /predict
  visualization.py  gráficos (matriz de confusión)
tests/              tests automáticos (pytest)
pyproject.toml, uv.lock   Python 3.12 y dependencias con versiones fijadas
```

## 3. Preparar el entorno

Requisitos: [uv](https://docs.astral.sh/uv/) y Git. `uv` instala Python 3.12 y las
versiones exactas de `uv.lock`.

```bash
git clone ⟨url-del-repo⟩
cd ⟨carpeta-del-repo⟩
uv sync --group dev
```

Todos los comandos se ejecutan desde la raíz del proyecto.

## 4. Comandos

| Paso | Comando |
|---|---|
| Tests | `uv run --group dev pytest` |
| Estilo | `uv run ruff check .` y `uv run ruff format --check .` |
| Comparar modelos (CV en train) | `uv run python -m mlops_course.train --comparar` |
| Tabla de umbrales (CV en train) | `uv run python -m mlops_course.train --umbrales` |
| Entrenar con GridSearch | `uv run python -m mlops_course.train --busqueda` |
| Entrenar el modelo final | `uv run python -m mlops_course.train` |
| Ver experimentos | `uv run mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5001` → http://127.0.0.1:5001 |
| Predicción batch | `uv run python -m mlops_course.predict --input data/ejemplos/pacientes_nuevos.csv --output reports/predicciones.csv` |
| Arrancar la API | `uv run uvicorn mlops_course.api:app --host 127.0.0.1 --port 8000` → http://127.0.0.1:8000/docs |

Entorno de preproducción: añadir `--entorno preprod` a `train` o `predict`. Usa la
misma configuración del modelo y guarda los artefactos en `artifacts/preprod/`.

Orden desde una copia limpia: `uv sync --group dev` → `pytest` → `train` →
`predict` → API.

## 5. Entrenamiento y experimentos

### Diseño

- El preprocesamiento vive dentro del pipeline: imputación (mediana en numéricas,
  moda en categóricas), `StandardScaler` y `OneHotEncoder` con los códigos del
  diccionario. Se ajusta solo con los datos de entrenamiento, así que no hay fuga
  hacia test, y el mismo objeto se usa en batch y en la API.
- Las variables categóricas codificadas con números (`cp`, `thal`, `ca`…) se tratan
  como categorías, no como cantidades.
- Con solo 242 filas de train, en lugar de un conjunto de validación fijo (~49 filas)
  se usa validación cruzada estratificada de 5 folds dentro de train para comparar
  modelos y elegir el umbral. El test se evalúa una sola vez, con el modelo ya
  elegido.

### Comparación con la línea base (`reports/comparacion_cv.csv`)

Validación cruzada en train, umbral 0,5:

| Configuración | ROC AUC | F1 | Precisión | Recall | Accuracy |
|---|---:|---:|---:|---:|---:|
| Línea base (Dummy, clase más frecuente) | 0,500 | 0,000 | 0,000 | 0,000 | 0,541 |
| Regresión logística, C=1 | **0,905** | **0,825** | 0,870 | 0,784 | 0,847 |
| Regresión logística, C=0,1, balanceada | 0,902 | 0,815 | 0,818 | 0,811 | 0,831 |
| Random Forest, profundidad 4 | 0,897 | 0,789 | 0,804 | 0,775 | 0,810 |

La línea base acierta el 54 % por decir siempre "sin enfermedad", pero **no detecta
ningún caso positivo** (recall 0). Por eso la accuracy no sirve como métrica aquí.

Elegimos la **regresión logística con C=1**: tiene el mejor F1 y ROC AUC, y es la
configuración más simple.

### Umbral de decisión (`reports/umbrales_cv.csv`)

Un falso negativo (enfermedad no detectada) es más grave que un **falso
positivo**. El umbral se eligió con probabilidades *out-of-fold* de train:

| Umbral | Recall | Precisión | F1 | Falsos negativos | Falsos positivos |
|---:|---:|---:|---:|---:|---:|
| 0,40 | 0,838 | 0,809 | 0,823 | 18 | 22 |
| **0,45** | **0,829** | **0,860** | **0,844** | **19** | **15** |
| 0,50 | 0,784 | 0,870 | 0,825 | 24 | 13 |

Si pasamos de 0,50 a **0,45** evita 5 falsos negativos a cambio de solo 2 falsos positivos
más, y da mejor F1. Bajar a 0,40 añade 7 falsos positivos para evitar un solo
falso negativo.

### Evaluación final en test (61 filas, una sola vez)

| | ROC AUC | F1 | Precisión | Recall | Accuracy |
|---|---:|---:|---:|---:|---:|
| Validación cruzada (train) | 0,905 | 0,844 | 0,860 | 0,829 | 0,860 |
| **Test** | **0,966** | **0,867** | 0,813 | **0,929** | 0,869 |

Matriz de confusión en test: **TN = 27, FP = 6, FN = 2, TP = 26**. El modelo detecta
26 de los 28 pacientes con enfermedad. Con un test tan pequeño, cada paciente mueve el
recall unos 3,6 puntos, así que la mejor estimación es la de validación cruzada.

### Registro de experimentos (MLflow)

Cada ejecución guarda parámetros, métricas, matrices de confusión y el modelo
registrado como `heart-disease`. Las ejecuciones de `--comparar` guardan parámetros y
métricas de CV de la línea base y los candidatos.

| Ejecución | Configuración | cv_roc_auc | cv_f1 | test_recall | run_id | Versión |
|---|---|---:|---:|---:|---|---:|
| `busqueda-grid` | GridSearchCV (C=0,1, max_iter=500, class_weight=balanced) | 0,902 | 0,810 | 0,964 | e7c4e7e55d79454fa90b4bcf09705c3b | 6 |
| `regresion_logistica` ✅ | C=1, max_iter=1200, umbral 0,45 | 0,905 | 0,844 | 0,929 | 222eae657dce4acc8f9dbba9834934f9 | 8 |

### Trazabilidad del artefacto

`artifacts/metadata.json` relaciona el modelo guardado con:

- su versión en MLflow (`model_version`) y su `mlflow_run_id`;
- el tipo, parámetros y umbral;
- la versión y el SHA-256 de los datos;
- el commit de Git con que se entrenó;
- las métricas de CV y de test.

## 6. Inferencia

El batch y la API cargan el mismo artefacto (`artifacts/model.joblib`) y usan el
umbral guardado en sus metadatos. Las entradas se validan con el esquema `Paciente`
(`schemas.py`): 13 campos, sin `target`, rangos plausibles y solo códigos válidos.

**Contrato de entrada:** 13 campos obligatorios, sin `target` ni campos extra.
Numéricas dentro de rangos plausibles (por ejemplo, edad 18–100); categóricas solo con
los códigos del diccionario (`cp` 1–4, `thal` 3/6/7…). `ca` y `thal` admiten vacío, que
se imputa.

### Batch

```bash
uv run python -m mlops_course.predict --input data/ejemplos/pacientes_nuevos.csv --output reports/predicciones.csv
```

Devuelve cada paciente con `probabilidad`, `prediccion`, `umbral` y `model_version`
(ver `reports/predicciones.csv`). Con `data/ejemplos/pacientes_con_errores.csv` el lote
se detiene e indica la fila y el campo no válido. Si no hay modelo entrenado, avisa de
que hay que ejecutar `train`.

Errores comprensibles:

- Valores no admitidos (`data/ejemplos/pacientes_con_errores.csv`): el lote se
  detiene e indica la fila y el campo, por ejemplo
  `Fila 0 no válida: cp — Input should be 1, 2, 3 or 4`.
- Columna `target` en los datos de inferencia: se rechaza.
- Modelo no disponible* `Error: No existe .../artifacts/model.joblib. Para ello
  tienes que entrenar antes un modelo.`

### API HTTP

```bash
uv run uvicorn mlops_course.api:app --host 127.0.0.1 --port 8000
```

- `GET /health` → `{"status": "ok", "model_version": 8}`
- `POST /predict` → clase, probabilidad, umbral y versión del modelo.
- Entrada inválida → 422 con el campo y el motivo. Sin modelo → 503.

Ejemplos de peticiones y respuestas en `docs/ejemplos_api.md`.


## 7. Decisiones, limitación y siguiente paso

**Decisiones principales**

- Validación cruzada en train en lugar de un conjunto de validación fijo, por el
  tamaño del dataset.
- Regresión logística con C=1: la mejor en CV.
- Umbral 0,45 para reducir falsos negativos.
- Imputación dentro del pipeline para evitar fuga de información..

**Limitación principal:** los datos son de 303 pacientes de un único hospital (Cleveland, 1988), con
un test de 61 filas. Las métricas tienen mucha varianza y el modelo no tiene validez
clínica.

**Siguiente paso:** habría que validar el modelo y el umbral con otro subconjunto del mismo
repositorio UCI, por ejemplo, de otro país, para comprobar si generaliza a otra
población.

## 8. Reparto de responsabilidades

| Integrante | Responsabilidades |
|---|---|
| ⟨Integrante 1⟩ | ⟨p. ej. EDA, datos, pipeline, entrenamiento y MLflow⟩ |
| ⟨Integrante 2⟩ | ⟨p. ej. contrato de entrada, batch, API, tests⟩ |
| Ambos | Revisión cruzada del código, README y demo |