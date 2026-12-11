# Ejemplos de la API

Arranque: `uv run uvicorn mlops_course.api:app --host 127.0.0.1 --port 8000`
Documentación interactiva: http://127.0.0.1:8000/docs

## GET /health

```bash
curl -X GET http://127.0.0.1:8000/health
```

Respuesta (200):

```json
{"status": "ok", "model_version": 8}
```

## POST /predict: entrada válida

```bash 
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"age": 63, "sex": 1, "cp": 1, "trestbps": 145, "chol": 233, "fbs": 1,
       "restecg": 2, "thalach": 150, "exang": 0, "oldpeak": 2.3, "slope": 3,
       "ca": 0, "thal": 6}'
```

Respuesta (200):

```json
{"prediccion": 0, "probabilidad": 0.1655, "umbral": 0.45, "model_version": 8}
```

## POST /predict: entrada inválida

`cp = 9` no es un código admitido y `target` no debe enviarse.

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"age": 63, "sex": 1, "cp": 9, "trestbps": 145, "chol": 233, "fbs": 1,
       "restecg": 2, "thalach": 150, "exang": 0, "oldpeak": 2.3, "slope": 3,
       "ca": 0, "thal": 6, "target": 1}'
```

Respuesta (422):

```json
{"detail": [
  {"type": "literal_error", "loc": ["body", "cp"],
   "msg": "Input should be 1, 2, 3 or 4", "input": 9},
  {"type": "extra_forbidden", "loc": ["body", "target"],
   "msg": "Extra inputs are not permitted", "input": 1}
]}
```