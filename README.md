# Genobit-Biomarker

Modelo simple de **clasificación de estado clínico relacionado con Alzheimer** usando **biomarcadores** y un **Random Forest** en Python.
Este proyecto está pensado principalmente como **portafolio**: muestra un flujo completo de *carga de datos → limpieza → entrenamiento → validación cruzada → guardado de modelo → reporte*.

> Nota: Este repositorio es un ejercicio demostrativo y **no** debe usarse para diagnóstico médico real.

---

## ¿Qué hace este proyecto?

Entrena y evalúa **tres modelos** de clasificación (Random Forest) para predecir la etiqueta clínica `DX`:

- `NC` (Normal Control)
- `MCI` (Mild Cognitive Impairment)
- `AD` (Alzheimer's Disease)

Los modelos se entrenan con:

1. **BLOOD**: biomarcadores en sangre
2. **LCR**: biomarcadores de líquido cefalorraquídeo (CSF/LCR)
3. **COMBINADO**: unión BLOOD + LCR por `PTID`

Cada entrenamiento incluye:

- **Validación cruzada estratificada** (por defecto: 5 folds)
- Métricas: `accuracy`, `f1_macro`, `precision_macro`, `recall_macro`
- Entrenamiento final con todos los datos
- Matriz de confusión y reporte por clase
- Importancia de variables (*feature importances*)
- Guardado del modelo y del label encoder
- Generación de un reporte en texto

---

## Estructura esperada del proyecto

El script principal es:

- `random_forest.py`

El script espera encontrar los CSV en el mismo directorio:

- `Clean_Diagnosis-Blood.csv`
- `Clean_Diagnosis-LCR.csv`

Y generará:

- `models/` (carpeta)
  - `BLOOD_rf.joblib`
  - `BLOOD_label_encoder.joblib`
  - `LCR_rf.joblib`
  - `LCR_label_encoder.joblib`
  - `COMBINADO_rf.joblib`
  - `COMBINADO_label_encoder.joblib`
- `training_report.txt`

---

## Variables usadas (features)

### BLOOD features

- `pT217_F`
- `AB42_F`
- `AB40_F`
- `AB42_AB40_F`
- `pT217_AB42_F`
- `NfL_Q`
- `GFAP_Q`

### LCR features

- `ABETA42`
- `TAU`
- `PTAU`

### Etiqueta (target)

- `DX` con clases válidas: `NC`, `MCI`, `AD`

### Llave de unión para el modelo combinado

- `PTID`

---

## Requisitos

- Python 3.9+ (recomendado)
- Paquetes:
  - `pandas`
  - `scikit-learn`
  - `joblib`

Instalación rápida:

```bash
pip install pandas scikit-learn joblib
```

---

## Cómo ejecutar

Desde la carpeta del repositorio (donde está `random_forest.py`):

```bash
python random_forest.py
```

Verás en consola:

- conteo de filas válidas por dataset
- distribución de clases
- advertencias si hay `PTID` con `DX` diferente entre Blood y LCR (para el combinado)
- métricas por validación cruzada
- confirmación de guardado de modelos
- ruta del reporte final

---

## Detalles del entrenamiento (resumen)

- Algoritmo: `RandomForestClassifier`
- Parámetros principales (tal como están en el script):
  - `n_estimators=200`
  - `min_samples_split=5`
  - `min_samples_leaf=2`
  - `class_weight="balanced"`
  - `random_state=42`
  - `n_jobs=-1`
- Validación cruzada:
  - `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`

---

## Sobre los datos y consideraciones

- Se eliminan filas con valores faltantes (`NaN`) en las features o en `DX`.
- Se filtran clases para usar únicamente `NC`, `MCI`, `AD`.
- En el dataset **COMBINADO**, se hace merge por `PTID` y se valida que `DX` coincida en ambos CSV.
  - Si hay discrepancias, esos registros se eliminan para evitar ruido.

---

## Limitaciones (importante)

Este proyecto:

- es un modelo **simple** (baseline) para fines educativos/portafolio
- evalúa validación cruzada, pero **no** incluye un set externo/hold-out separado
- no incluye ajuste de hiperparámetros (GridSearch/RandomSearch)
- no es un sistema clínico ni está validado médicamente

---

## Próximos pasos (ideas para mejorar)

Si quieres evolucionarlo (opcional):

- Separar train/validation/test (hold-out real)
- GridSearchCV / RandomizedSearchCV
- Calibración de probabilidades
- Curvas ROC / AUC (one-vs-rest)
- Manejo más avanzado de desbalance (SMOTE, etc.)
- Exportar resultados a CSV/JSON además de TXT
- Agregar notebook de exploración (EDA)

---

## Autor

**Ynurex**
Proyecto personal de portafolio.
