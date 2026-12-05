# 🛡️ PhishGuard · Proyecto 3: Red Neuronal vs Modelo Tradicional

App web en **Streamlit** que analiza una URL con **dos modelos a la vez** y muestra los resultados lado a lado:

| Modelo | Qué muestra la app |
| --- | --- |
| **Modelo tradicional:** SVM gaussiano (RBF), el modelo final elegido en el RDA1 | Clase predicha (Benigna / Phishing) |
| **Red neuronal:** Keras 22 → 32 → 16 → 1 (ReLU, Dropout 0.2, L2, salida sigmoide) | Clase predicha y la probabilidad que entrega `predict()` |

También indica **si ambos modelos coinciden** y muestra una **tabla de métricas de prueba** (accuracy, precision, recall y F1) leída de `models/metricas.json`, el archivo que exporta el notebook.

🌐 **Demo en línea:** <https://phishguard-p3-18371.azurewebsites.net> (Azure App Service; la entrega oficial se ejecuta en local, ver abajo).

## 📁 Estructura

```text
proyecto3/
├── app.py                     # Interfaz web (sin lógica de ML)
├── requirements.txt           # incluye tensorflow
├── README.md
├── .streamlit/config.toml     # tema claro
├── src/
│   ├── config.py              # 22 variables (FEATURES) y rutas a models/
│   ├── extractor.py           # URL → DataFrame 1×22 (mismo extractor validado en RDA1)
│   ├── predictor.py           # predecir_dual(url): escala y predice con ambos modelos
│   ├── validar_extractor.py   # comprueba que el extractor coincide con Dataset.csv
│   └── train_keras.py         # entrenamiento de las redes (Integrante 1)
├── models/                    # archivos exportados desde el notebook
│   ├── scaler.joblib              # StandardScaler compartido por ambos modelos de producción
│   ├── modelo_red.keras           # red ganadora (model.save)
│   ├── modelo_tradicional.joblib  # SVM gaussiano (joblib)
│   ├── metricas.json              # métricas de prueba (20 %) de ambos modelos + umbral de la red
│   ├── modelo_red_eval.keras      # red entrenada con el 80 % (la que se evalúa en el notebook)
│   ├── scaler_eval.joblib         # escalador ajustado solo con el 80 % de entrenamiento
│   └── experimento_keras.json     # resumen del experimento de las 3 arquitecturas
└── notebooks/
    ├── Proyecto3_Redes_Neuronales.ipynb   # notebook de entrega
    └── curvas_perdida_modelos.png         # curvas de pérdida/accuracy (las muestra la app)
```

## 🔌 Flujo de una predicción

```text
URL → extractor.py (22 variables) → scaler.joblib → ┬→ modelo_tradicional.joblib.predict() → clase SVM
                                                     └→ modelo_red.keras.predict() → p = P(phishing) → clase (p ≥ umbral)
```

- La URL pasa por **el mismo preprocesamiento del entrenamiento**, cargado desde los archivos exportados: mismas 22 variables, mismo orden y mismo `StandardScaler`.
- La app muestra `p` como nivel de riesgo y la **probabilidad de la clase predicha**: `p` si la red predice phishing y `1 − p` si predice benigna.

## 🎚️ Umbral de decisión de la red: 0.80

El corte por defecto es `0.5`. El notebook (sección **3.6**) muestra que, por el `class_weight='balanced'`, la red con `0.5` genera muchas falsas alarmas (Precision 78,03 %). Por eso el umbral se eligió **en el conjunto de validación** de Keras (`validation_split=0.2`), sin tocar el 20 % de prueba, maximizando el F1:

| Modelo (20 % de prueba, 23.047 URLs) | Accuracy | Precision | Recall | F1 |
| --- | --- | --- | --- | --- |
| SVM gaussiano (RBF) | 96,69 % | 84,28 % | 94,67 % | 89,17 % |
| Red neuronal · umbral 0.50 (referencia) | 95,57 % | 78,03 % | 96,32 % | 86,22 % |
| **Red neuronal · umbral 0.80 (ganador)** | **97,42 %** | **89,78 %** | 92,65 % | **91,19 %** |

- No se reentrena nada: cambia solo la regla que convierte la probabilidad en clase.
- Los resultados con `0.5` se reportan igual en el notebook y en `metricas.json` (`red_neuronal_umbral_05`).
- Como comprobación de justicia, al SVM también se le ajustó el umbral con el mismo procedimiento (F1 90,91 %), y la red sigue ganando.
- La app lee el umbral desde `metricas.json` (`red_neuronal.umbral`). Si no estuviera, usaría `0.5`.

## 🚀 Ejecutar la app (local)

Requisitos: **Python 3.12** (también se probó con 3.13). Desde la **raíz del repositorio**:

```bash
# 1) Crear y activar un entorno virtual
python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # macOS / Linux

# 2) Instalar dependencias
pip install -r proyecto3/requirements.txt

# 3) Ejecutar la app (desde la carpeta proyecto3/)
cd proyecto3
python -m streamlit run app.py
```

Se abre en <http://localhost:8501>. La primera predicción tarda unos segundos mientras carga TensorFlow; las siguientes son inmediatas.

## 📓 Reproducir el notebook

1. Descargar `Dataset.csv` (el mismo de Kaggle del RDA1) y ponerlo en la **raíz del repositorio** (o en `proyecto3/data/`).
2. Con el mismo entorno virtual: `pip install jupyter matplotlib`.
3. Abrir `proyecto3/notebooks/Proyecto3_Redes_Neuronales.ipynb` y ejecutar **todas las celdas en orden** (*Run All*). La semilla está fijada con `keras.utils.set_random_seed(42)` y la división es `train_test_split(..., test_size=0.2, stratify=y, random_state=42)`, igual que en el RDA1.
4. El notebook vuelve a generar los archivos de `models/`, que son los que usa la app.

## ✅ Verificación del extractor (opcional)

Con `Dataset.csv` en la raíz del repo:

```bash
cd proyecto3
python -m src.validar_extractor 1000
# → 22/22 variables idénticas al dataset.
```

## 🗺️ Dónde está cada requisito

| Requisito | Dónde |
| --- | --- |
| Misma limpieza y división del RDA1 | Notebook, Parte 1 |
| Red Keras, semilla 42, curvas de pérdida y accuracy, épocas | Notebook, Parte 2 |
| Comparación con el mismo test, tabla y conclusión | Notebook, Parte 3 (3.4–3.7) |
| Exportación (`model.save`, joblib, `metricas.json`) | Notebook, 3.6.7–3.9 y `models/` |
| App: un formulario, ambos modelos, coincidencia, probabilidad de la red | `app.py` → `src/predictor.py` |
| Tabla de métricas leída del archivo | `app.py`, página "Modelos y métricas" (`metricas.json`) |

## 👥 Equipo

Alejandro Flores · Paul Rosero · Gloria Chushig. Proyecto académico de Inteligencia Artificial, Semestre 6.
