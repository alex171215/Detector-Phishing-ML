# 🛡️ PhishGuard · Proyecto 3: Red Neuronal vs Modelo Tradicional

App web en **Streamlit** que analiza una URL con **dos modelos a la vez** y muestra los resultados lado a lado:

| Modelo | Qué muestra la app |
| --- | --- |
| **Modelo tradicional:** SVM gaussiano (RBF), el ganador del RDA1 | Clase predicha (Benigna / Phishing) |
| **Red neuronal:** Keras 22 → 32 → 16 → 1 (ReLU, Dropout 0.2, L2, salida sigmoide) | Clase predicha y la probabilidad de esa clase que entrega `predict()` |

También indica **si ambos modelos coinciden** y muestra una **tabla de métricas de prueba** (accuracy, precision, recall y F1) leída de `models/metricas.json`.

## 📁 Estructura

```text
proyecto3/
├── app.py                     # Interfaz web (sin lógica de ML)
├── requirements.txt
├── README.md
├── src/
│   ├── config.py              # 22 variables (FEATURES) y rutas a models/
│   ├── extractor.py           # URL → DataFrame 1×22 (mismo extractor validado en RDA1)
│   ├── predictor.py           # predecir_dual(url): escala y predice con ambos modelos
│   ├── validar_extractor.py   # comprueba que el extractor coincide con Dataset.csv
│   └── train_keras.py         # entrenamiento de las redes (Integrante 1)
├── models/                    # archivos exportados desde el notebook
│   ├── scaler.joblib              # StandardScaler (100 % de los datos), compartido por ambos modelos
│   ├── modelo_red.keras           # red ganadora reentrenada con el 100 %
│   ├── modelo_tradicional.joblib  # SVM gaussiano reentrenado con el 100 %  (Parte 3)
│   └── metricas.json              # métricas de prueba (20 %) de ambos modelos  (Parte 3)
└── notebooks/
    └── Proyecto3_Redes_Neuronales.ipynb
```

## 🔌 Flujo de una predicción

```text
URL → extractor.py (22 variables) → scaler.joblib → ┬→ modelo_tradicional.joblib → clase SVM
                                                     └→ modelo_red.keras.predict() → P(phishing) → clase (P ≥ umbral)
```

La URL pasa por **el mismo preprocesamiento del entrenamiento**, cargado desde los archivos exportados: mismas 22 variables, mismo orden y mismo `StandardScaler`.

La red muestra la **probabilidad de phishing `p` que entrega `predict()`**, con una marca en el **umbral de decisión**: si `p ≥ umbral` la clase es phishing. También indica la probabilidad de la clase predicha (`p` o `1 − p`).

### Umbral de decisión de la red
El umbral **no está escrito en el código**: se elige en el notebook consolidado (`notebooks/Proyecto3_Redes_Neuronales.ipynb`, sección 3.6) sobre el **conjunto de validación** de la red, sin usar el 20 % de prueba, maximizando el F1 de la clase phishing (`umbral = 0.80`). Se exporta en `models/metricas.json` (`red_neuronal.umbral`) y la app lo lee de ahí. Si el archivo no lo trae, la app usa 0.5.

### Resultados finales en el 20 % de prueba (23.047 URLs)
| Modelo | Accuracy | Precision | Recall | F1-Score |
| :--- | :---: | :---: | :---: | :---: |
| **SVM Gaussiano (RBF)** | 96,69 % | 84,28 % | **94,67 %** | 89,17 % |
| **Red Neuronal Keras (umbral 0.50)** | 95,57 % | 78,03 % | 96,32 % | 86,22 % |
| **Red Neuronal Keras (umbral 0.80) 🏆** | **97,42 %** | **89,78 %** | 92,65 % | **91,19 %** |

## 🚀 Instalación y ejecución (local)

Desde la **raíz del repositorio**:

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

## ✅ Verificación del extractor (opcional)

Con `Dataset.csv` en la raíz del repo (o en `data/`):

```bash
cd proyecto3
python -m src.validar_extractor 1000
# → 22/22 variables idénticas al dataset.
```

## ℹ️ Notas

- Si todavía no existe `modelo_tradicional.joblib`, la app funciona solo con la red neuronal y la tarjeta del SVM se ve como **"pendiente"**. En cuanto el notebook exporte el archivo, se activa sola, sin tocar el código.
- Las métricas **no están escritas a mano**: la tabla se llena desde `metricas.json`. Si el archivo no existe, la app lo indica.

## 👥 Equipo

Alejandro Flores · Paul Rosero · Gloria Chushig. Proyecto académico de Inteligencia Artificial, Semestre 6.
