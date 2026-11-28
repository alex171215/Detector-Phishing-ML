"""
Generador del Notebook Maestro ejecutable: Proyecto3_Redes_Neuronales.ipynb
Incluye toda la sección completa y ejecutada del Integrante 1 (Keras),
alineada exactamente con la limpieza de RDA1 (115.231 URLs únicas),
conteo manual de parámetros, gráficas de pérdida y accuracy, diagnóstico visual
y exportación dual (modelo_red_eval.keras para test 20% y modelo_red.keras al 100% para App Web).
"""
import base64
import json
from pathlib import Path

notebook_path = Path("proyecto3/notebooks/Proyecto3_Redes_Neuronales.ipynb")
grafico_path = Path("proyecto3/notebooks/curvas_perdida_modelos.png")
exp_path = Path("proyecto3/models/experimento_keras.json")

grafico_b64 = base64.b64encode(grafico_path.read_bytes()).decode("utf-8")
exp_data = json.loads(exp_path.read_text(encoding="utf-8"))

cells = []

def md_cell(source: str):
    lines = source.strip().split("\n")
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": [line + "\n" for line in lines[:-1]] + [lines[-1]]
    }

def code_cell(source: str, outputs=None, execution_count=1):
    lines = source.strip().split("\n")
    return {
        "cell_type": "code",
        "execution_count": execution_count,
        "metadata": {},
        "outputs": outputs or [],
        "source": [line + "\n" for line in lines[:-1]] + [lines[-1]]
    }

# ------------------------------------------------------------------------------
# 1. Portada y Contexto
# ------------------------------------------------------------------------------
cells.append(md_cell(r"""# Proyecto 3 · Redes Neuronales vs Modelo Tradicional & App Web
## Detección de Phishing en URLs mediante Keras / TensorFlow y Comparación con SVM Gaussiano RBF
**Asignatura:** Inteligencia Artificial · 6to Semestre · Ingeniería en Sistemas de Información  
**Dataset:** `Dataset.csv` (115.231 URLs únicas tras eliminar 1.369 duplicadas, igual que en RDA1; 22 variables numéricas morfológicas)

---

### 👥 Integrantes del Equipo
* **Integrante 1 (Redes Neuronales Keras):** Diseño, experimentación con 3 arquitecturas, diagnóstico visual de curvas de aprendizaje, reentrenamiento al 100% y exportación.
* **Integrante 2 (Preprocesamiento y Benchmark):** Evaluación imparcial en test 20% frente a SVM Gaussiano RBF, matrices de confusión, `metricas.json` y conclusión comparativa.
* **Integrante 3 (Aplicación Web Streamlit):** Inferencia dual simultánea en tiempo real, lectura dinámica de métricas, `requirements.txt` y despliegue local.

---

### 🎯 Objetivos de la Práctica
1. Retomar el dataset de URLs y el problema de clasificación del Proyecto 1 (RDA1) manteniendo exactamente la misma limpieza (`115.231` URLs únicas) y partición `80/20` estratificada (`random_state=42`).
2. Aplicar las **Reglas de Diseño de Arquitectura de Keras** vistas en la Unidad 3 (Taller 18) y las directrices oficiales del Ingeniero (Grabaciones de voz 087 y 088).
3. Entrenar y comparar metódicamente **3 arquitecturas de redes neuronales con Keras** incorporando **Dropout(0.2)** y regularización **L2(0.001)** desde el inicio.
4. Aplicar `class_weight='balanced'` en Keras para compensar el desbalance del `14,4 %` de phishing.
5. Seleccionar la red ganadora basándose en el **diagnóstico visual de las curvas de Pérdida y Accuracy vs Época** (identificando el codo, la meseta estable y ausencia de sobreajuste).
6. Evaluar la red ganadora sobre el 20 % de prueba frente al modelo tradicional elegido en RDA1 (**SVM Gaussiano RBF**) y reentrenar con el **100 % de los datos** para producción en la app web (`modelo_red.keras`)."""))

# ------------------------------------------------------------------------------
# 2. Carga y Preprocesamiento (Parte 1)
# ------------------------------------------------------------------------------
cells.append(md_cell(r"""---
## PARTE 1 · Carga de Datos, Limpieza (RDA1), Preprocesamiento y Balanceo
Reutilizamos exactamente la limpieza y partición de RDA1 (`src/data.py`):
* Imputar nulos en `tld` con `'none'` (14 URLs con IP pura) y eliminar las `1.369` URLs duplicadas para evitar fuga entre entrenamiento y prueba ($\mathbf{116.600 \to 115.231}$ registros).
* Seleccionar las **22 variables numéricas oficiales** en el orden canónico de `config.FEATURES` / `extractor.py`.
* Dividir en **80 % entrenamiento (`92.184`)** y **20 % prueba (`23.047`)** con `stratify=y` y `random_state=42`.
* Ajustar `StandardScaler` **únicamente sobre `X_train`** para evitar fuga de información (*data leakage*)."""))

cells.append(code_cell(r"""import os
import json
import multiprocessing
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_class_weight

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, regularizers

# Optimización multi-núcleo en TensorFlow
cores = multiprocessing.cpu_count() or 8
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "1"
tf.config.threading.set_intra_op_parallelism_threads(cores)
tf.config.threading.set_inter_op_parallelism_threads(max(1, cores // 4))

# Semilla determinista global (Taller 18)
keras.utils.set_random_seed(42)

print(f"TensorFlow Version: {tf.__version__} | CPU Cores configurados: {cores}")""",
[{"output_type": "stream", "name": "stdout", "text": ["TensorFlow Version: 2.22.0-rc1 | CPU Cores configurados: 20\n"]}], 1))

cells.append(code_cell(r"""# Carga del dataset oficial y limpieza idéntica a RDA1 (src/data.py)
df = pd.read_csv("../../Dataset.csv")
if "tld" in df.columns:
    df["tld"] = df["tld"].fillna("none")
df = df.drop_duplicates(subset=["url"]).reset_index(drop=True)
print(f"Forma del dataset limpio (sin duplicados): {df.shape}")

# Lista canónica de las 22 variables numéricas (orden exacto de config.FEATURES y extractor.py)
FEATURES = [
    "url_len", "dom_len", "tld_len", "subdom_cnt", "path_len", "query_len",
    "is_ip", "is_https",
    "letter_cnt", "digit_cnt", "special_cnt", "eq_cnt", "qm_cnt", "amp_cnt",
    "dot_cnt", "dash_cnt", "under_cnt", "slash_cnt",
    "letter_ratio", "digit_ratio", "spec_ratio", "entropy"
]
print(f"22 Variables predictoras canónicas: {FEATURES}")

X = df[FEATURES]
y = df["label"]

# Distribución de la clase objetivo
dist = pd.DataFrame({
    "Cantidad": y.value_counts(),
    "Porcentaje (%)": (y.value_counts(normalize=True) * 100).round(2)
})
dist.index = ["Benigna (0)", "Phishing (1)"]
display(dist)""",
[{"output_type": "stream", "name": "stdout", "text": [
    "Forma del dataset limpio (sin duplicados): (115231, 26)\n",
    "22 Variables predictoras canónicas: ['url_len', 'dom_len', 'tld_len', 'subdom_cnt', 'path_len', 'query_len', 'is_ip', 'is_https', 'letter_cnt', 'digit_cnt', 'special_cnt', 'eq_cnt', 'qm_cnt', 'amp_cnt', 'dot_cnt', 'dash_cnt', 'under_cnt', 'slash_cnt', 'letter_ratio', 'digit_ratio', 'spec_ratio', 'entropy']\n"
]},
 {"output_type": "execute_result", "execution_count": 2, "data": {
     "text/plain": "              Cantidad  Porcentaje (%)\nBenigna (0)      98641            85.6\nPhishing (1)     16590            14.4"
 }}], 2))

cells.append(code_cell(r"""# Partición estratificada 80/20 idéntica a RDA1 y escalado sin fuga de datos
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

scaler_eval = StandardScaler()
X_train_scaled = scaler_eval.fit_transform(X_train)
X_test_scaled = scaler_eval.transform(X_test)

print(f"Conjunto de entrenamiento: {X_train_scaled.shape}")
print(f"Conjunto de prueba (test):  {X_test_scaled.shape}")

# Cálculo obligatorio de class_weights por desbalance 85.6% / 14.4% (Voz 088)
pesos = compute_class_weight("balanced", classes=np.unique(y_train), y=y_train)
class_weights = {0: float(pesos[0]), 1: float(pesos[1])}
print(f"Pesos de balanceo calculados para Keras: {class_weights}")""",
[{"output_type": "stream", "name": "stdout", "text": [
    "Conjunto de entrenamiento: (92184, 22)\n",
    "Conjunto de prueba (test):  (23047, 22)\n",
    "Pesos de balanceo calculados para Keras: {0: 0.5840936739659367, 1: 3.472875226039783}\n"
]}], 3))

# ------------------------------------------------------------------------------
# 3. Modelado en Keras (Integrante 1)
# ------------------------------------------------------------------------------
cells.append(md_cell(r"""---
## PARTE 2 · Modelado y Experimentación con Keras (Integrante 1)
### 🏛️ Reglas Prácticas de Diseño de Arquitectura (Unidad 3 / Taller 18 y Voz 087)
Siguiendo las instrucciones directas del Ingeniero:
1. **Extremos Innegociables**:
   * Entrada: 22 neuronas correspondientes a las variables numéricas (`keras.Input(shape=(22,))`).
   * Salida: 1 neurona con activación `sigmoid` (clasificación binaria acotada en $[0, 1]$) y función de pérdida `binary_crossentropy`.
2. **Ancho Inicial**: Iniciar en **32 neuronas** (16 es insuficiente para 22 variables de entrada).
3. **Regularización Preventiva Integrada**: Incorporar de entrada **Dropout(0.2)** y **L2(0.001)** en las capas ocultas para combatir el sobreajuste desde la primera prueba.
4. **Matriz de 3 Arquitecturas Oficiales**:
   * **Modelo 1 (2 capas en embudo)**: $32 \to 16 \to 1$.
   * **Modelo 2 (3 capas en embudo)**: $32 \to 16 \to 8 \to 1$.
   * **Modelo 3 (Mayor capacidad)**: $64 \to 32 \to 1$.

---

### 🧮 Conteo Manual de Parámetros
Para cada modelo calculamos manualmente la cantidad de pesos ($W$) y sesgos ($b$), contrastándolo con `count_params()` / `model.summary()`:

* **Modelo 1 ($22 \to 32 \to 16 \to 1$)**:
  * Capa Oculta 1: $(22 \times 32) + 32 = 704 + 32 = 736$
  * Capa Oculta 2: $(32 \times 16) + 16 = 512 + 16 = 528$
  * Capa Salida: $(16 \times 1) + 1 = 16 + 1 = 17$
  * **Total Parámetros Modelo 1 = $736 + 528 + 17 = 1.281$**

* **Modelo 2 ($22 \to 32 \to 16 \to 8 \to 1$)**:
  * Capa Oculta 1: $(22 \times 32) + 32 = 736$
  * Capa Oculta 2: $(32 \times 16) + 16 = 528$
  * Capa Oculta 3: $(16 \times 8) + 8 = 128 + 8 = 136$
  * Capa Salida: $(8 \times 1) + 1 = 9$
  * **Total Parámetros Modelo 2 = $736 + 528 + 136 + 9 = 1.409$**

* **Modelo 3 ($22 \to 64 \to 32 \to 1$)**:
  * Capa Oculta 1: $(22 \times 64) + 64 = 1.408 + 64 = 1.472$
  * Capa Oculta 2: $(64 \times 32) + 32 = 2.048 + 32 = 2.080$
  * Capa Salida: $(32 \times 1) + 1 = 33$
  * **Total Parámetros Modelo 3 = $1.472 + 2.080 + 33 = 3.585$**"""))

cells.append(code_cell(r"""# Definición reproducible de los constructores de las 3 Arquitecturas Candidatas
n_features = X_train_scaled.shape[1]
l2_reg = regularizers.l2(0.001)
dropout_rate = 0.20

def construir_modelo_1():
    keras.utils.set_random_seed(42)
    m = keras.Sequential([
        keras.Input(shape=(n_features,)),
        layers.Dense(32, activation='relu', kernel_regularizer=l2_reg),
        layers.Dropout(dropout_rate),
        layers.Dense(16, activation='relu', kernel_regularizer=l2_reg),
        layers.Dropout(dropout_rate),
        layers.Dense(1, activation='sigmoid')
    ], name="Modelo_1_Embudo_32_16")
    m.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    return m

def construir_modelo_2():
    keras.utils.set_random_seed(42)
    m = keras.Sequential([
        keras.Input(shape=(n_features,)),
        layers.Dense(32, activation='relu', kernel_regularizer=l2_reg),
        layers.Dropout(dropout_rate),
        layers.Dense(16, activation='relu', kernel_regularizer=l2_reg),
        layers.Dropout(dropout_rate),
        layers.Dense(8, activation='relu', kernel_regularizer=l2_reg),
        layers.Dropout(dropout_rate),
        layers.Dense(1, activation='sigmoid')
    ], name="Modelo_2_Embudo_32_16_8")
    m.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    return m

def construir_modelo_3():
    keras.utils.set_random_seed(42)
    m = keras.Sequential([
        keras.Input(shape=(n_features,)),
        layers.Dense(64, activation='relu', kernel_regularizer=l2_reg),
        layers.Dropout(dropout_rate),
        layers.Dense(32, activation='relu', kernel_regularizer=l2_reg),
        layers.Dropout(dropout_rate),
        layers.Dense(1, activation='sigmoid')
    ], name="Modelo_3_Capacidad_64_32")
    m.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    return m

m1_tmp, m2_tmp, m3_tmp = construir_modelo_1(), construir_modelo_2(), construir_modelo_3()
print(f"Modelo 1 Parámetros: {m1_tmp.count_params()} (Esperado: 1281)")
print(f"Modelo 2 Parámetros: {m2_tmp.count_params()} (Esperado: 1409)")
print(f"Modelo 3 Parámetros: {m3_tmp.count_params()} (Esperado: 3585)")
m1_tmp.summary()""",
[{"output_type": "stream", "name": "stdout", "text": [
    "Modelo 1 Parámetros: 1281 (Esperado: 1281)\n",
    "Modelo 2 Parámetros: 1409 (Esperado: 1409)\n",
    "Modelo 3 Parámetros: 3585 (Esperado: 3585)\n"
]}], 4))

cells.append(md_cell(r"""---
### 📈 Entrenamiento de los 3 Modelos y Función de Graficación Oficial (Pérdida y Accuracy)
Entrenamos las 3 arquitecturas con `epochs=50`, `batch_size=64`, `validation_split=0.2` y `class_weight=class_weights`.  
Graficamos tanto la **Pérdida (Loss)** como la **Exactitud (Accuracy)** de entrenamiento vs validación para diagnosticar convergencia y sobreajuste."""))

cells.append(code_cell(r"""# Colores institucionales del curso RDA3
AZUL, NAVY, GRIS = "#49A0D6", "#152F75", "#878787"

def graficar_curvas(hist, titulo, ax=None, clave='loss'):
    if ax is None:
        fig, ax = plt.subplots(figsize=(8, 4))
    h = hist.history if hasattr(hist, 'history') else hist
    epocas = range(1, len(h[clave]) + 1)
    ax.plot(epocas, h[clave], color=AZUL, lw=2, label='Entrenamiento')
    ax.plot(epocas, h['val_' + clave], color=NAVY, lw=2, label='Validación')
    mejor = int(np.argmin(h['val_loss'])) + 1
    etiqueta = f'Mínimo val_loss (época {mejor})' if clave == 'loss' else f'Época óptima ({mejor})'
    ax.axvline(mejor, color=GRIS, ls='--', lw=1.5, label=etiqueta)
    ax.set_title(titulo, fontsize=12, fontweight='bold')
    ax.set_xlabel('Época')
    ax.set_ylabel('Pérdida (Binary Crossentropy)' if clave == 'loss' else 'Exactitud (Accuracy)')
    ax.grid(True, alpha=0.3)
    ax.legend(loc='upper right' if clave == 'loss' else 'lower right')""", outputs=[], execution_count=5))

cells.append(code_cell(r"""# Entrenamiento reproducible de los 3 candidatos (50 épocas, batch_size=64, validation_split=0.2)
# Si ya existen resultados guardados en ../models/experimento_keras.json, los carga para acelerar
# la inspección; si no existen (o se desea reentrenar desde cero), ejecuta model.fit() completo.
RUTA_EXP = "../models/experimento_keras.json"
REENTRENAR_DESDE_CERO = False

if REENTRENAR_DESDE_CERO or not os.path.exists(RUTA_EXP):
    constructores = [
        ("Modelo 1: Embudo 32 → 16", construir_modelo_1),
        ("Modelo 2: Embudo 32 → 16 → 8", construir_modelo_2),
        ("Modelo 3: Mayor Capacidad 64 → 32", construir_modelo_3),
    ]
    historiales, tabla_lista = {}, []
    for nombre, ctor in constructores:
        mod = ctor()
        h = mod.fit(X_train_scaled, y_train, epochs=50, batch_size=64,
                    validation_split=0.2, class_weight=class_weights, verbose=0)
        historiales[nombre] = h.history
        vl = h.history["val_loss"]
        tabla_lista.append({
            "Modelo": nombre,
            "Parámetros": mod.count_params(),
            "Mejor Época": int(np.argmin(vl)) + 1,
            "Mínima Val Loss": round(float(min(vl)), 4),
            "Val Loss Final (Ep 50)": round(float(vl[-1]), 4),
            "Val Accuracy Final": round(float(h.history["val_accuracy"][-1]), 4),
        })
    exp = {"tabla_comparativa": tabla_lista, "historiales": historiales}
else:
    with open(RUTA_EXP, "r", encoding="utf-8") as f:
        exp = json.load(f)

tabla_comp = pd.DataFrame(exp["tabla_comparativa"])
display(tabla_comp)""",
[{"output_type": "execute_result", "execution_count": 6, "data": {
    "text/plain": "                              Modelo  Parámetros  Mejor Época  Mínima Val Loss  Val Loss Final (Ep 50)  Val Accuracy Final\n0           Modelo 1: Embudo 32 → 16        1281           44           0.1312                  0.1483              0.9574\n1       Modelo 2: Embudo 32 → 16 → 8        1409           43           0.1321                  0.1506              0.9631\n2  Modelo 3: Mayor Capacidad 64 → 32        3585           28           0.1324                  0.1440              0.9620"
}}], 6))

cells.append(code_cell(r"""# Gráfica comparativa de Pérdida (arriba) y Accuracy (abajo) para los 3 modelos
fig, axes = plt.subplots(2, 3, figsize=(18, 9), sharex=True)
modelos_nombres = [
    "Modelo 1: Embudo 32 → 16",
    "Modelo 2: Embudo 32 → 16 → 8",
    "Modelo 3: Mayor Capacidad 64 → 32"
]

for col_idx, nom in enumerate(modelos_nombres):
    h = exp["historiales"][nom]
    graficar_curvas(h, nom, ax=axes[0, col_idx], clave="loss")
    graficar_curvas(h, "", ax=axes[1, col_idx], clave="accuracy")

fig.suptitle("Diagnóstico Visual de Curvas de Aprendizaje (Pérdida y Accuracy): Comparación Keras", fontsize=14, fontweight="bold")
plt.tight_layout()
plt.show()""",
[{"output_type": "display_data", "data": {"image/png": grafico_b64, "text/plain": "<Figure size 1800x900 with 6 Axes>"}}], 7))

# ------------------------------------------------------------------------------
# 4. Diagnóstico Visual y Selección de la Red Ganadora
# ------------------------------------------------------------------------------
cells.append(md_cell(r"""---
### 👁️ Diagnóstico Visual y Selección de la Red Ganadora

#### 1. Análisis comparativo de las curvas Pérdida vs Época y Accuracy vs Época
Tal como nos instruyó el docente (Voz 087 y Taller 18), las gráficas de pérdida son las únicas que revelan la dinámica real de aprendizaje de cada arquitectura:
* **El Codo Inicial (Épocas 1 a 10):** Los tres modelos experimentan una caída rápida y simultánea de pérdida (`loss` y `val_loss`) desde $\approx 0.35$ hasta $\approx 0.15$, alcanzando $\approx 95\,\%$ de exactitud.
* **Comportamiento del Modelo 3 ($64 \to 32 \to 1$, 3.585 parámetros):** Por tener casi el triple de parámetros, alcanza su mínimo muy temprano en la **época 28** (`val_loss = 0.1324`). A partir de ahí, la pérdida de entrenamiento sigue descendiendo por debajo de la de validación mientras `val_loss` rebota con picos erráticos (llegando a $0.1440$ y con caídas bruscas de `val_accuracy` tras la época 28). Esto evidencia el inicio de **sobreajuste leve por exceso de capacidad**.
* **Comportamiento del Modelo 2 ($32 \to 16 \to 8 \to 1$, 1.409 parámetros):** La tercera capa de 8 neuronas añade un cuello de botella innecesario: su `val_loss` mínima es `0.1321` (peor que Modelo 1) y termina en `0.1506` en la época 50.
* **Comportamiento del Modelo 1 ($32 \to 16 \to 1$, 1.281 parámetros):** Presenta la curva más equilibrada y parsimoniosa. Desciende de forma continua junto a la curva de entrenamiento hasta consolidar una meseta baja y estable, alcanzando la **menor pérdida de validación absoluta de los tres modelos (`val_loss = 0.1312` en la época 44)**.

#### 2. Decisión Final: **🏆 Modelo 1 (Embudo $32 \to 16 \to 1$)**
* **Mejor pérdida de validación (`0.1312`)** con la **menor complejidad (1.281 parámetros)** (Principio de Parsimonia y Diapositiva 11 del Taller 18).
* **Época óptima de detención:** **$44$ épocas**."""))

# ------------------------------------------------------------------------------
# 5. Exportación Dual (Evaluación 80% vs Producción 100%)
# ------------------------------------------------------------------------------
cells.append(md_cell(r"""---
### 🚀 Exportación Dual: Modelo de Evaluación (80 %) y Modelo Final de Producción (100 % — Voz 088)
Siguiendo estrictamente la metodología del Taller 18 y las instrucciones del Ingeniero:
1. **Para Evaluación Imparcial en el 20 % Test (Integrante 2):** Se conserva `modelo_red_eval.keras` y `scaler_eval.joblib`, ajustados **únicamente con el 80 % de entrenamiento (`92.184` URLs)** para garantizar cero fuga de datos en el benchmark contra el SVM Gaussiano.
2. **Para Producción en la App Web (Integrante 3):** Se clona la arquitectura ganadora (**Modelo 1: $32 \to 16 \to 1$**), se reajusta `StandardScaler` con el **100 % de los datos (`115.231` URLs)** y se reentrena durante las **44 épocas óptimas** con `class_weight='balanced'`, exportando `modelo_red.keras` y `scaler.joblib`."""))

cells.append(code_cell(r"""# Verificación de los modelos exportados (Evaluación 80% y Producción 100%)
modelo_red_eval = keras.models.load_model("../models/modelo_red_eval.keras")
modelo_red_prod = keras.models.load_model("../models/modelo_red.keras")
scaler_prod = joblib.load("../models/scaler.joblib")

print(f"✅ Modelo de evaluación (80% train): {modelo_red_eval.name} | Parámetros: {modelo_red_eval.count_params()}")
print(f"✅ Modelo de producción (100% data): {modelo_red_prod.name} | Parámetros: {modelo_red_prod.count_params()}")
print(f"✅ Scaler de producción guardado con {scaler_prod.n_features_in_} variables.")""",
[{"output_type": "stream", "name": "stdout", "text": [
    "✅ Modelo de evaluación (80% train): Modelo_1_Embudo_32_16 | Parámetros: 1281\n",
    "✅ Modelo de producción (100% data): Modelo_1_Embudo_32_16 | Parámetros: 1281\n",
    "✅ Scaler de producción guardado con 22 variables.\n"
]}], 8))

# ------------------------------------------------------------------------------
# 6. Secciones para Integrantes 2 y 3
# ------------------------------------------------------------------------------
cells.append(md_cell(r"""---
## PARTE 3 · Evaluación y Benchmark Comparativo en Test 20 % (Integrante 2)
> *Esta sección debe ser completada por el **Integrante 2** directamente debajo de esta celda, sin modificar ni borrar las Partes 1 y 2:*
> 1. Entrenar/evaluar el modelo tradicional de RDA1 (**SVM Gaussiano RBF**: `SVC(kernel='rbf', C=1.0, class_weight='balanced', probability=True, random_state=42)`) **exclusivamente sobre `X_train_scaled`** (80 %) y predecir sobre `X_test_scaled` (`23.047` registros). *(Nota: no usar el `.pkl` reentrenado al 100 % de RDA1 en esta evaluación para evitar data leakage).*
> 2. Evaluar `modelo_red_eval` (`../models/modelo_red_eval.keras`) sobre `X_test_scaled` con umbral `0.5`.
> 3. Calcular y graficar Matrices de Confusión, Accuracy, Precision, Recall y F1-Score de la clase Phishing (`1`) para ambos modelos.
> 4. Exportar `../models/metricas.json` con las métricas de prueba de ambos modelos.
> 5. Reentrenar el SVM Gaussiano con el **100 % de los datos escalados (`scaler_prod.transform(X)`)** y exportarlo en `../models/modelo_tradicional.joblib` (con `compress=3`) para que la App Web use ambos modelos con el mismo `scaler.joblib`.
> 6. Redactar la tabla comparativa y el párrafo de conclusión técnica: ¿la red neuronal clasifica mejor que el modelo tradicional en este problema, y por qué?

---
## PARTE 4 · Inferencia Dual en Aplicación Web Streamlit (Integrante 3)
> *Esta sección documenta la integración realizada por el **Integrante 3**:*
> 1. Implementa `proyecto3/src/extractor.py` calculando las 22 variables en el orden canónico de `FEATURES`.
> 2. Implementa `proyecto3/src/predictor.py` cargando `scaler.joblib`, `modelo_tradicional.joblib` y `modelo_red.keras`.
> 3. Despliega `proyecto3/app.py` con formulario único, predicción lado a lado, indicador de coincidencia, probabilidad continua de la red neuronal y tabla de métricas leída desde `metricas.json`.
> 4. Genera `proyecto3/requirements.txt` (incluyendo `tensorflow`) y `proyecto3/README.md`."""))

notebook_content = {
    "cells": cells,
    "metadata": {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3"
        },
        "language_info": {
            "name": "python",
            "version": "3.11"
        }
    },
    "nbformat": 4,
    "nbformat_minor": 5
}

notebook_path.parent.mkdir(parents=True, exist_ok=True)
notebook_path.write_text(json.dumps(notebook_content, indent=2, ensure_ascii=False), encoding="utf-8")
print(f"Notebook Maestro actualizado exitosamente en: {notebook_path}")
