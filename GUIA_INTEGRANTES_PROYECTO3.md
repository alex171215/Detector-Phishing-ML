# 🛡️ GUÍA MAESTRA DE ASIGNACIÓN: PROYECTO 3
## Clasificación con Redes Neuronales vs Modelo Tradicional y Aplicación Web
**Asignatura:** Inteligencia Artificial · 6to Semestre · Ingeniería en Sistemas de Información  
**Dataset:** `Dataset.csv` (115.231 URLs únicas, 22 variables numéricas, clasificación binaria de phishing)

---

## 🧭 ¿CÓMO USAR ESTA GUÍA EN EL GRUPO? (PASO A PASO)
1. **Revisen la Tabla de Selección de Roles** que está a continuación y decidan qué rol tomará cada integrante según sus fortalezas o preferencias.
2. Cada integrante abre su propio entorno o Agente de IA (en Antigravity, Claude, ChatGPT, etc.).
3. Copia el **Prompt exacto** de su rol correspondiente y se lo pega a su Agente para que construya su parte sin pisar el código de los demás.
4. Siguen el cronograma de integración al final del documento para unir los archivos.

---

## 🎯 TABLA DE DECISIÓN: ¿QUÉ ROL DEBERÍAS ESCOGER?

| Rol | Título de la Especialidad | ¿Para quién es ideal este rol? | ¿Qué archivos y entregables genera? |
| :--- | :--- | :--- | :--- |
| **Integrante 1** | **Especialista en Redes Neuronales (Keras / Deep Learning)** | Quien quiera enfocarse en diseñar redes con Keras, capas `Dense`, `Dropout`, `L2`, balanceo con `class_weight` y análisis gráfico de curvas de pérdida. | • Código de los 3 modelos en Keras.<br>• Gráficas de Pérdida vs Época y diagnóstico.<br>• Archivo `modelo_red.keras` reentrenado al 100%. |
| **Integrante 2** | **Especialista en Preprocesamiento, Benchmark y Métricas** | Quien prefiera la preparación estadística de datos, la rigurosidad científica de la partición 80/20 sin fuga de datos, y el cálculo de matrices de confusión y métricas (F1, Recall, Precision). | • Partición y `StandardScaler`.<br>• Evaluación del SVM Gaussiano RBF vs Red.<br>• Archivo `metricas.json` y `scaler.joblib`.<br>• Análisis comparativo en Markdown. |
| **Integrante 3** | **Especialista en Aplicación Web y Despliegue (Streamlit)** | Quien disfrute construir interfaces interactivas, diseño visual limpio, integración de modelos en tiempo real y empaquetado para que el proyecto corra localmente. | • Interfaz web interactiva `app.py`.<br>• Extractor de 22 variables `extractor.py`.<br>• Inferencia dual simultánea `predictor.py`.<br>• `requirements.txt` y `README.md`. |

---

## 📌 DIRECTRICES OFICIALES DEL DOCENTE (AUDIOS 087 Y 088)
En las consultas realizadas directamente al docente de la materia se establecieron las siguientes definiciones innegociables:

1. **Rango de Arquitecturas (Máximo 3 Modelos)**:
   * No probar más de 3 arquitecturas para optimizar tiempo y enfoque.
   * Con 22 variables de entrada, **iniciar en 32 neuronas** (16 es insuficiente).
   * **Incluir regularización preventiva desde el inicio**: dado que el sobreajuste es inherente a estos datos, las arquitecturas deben incorporar de una vez **Dropout(0.2)** y penalización **L2 (`kernel_regularizer=regularizers.l2(0.001)`)**.
2. **Balanceo con `class_weight` en Keras**:
   * Como el dataset tiene solo un 14.4% de phishing, es **obligatorio calcular y aplicar `class_weight`** en el entrenamiento (`model.fit`) para balancear la penalización sobre la clase minoritaria.
3. **Criterio de Selección: Las Gráficas de Pérdida**:
   * Las **gráficas de Pérdida vs Época son las únicas que determinan si la red está bien o mal**.
   * El *classification report* solo sirve al final para medir el desempeño, pero no revela la dinámica de convergencia de la red.
   * Se comparan las curvas de pérdida de los 3 modelos y se elige el que tenga menor pérdida de validación sin sobreajuste.
4. **Flujo de Evaluación y Reentrenamiento al 100% para Producción**:
   * **Fase 1 (Evaluación en 20% test)**: Con el 80% train se eligen la arquitectura y las épocas óptimas (`validation_split=0.2`). Con el 20% test se evalúa y compara formalmente la red contra el SVM Gaussiano RBF (`metricas.json`).
   * **Fase 2 (Producción App Web)**: Una vez elegida la red ganadora y su número de épocas, se reentrena la arquitectura con el **100% de los datos** y se exporta a `modelo_red.keras` y `scaler.joblib` para la aplicación web.

---

## 👥 RESUMEN VISUAL DE LA DIVISIÓN

```
┌────────────────────────────────────────────────────────────────────────┐
│                        DIVISIÓN DEL PROYECTO 3                        │
└────────────────────────────────────────────────────────────────────────┘
          │                                 │                                 │
          ▼                                 ▼                                 ▼
   [ INTEGRANTE 1 ]                  [ INTEGRANTE 2 ]                  [ INTEGRANTE 3 ]
  Especialista Keras /              Especialista Benchmark /          Especialista App Web /
    Redes Neuronales                  Métricas y Evaluación             Inferencia Dual
          │                                 │                                 │
  • Semilla determinista (42)       • Partición 80/20 estratificada   • Formulario único Streamlit
  • 3 modelos con Dropout + L2      • StandardScaler (train y 100%)   • Extractor de 22 variables
  • class_weight='balanced'         • Carga/Ajuste SVM Gaussiano      • Inferencia dual simultánea
  • Selección por curva de pérdida  • Matriz Confusión y F1/Recall    • Comparativa lado a lado
  • Reentrenamiento final 100%      • Export: metricas.json & scaler  • Tabla dinámica de métricas
  • Export: modelo_red.keras        • Conclusión técnica justificada  • requirements.txt & README
```

---

# 📋 GUÍAS DETALLADAS POR INTEGRANTE (PROMPTS LISTOS PARA SU AGENTE DE IA)

Copia únicamente el bloque que te corresponde y pégalo a tu Agente de IA.

---

## 🔵 INTEGRANTE 1: Especialista en Redes Neuronales (Keras / Deep Learning)

### 📌 Misión:
Construir, diagnosticar mediante inspección visual de curvas de pérdida, comparar los 3 modelos con Dropout y L2, balancear clases con `class_weight`, y reentrenar la Red Ganadora con el 100% de los datos para exportar `modelo_red.keras` dentro de `proyecto3/notebooks/Proyecto3_Redes_Neuronales.ipynb`.

### 📝 Prompt exacto para el Agente de IA del Integrante 1:
```markdown
Hola Agente. Eres el Especialista en Redes Neuronales para el Proyecto 3 de Inteligencia Artificial (Detección de Phishing en URLs).
Tu tarea exclusiva es desarrollar la sección de experimentación con Redes Neuronales en Keras siguiendo con rigor las instrucciones oficiales del Ingeniero de la asignatura.

Requisitos estrictos que debes programar y documentar:

1. Fijar la semilla de reproducibilidad:
   import tensorflow as tf
   from tensorflow import keras
   from tensorflow.keras import layers, regularizers
   keras.utils.set_random_seed(42)

2. Balanceo de Clases Obligatorio en Keras:
   - Dado el desbalance de clases (14.4% phishing), calcular los pesos balanceados sobre y_train:
     from sklearn.utils.class_weight import compute_class_weight
     pesos = compute_class_weight("balanced", classes=np.unique(y_train), y=y_train)
     class_weights = {0: float(pesos[0]), 1: float(pesos[1])}
   - Pasar class_weight=class_weights en todos los model.fit().

3. Evaluación de las 3 Arquitecturas Oficiales (con Dropout y L2 incorporados):
   - Modelo 1 (2 capas en embudo): 
     22 -> Dense(32, activation='relu', kernel_regularizer=regularizers.l2(0.001)) -> Dropout(0.2)
        -> Dense(16, activation='relu', kernel_regularizer=regularizers.l2(0.001)) -> Dropout(0.2)
        -> Dense(1, activation='sigmoid')
   - Modelo 2 (3 capas en embudo):
     22 -> Dense(32, relu, L2) -> Dropout(0.2) -> Dense(16, relu, L2) -> Dropout(0.2) -> Dense(8, relu, L2) -> Dropout(0.2) -> Dense(1, sigmoid)
   - Modelo 3 (Mayor capacidad):
     22 -> Dense(64, relu, L2) -> Dropout(0.2) -> Dense(32, relu, L2) -> Dropout(0.2) -> Dense(1, sigmoid)
   - Compilación para todos: optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'].
   - Entrenamiento: epochs=40, batch_size=64, validation_split=0.2, class_weight=class_weights, verbose=0.

4. 👁️ Diagnóstico Exclusivo en las Gráficas de Pérdida vs Época:
   - Implementar la función oficial del curso con su paleta de colores:
     AZUL, NAVY, GRIS = '#49A0D6', '#152F75', '#878787'
     def graficar_curvas(hist, titulo, ax=None, clave='loss'):
         if ax is None: fig, ax = plt.subplots(figsize=(8, 4))
         h = hist.history; epocas = range(1, len(h[clave]) + 1)
         ax.plot(epocas, h[clave], color=AZUL, label='Entrenamiento')
         ax.plot(epocas, h['val_' + clave], color=NAVY, label='Validación')
         mejor = int(np.argmin(h['val_' + clave])) + 1
         ax.axvline(mejor, color=GRIS, ls='--', label=f'mínimo validación (época {mejor})')
         ax.set_title(titulo); ax.set_xlabel('Época'); ax.set_ylabel(clave); ax.legend()
   - Graficar las curvas de pérdida de los 3 modelos lado a lado.
   - Justificar que la selección de la red ganadora se basa en la gráfica de pérdida (curva más estable, ausencia de sobreajuste y meseta suave), y determinar visualmente la época óptima de detención (mejor_ep).

5. Fase de Evaluación de la Red Ganadora en Test (coordinado con Integrante 2):
   - Evaluar la red ganadora en el 20% de test (X_test_scaled) para que el Integrante 2 compute las métricas oficiales.

6. Reentrenamiento Final con el 100% de los Datos para la App Web (Instrucción oficial del docente):
   - Una vez ratificada la arquitectura y obtenida mejor_ep:
     scaler_final = StandardScaler()
     X_all_scaled = scaler_final.fit_transform(X)
     pesos_all = compute_class_weight("balanced", classes=np.unique(y), y=y)
     class_weights_all = {0: float(pesos_all[0]), 1: float(pesos_all[1])}
     
     keras.utils.set_random_seed(42)
     modelo_produccion = keras.models.clone_model(modelo_ganador)
     modelo_produccion.compile(optimizer='adam', loss='binary_crossentropy')
     modelo_produccion.fit(X_all_scaled, y, epochs=mejor_ep, batch_size=64, class_weight=class_weights_all, verbose=0)
     
     modelo_produccion.save("proyecto3/models/modelo_red.keras")
     joblib.dump(scaler_final, "proyecto3/models/scaler.joblib")
     print("✅ Modelo final reentrenado al 100% y exportado en 'proyecto3/models/modelo_red.keras'")

Entrega el código con comentarios claros, prolijo y estructurado.
```

---

## 🟢 INTEGRANTE 2: Especialista en Evaluación, Preprocesamiento y Benchmark Comparativo

### 📌 Misión:
Continuar directamente en el notebook maestro **`proyecto3/notebooks/Proyecto3_Redes_Neuronales.ipynb`** (en la **PARTE 3**) para evaluar de forma justa y sin *data leakage* el **SVM Gaussiano RBF** frente a la **Red Neuronal Ganadora (Modelo 1: $32 \to 16 \to 1$)** sobre el 20 % de test (`23.047` registros), generar `metricas.json`, reentrenar el SVM al 100 % para producción y redactar la conclusión comparativa.

> ⚠️ **IMPORTANTE SOBRE EL CUADERNO COMPARTIDO:**  
> NO debes crear un cuaderno aparte, porque la rúbrica exige entregar **un solo notebook reproducible de inicio a fin**. Debes trabajar sobre **`proyecto3/notebooks/Proyecto3_Redes_Neuronales.ipynb`**, respetando las reglas de edición segura indicadas en el prompt para **no dañar las Partes 1 y 2** que ya dejó listas el Integrante 1.

### 📝 Prompt exacto para el Agente de IA del Integrante 2:
```markdown
Hola Agente. Eres el Especialista en Preprocesamiento, Benchmark y Evaluación Comparativa para el Proyecto 3 de Inteligencia Artificial.
Tu tarea es completar la evaluación comparativa en el notebook ya existente:
'proyecto3/notebooks/Proyecto3_Redes_Neuronales.ipynb' (específicamente en la PARTE 3).

🚨 REGLAS ESTRICTAS PARA NO DAÑAR EL NOTEBOOK EXISTENTE:
1. Haz primero una copia de respaldo del archivo 'proyecto3/notebooks/Proyecto3_Redes_Neuronales.ipynb' antes de modificarlo.
2. NO modifiques, NO borres y NO reordenes ninguna celda de la PORTADA, PARTE 1 ni PARTE 2 (ya fueron ejecutadas y validadas por el Integrante 1).
3. Trabaja ÚNICAMENTE insertando tus nuevas celdas de código y Markdown en la 'PARTE 3 · Evaluación y Benchmark Comparativo en Test 20 % (Integrante 2)', manteniendo la 'PARTE 4' intacta al final.
4. Usa un script seguro en Python (manipulando el JSON del .ipynb) o edición localizada, y al terminar verifica que las 14 celdas originales de Parte 1 y 2 sigan intactas con sus salidas y gráficos.

Requisitos metodológicos estrictos que debes programar y documentar:

1. Reutilización exacta de Datos y Partición (Cero Data Leakage):
   - En el notebook maestro ya están cargados y preparados (con limpieza idéntica a RDA1: 115.231 URLs únicas tras eliminar duplicadas):
     FEATURES = [
         "url_len", "dom_len", "tld_len", "subdom_cnt", "path_len", "query_len",
         "is_ip", "is_https",
         "letter_cnt", "digit_cnt", "special_cnt", "eq_cnt", "qm_cnt", "amp_cnt",
         "dot_cnt", "dash_cnt", "under_cnt", "slash_cnt",
         "letter_ratio", "digit_ratio", "spec_ratio", "entropy"
     ]
   - Si ejecutas celdas desde cero en la Parte 3, usa exactamente:
     df = pd.read_csv("../../Dataset.csv").drop_duplicates(subset=["url"]).reset_index(drop=True)
     X = df[FEATURES]; y = df["label"]
     X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=42, stratify=y)
   - Cargar el escalador de evaluación (ajustado SOLO con el 80% de entrenamiento):
     scaler_eval = joblib.load("../models/scaler_eval.joblib")
     X_train_scaled = scaler_eval.transform(X_train)
     X_test_scaled = scaler_eval.transform(X_test)

2. Evaluación Imparcial en el 20 % Test (23.047 registros) — PROHIBIDO USAR LOS MODELOS DEL 100 %:
   - Modelo Tradicional (SVM Gaussiano RBF):
     * Entrenar SOLO con X_train_scaled (NO cargar el .pkl del 100% de RDA1 para evitar fuga de datos):
       from sklearn.svm import SVC
       modelo_svm_eval = SVC(kernel='rbf', C=1.0, class_weight='balanced', probability=True, random_state=42)
       modelo_svm_eval.fit(X_train_scaled, y_train)
       y_pred_svm = modelo_svm_eval.predict(X_test_scaled)
   - Red Neuronal Ganadora (Modelo 1: Embudo 32 -> 16 -> 1):
     * Cargar la versión de evaluación entrenada SOLO con el 80% (NO usar 'modelo_red.keras' del 100%):
       modelo_red_eval = keras.models.load_model("../models/modelo_red_eval.keras")
       y_prob_nn = modelo_red_eval.predict(X_test_scaled, verbose=0).ravel()
       y_pred_nn = (y_prob_nn >= 0.5).astype(int)

3. Métricas y Matrices de Confusión:
   - Graficar lado a lado la Matriz de Confusión del SVM Gaussiano y de la Red Neuronal sobre X_test_scaled.
   - Calcular Accuracy, Precision, Recall y F1-Score de la clase Phishing (1) para ambos modelos.
   - Exportar 'proyecto3/models/metricas.json' (desde el notebook: '../models/metricas.json') con este formato exacto para la App Web:
     {
       "svm_rbf": {
         "nombre": "SVM Gaussiano (RBF)",
         "accuracy": <valor>,
         "precision": <valor>,
         "recall": <valor>,
         "f1": <valor>
       },
       "red_neuronal": {
         "nombre": "Red Neuronal Keras (32-16-1)",
         "accuracy": <valor>,
         "precision": <valor>,
         "recall": <valor>,
         "f1": <valor>
       }
     }

4. Reentrenamiento del Modelo Tradicional al 100 % para Producción:
   - Cargar el escalador final del 100 % ya generado por el Integrante 1:
     scaler_prod = joblib.load("../models/scaler.joblib")
     X_all_scaled = scaler_prod.transform(X)
   - Reentrenar el SVM Gaussiano sobre el 100 % de los datos escalados (así comparte exactamente el mismo scaler.joblib con la Red Neuronal en la App Web) y exportar comprimido:
     modelo_svm_prod = SVC(kernel='rbf', C=1.0, class_weight='balanced', probability=True, random_state=42)
     modelo_svm_prod.fit(X_all_scaled, y)
     joblib.dump(modelo_svm_prod, "../models/modelo_tradicional.joblib", compress=3)

5. Tabla Comparativa y Conclusión Técnica en Markdown (dentro de PARTE 3):
   - Mostrar una tabla comparativa clara con los 4 indicadores (Accuracy, Precision, Recall, F1) y los errores (FP vs FN).
   - Redactar un párrafo técnico respondiendo: ¿la red neuronal clasifica mejor que el modelo tradicional en este problema, y por qué?
     (Analizar que la Red Neuronal alcanza un Recall muy alto ~96.3% omitiendo muy pocos ataques de phishing —solo 122 FN— frente al mayor equilibrio Precision/F1 del SVM Gaussiano RBF, explicando qué conviene más según el costo de falsas alarmas vs ataques no detectados y la velocidad de inferencia en producción).
```

---

## 🟣 INTEGRANTE 3: Especialista en Aplicación Web, Inferencia Dual y Despliegue

### 📌 Misión:
Construir y verificar la aplicación web interactiva en Streamlit (`proyecto3/app.py`), el extractor de características (`extractor.py`), el orquestador de inferencia dual (`predictor.py`), el `requirements.txt` y las instrucciones de ejecución (`README.md`).

### 📝 Prompt exacto para el Agente de IA del Integrante 3:
```markdown
Hola Agente. Eres el Especialista en Aplicación Web y Despliegue para el Proyecto 3 de Inteligencia Artificial.
Tu tarea es construir una aplicación web moderna en Streamlit que permita ingresar una URL y ver la predicción de la Red Neuronal y del Modelo Tradicional (SVM) de forma simultánea.

Requisitos estrictos que debes programar:

1. Arquitectura de Inferencia en 'proyecto3/src/':
   - 'config.py': Ya existe en 'proyecto3/src/config.py' con la lista canónica FEATURES (22 variables) y rutas oficiales a 'proyecto3/models/'.
   - 'extractor.py': Función extract_features_from_url(url) que recibe una URL cruda (normalizando 'http://' si falta esquema, igual que src/extractor.py de RDA1) y devuelve un DataFrame de 1x22 en el orden EXACTO de config.FEATURES.
   - 'predictor.py': Carga en memoria caché 'models/scaler.joblib', 'models/modelo_tradicional.joblib' y 'models/modelo_red.keras'.
     * Función predecir_dual(url):
       - Extrae las 22 variables en un DataFrame de 1x22 (en el orden de config.FEATURES).
       - Aplica scaler.transform(X) (ambos modelos usan este mismo escalador preentrenado al 100%).
       - Inferencia SVM: clase_svm = int(modelo_tradicional.predict(X_scaled)[0]) (0 = Benigna, 1 = Phishing).
       - Inferencia Keras: prob_clase_1 = float(modelo_red.predict(X_scaled, verbose=0)[0][0]).
         * clase_nn = 1 si prob_clase_1 >= 0.5 sino 0.
         * probabilidad_mostrada = prob_clase_1 si clase_nn == 1 sino (1.0 - prob_clase_1)  # Probabilidad de la clase predicha (rúbrica oficial)
       - Retorna: clase_svm, clase_nn, prob_clase_1, probabilidad_mostrada, coinciden (clase_svm == clase_nn), resumen de URL (host, https, longitud, es_ip).

2. Interfaz de Usuario en 'proyecto3/app.py' (Streamlit):
   - Estética profesional y moderna (azul #4687ff, navy #010e32, fondo blanco).
   - Campo de texto único para ingresar la URL con botón 'Analizar con Ambos Modelos' y botones de prueba rápida (ejemplos benignos y de phishing).
   - Panel Comparativo Lado a Lado (2 columnas):
     * Columna 1 (Modelo Tradicional - SVM Gaussiano RBF): Badge grande de veredicto (Verde = Segura / Benigna, Rojo = Phishing). (No es necesario mostrar probabilidad del SVM).
     * Columna 2 (Red Neuronal - Keras 32-16-1): Badge grande de veredicto + Barra medidora con la probabilidad continua de la clase predicha que entrega predict().
   - Alerta Visual de Consenso / Coincidencia:
     * Si ambos modelos coinciden: Banner verde brillante ("✅ Ambos modelos coinciden en su diagnóstico").
     * Si difieren: Banner ámbar de advertencia ("⚠️ Discrepancia: La Red Neuronal y el SVM difieren en este enlace").
   - Sección de Métricas del Modelo:
     * Tabla con Accuracy, Precision, Recall y F1 leída directamente desde 'proyecto3/models/metricas.json' (¡calculadas en el 20% de test, nunca escritas a mano!).

3. Empaquetado y Documentación:
   - 'proyecto3/requirements.txt':
     streamlit
     tensorflow>=2.15.0
     scikit-learn
     pandas
     numpy
     joblib
     tldextract
   - 'proyecto3/README.md': Guía paso a paso para crear el entorno virtual, instalar dependencias y ejecutar 'streamlit run app.py'.

Asegúrate de que la app funcione fluidamente de forma local sin bloqueos ni errores al cargar TensorFlow.
```

---

## 🛠️ CRONOGRAMA Y FORMA DE INTEGRACIÓN (ESTADO ACTUAL)

1. **Paso 1 — Integrante 1 (✅ YA COMPLETADO)**:
   * Limpió el dataset igual que RDA1 (`115.231` URLs únicas), aplicó la partición `80/20` y calculó `class_weights`.
   * Entrenó los 3 modelos con Dropout + L2, comparó curvas de Pérdida y Accuracy, y eligió al **Modelo 1 ($32 \to 16 \to 1$, época óptima 44)**.
   * Dejó listo `proyecto3/notebooks/Proyecto3_Redes_Neuronales.ipynb` (Partes 1 y 2) y exportó en `proyecto3/models/`: `scaler_eval.joblib`, `modelo_red_eval.keras` (80 % para evaluación justa), `scaler.joblib` y `modelo_red.keras` (100 % para producción).
2. **Paso 2 — Integrante 2 (Siguiente paso)**:
   * Abre `proyecto3/notebooks/Proyecto3_Redes_Neuronales.ipynb` y trabaja **únicamente en la PARTE 3** (sin tocar Partes 1 y 2).
   * Evalúa el SVM Gaussiano RBF (entrenado en 80 %) vs `modelo_red_eval.keras` sobre `X_test_scaled` (`23.047` filas) y genera `metricas.json`.
   * Reentrena el SVM Gaussiano al 100 % sobre `scaler.joblib` y guarda `modelo_tradicional.joblib`.
3. **Paso 3 — Integrante 3 (Después o en paralelo tras recibir `models/`)**:
   * Reutiliza `proyecto3/src/config.py`, crea `extractor.py`, `predictor.py`, `app.py`, `requirements.txt` y `README.md` usando los 4 artefactos finales de `proyecto3/models/` (`scaler.joblib`, `modelo_tradicional.joblib`, `modelo_red.keras`, `metricas.json`).
4. **Paso 4 — Revisión Final Conjunta**:
   * Ejecutar el notebook completo con `Restart Kernel and Run All Cells` para verificar reproducibilidad con semilla 42.
   * Probar la web localmente con casos benignos y de phishing.

---

## 🎓 BANCO DE PREGUNTAS CLAVE PARA LA DEFENSA (VALE EL 50% DE LA NOTA - 6.25 PUNTOS)

El docente evaluará individualmente a cada estudiante. Todos deben dominar estas respuestas:

* **¿Por qué la selección de la red se basó en la gráfica de pérdida y no en el classification report?**  
  *Respuesta:* Tal como nos indicó el docente, el *classification report* solo muestra una foto estática final del rendimiento, pero no revela la dinámica de convergencia ni si la red memorizó ruido. La gráfica de Pérdida vs Época es la única que permite diagnosticar visualmente si hay sobreajuste y verificar que la red converge de manera suave y estable a una meseta horizontal de validación.
* **¿Por qué se utilizó `class_weight='balanced'` en Keras?**  
  *Respuesta:* Porque el dataset presenta un desbalance del 14.4% de phishing frente al 85.6% de benignas. Sin pesos de clase, la red tendería a predecir siempre la clase mayoritaria. `class_weight` penaliza con un factor aproximado de 3.47 los fallos en la clase phishing, forzando al gradiente a ajustar los pesos para detectar los ataques.
* **¿Por qué el modelo exportado a la aplicación web se reentrenó con el 100% de los datos?**  
  *Respuesta:* El conjunto de prueba del 20% es necesario y se reservó estrictamente para evaluar, comparar y ratificar el desempeño científico de los modelos en el notebook (generando `metricas.json`). Sin embargo, para producción en la app web, la buena práctica en Machine Learning exige aprovechar el 100% de los datos disponibles, reentrenando la arquitectura ganadora con el número óptimo de épocas obtenido previamente.
* **¿Por qué las 3 arquitecturas incluyen Dropout y regularización L2 desde el inicio?**  
  *Respuesta:* Con 22 variables y 115.000 registros, el riesgo de sobreajuste es muy alto. El docente recomendó incorporar ambas técnicas de entrada: L2 penaliza magnitudes desproporcionadas en la matriz de pesos ($W$), y Dropout(0.2) apaga neuronas aleatoriamente para evitar que la red dependa de coadaptaciones rígidas, asegurando mesetas de validación planas.
