# 🚀 ESTADO FINAL Y GUÍA DE CIERRE: PROYECTO 3
## Clasificación con Redes Neuronales (Keras) vs SVM Gaussiano (RBF) & App Web

**Fecha de entrega máxima:** Lunes 07 de diciembre de 2026  
**Defensas individuales (50 % de la nota):** A partir del martes 08 de diciembre de 2026  
**Notebook Oficial Único:** [`proyecto3/notebooks/Proyecto3_Redes_Neuronales.ipynb`](proyecto3/notebooks/Proyecto3_Redes_Neuronales.ipynb)

---

> ### 📌 ACLARACIÓN IMPORTANTE PARA TODO EL EQUIPO
> 1. **¿Sobre qué cuaderno trabajamos desde ahora?**  
>    **Únicamente sobre `proyecto3/notebooks/Proyecto3_Redes_Neuronales.ipynb`.** Ya está consolidado de inicio a fin (incluye el análisis del umbral `0.80`, el histograma, la gráfica `2 × 4`, las barras comparativas, la prueba de justicia del SVM y la verificación final) y ejecutado secuencialmente sin errores (`21/21` celdas de código).  
>    El archivo `Proyecto3_Red_Umbral_0.80.ipynb` queda solo como respaldo histórico y **NO debe editarse ni incluirse en el entregable final**.
> 2. **¿Basta con leer solo este `.md`?**  
>    No trabajen sobre versiones viejas: primero hagan `git pull` (o reciban la carpeta `proyecto3/` actualizada) para tener los últimos cambios de `Proyecto3_Redes_Neuronales.ipynb`, `src/train_keras.py`, `src/predictor.py`, `app.py`, `README.md` y `models/`, y usen este documento como guía de verificación, empaquetado y estudio para la defensa.

---

## 📊 1. AUDITORÍA ACTUAL VS RÚBRICA OFICIAL

Contrastado punto por punto contra `docs/Proyecto 3 - Redes Neuronales vs Modelo Tradicional  App Web.docx`:

| Requisito de la Rúbrica | Estado | Dónde está implementado y verificado |
| :--- | :---: | :--- |
| **1. Punto de partida RDA1 (`115.231` URLs, 22 variables, 80/20, SVM RBF)** | ✅ Completo | `Proyecto3_Redes_Neuronales.ipynb` (Portada y Parte 1) |
| **2. Red neuronal en Keras (semilla `42`, ReLU, Sigmoid, Adam, Dropout, L2, `class_weight`)** | ✅ Completo | `Proyecto3_Redes_Neuronales.ipynb` (Parte 2) y `src/train_keras.py` |
| **3. Curvas Pérdida vs Época y Accuracy (diagnóstico y selección época `44`)** | ✅ Completo | Parte 2 (`2×3`) y Sección `3.6.3` (`2×4` contrastando `0.50` vs `0.80`) |
| **4. Comparación justa en 20 % test (`23.047` filas) + Matriz de Confusión + Conclusión** | ✅ Completo | Secciones `3.4`, `3.6.4`, `3.6.5` (justicia SVM) y `3.8` |
| **5. Exportación de modelos, scaler y `metricas.json`** | ✅ Completo | `proyecto3/models/` (`modelo_red.keras`, `modelo_tradicional.joblib`, `scaler.joblib`, `metricas.json`) |
| **6. Reproducibilidad secuencial sin errores (sin caché oculto)** | ✅ Completo | Todas las `21` celdas ejecutadas en orden (`exec 1` a `exec 21`) |
| **7. App Web Streamlit (1 formulario, lado a lado, coincidencia, prob. red, `metricas.json`)** | ✅ Completo | `proyecto3/app.py`, `src/extractor.py`, `src/predictor.py`, `requirements.txt`, `README.md` |
| **8. Empaquetado final limpio + prueba visual en navegador + defensa oral** | ⏳ **Pendiente grupal** | Ver Sección 3 abajo (limpieza de archivos extra y prueba manual antes del 07 dic) |

---

## 👥 2. ESTADO DETALLADO POR INTEGRANTE

### 🔵 INTEGRANTE 1 (Paul Rosero · Redes Neuronales en Keras)
* [x] Eliminada la bandera `REENTRENAR_DESDE_CERO` en Parte 2 del notebook maestro (entrena directamente con semilla `42`).
* [x] Registrado `BinaryAccuracy(threshold=0.80, name="acc_080")` junto con `"accuracy"` en `Proyecto3_Redes_Neuronales.ipynb` y `src/train_keras.py`.
* [x] Sincronizado `proyecto3/src/train_keras.py` (ejecutado y verificado al 100 % generando la gráfica `2 × 4` en `curvas_perdida_modelos.png`).
* [ ] **Lo que falta (Personal — Defensa):** Repasar la explicación de los 3 modelos (`1.281`, `1.409` y `3.585` parámetros), por qué `val_loss` eligió al Modelo 1 en la época `44` (`0.1312`) y por qué `Dropout(0.2)` + `L2(0.001)` controlaron el sobreajuste.

### 🟢 INTEGRANTE 2 (Gloria Chushig · Benchmark SVM, Justicia Estadística y Verificación)
* [x] Evaluación base `SVM RBF` vs `Red 0.50` sobre el 20 % de prueba (`23.047` filas) y reentrenamiento del SVM al 100 % (`modelo_tradicional.joblib`).
* [x] Integradas en Parte 3 del notebook maestro las barras comparativas (`Métricas` + `Errores FP/FN`) y la **Verificación de justicia del SVM** (`3.6.5`).
* [x] Reordenada la **Verificación Final de artefactos y prueba funcional (`3.7`)** para ejecutarse *después* de exportar `metricas.json` con umbral `0.80`, corrigiendo las aserciones de las 3 claves y usando `umbral_optimo = 0.80`.
* [ ] **Lo que falta (Personal — Defensa):** Repasar la tabla final (`Accuracy 97,42 %`, `Precision 89,78 %`, `Recall 92,65 %`, `F1 91,19 %` frente al SVM `89,17 %` F1), por qué la red con `0.80` reduce los falsos positivos de `900` a `350` y la verificación de justicia (`+0,28 pp` F1).

### 🟣 INTEGRANTE 3 (Alejandro Flores · Umbral `0.80`, App Web Streamlit y Empaquetado)
* [x] Integrado en `Proyecto3_Redes_Neuronales.ipynb` (`3.6`) el histograma logarítmico de `P(phishing)`, el gráfico de codo (`0.80`), la figura `2 × 4` (`0.50` vs `0.80`) y la conclusión final (`3.8`).
* [x] Actualizados `proyecto3/app.py` (pestaña *Modelos y métricas* y FAQ apuntando a sección `3.6`), `src/predictor.py` y `proyecto3/README.md`.
* [x] Validados por consola: `python -m src.validar_extractor 1000` (`22/22 ✅`), `python -m src.predictor` y arranque de Streamlit (`HTTP 200`).
* [ ] **Lo que falta (Cierre y Defensa):** Realizar la prueba visual interactiva completa en el navegador (`http://localhost:8501`) y limpiar la carpeta/ZIP antes de subir la entrega.

---

## ✅ 3. ÚNICAS TAREAS PENDIENTES ANTES DEL LUNES 07 DE DICIEMBRE

La parte de programación, modelado y notebook ya está terminada. Solo faltan estos **4 pasos finales de equipo** antes de entregar:

1. **Limpieza de la carpeta entregable (¡Muy importante!):**  
   Al armar el repositorio o `.zip` final de `proyecto3/`, **NO incluyan** archivos extra que no pertenecen a la entrega:
   * ❌ Excluir `proyecto3/notebooks/Proyecto3_Red_Umbral_0.80.ipynb` (debe entregarse **un solo** notebook: `Proyecto3_Redes_Neuronales.ipynb`).
   * ❌ Excluir `proyecto3/Proyecto 3 - Redes Neuronales vs Modelo Tradicional  App Web (1).docx` (es una copia del enunciado dentro de `proyecto3/`).
   * ✅ Confirmar que SÍ estén dentro del entregable: `notebooks/Proyecto3_Redes_Neuronales.ipynb`, `app.py`, `requirements.txt`, `README.md`, `src/` y `models/` (`modelo_red.keras`, `modelo_tradicional.joblib`, `scaler.joblib`, `metricas.json`, `experimento_keras.json` y archivos de evaluación).

2. **Prueba de instalación limpia en al menos otro computador del grupo:**
   ```bash
   python -m venv .venv
   .venv\Scripts\activate
   pip install -r proyecto3/requirements.txt
   cd proyecto3
   python -m streamlit run app.py
   ```
   *(Verificar que en el equipo donde se proyectará la defensa el martes 8 de diciembre todo instale y abra sin problemas, especialmente `scikit-learn==1.9.1`, `tensorflow` y `tldextract`).*

3. **Prueba visual interactiva en navegador (`http://localhost:8501`):**
   * En **Analizar URL**: probar los 5 botones de ejemplo y al menos 1 URL nueva; verificar veredictos lado a lado, banner de coincidencia/discrepancia, barra con la marca `umbral 0.80` y tabla de las 22 variables.
   * En **Modelos y métricas**: verificar que cargue la tabla leída de `metricas.json`, la tabla de las 3 arquitecturas y la imagen `2 × 4` (`curvas_perdida_modelos.png`).

4. **Preparación grupal de la defensa individual (50 % de la nota — desde el 08 de diciembre):**
   Repasar las preguntas clave de la Sección 4 para que los 3 integrantes respondan con la misma precisión técnica sin importar qué parte les pregunte el docente.

---

## 🛡️ 4. BANCO DE PREGUNTAS CLAVE PARA LA DEFENSA (50 % DE LA NOTA)

1. **¿Por qué eligieron el Modelo 1 (`32 → 16 → 1`) si en las métricas iniciales con `0.50` perdía en F1 frente al SVM?**  
   *Respuesta:* La arquitectura y la época óptima (`44`) se eligen mirando la curva **Pérdida vs Época** (`val_loss = 0.1312`, menor complejidad con `1.281` parámetros y sin sobreajuste). El bajo F1 con `0.50` no era fallo de la red, sino el desplazamiento de probabilidades causado por `class_weight='balanced'`.
2. **¿Por qué ajustar el umbral de `0.50` a `0.80` no produce fuga de datos (*data leakage*)?**  
   *Respuesta:* Porque el barrido de umbrales (`0.30–0.95`) se ejecutó únicamente sobre el conjunto de validación interno de Keras (`18.437` filas). El `20 %` de prueba (`23.047` filas) permaneció intacto hasta la medición final.
3. **¿Por qué al pasar a umbral `0.80` cambia la curva de Accuracy (`2 × 4`) pero la curva de Pérdida queda idéntica?**  
   *Respuesta:* Porque `binary_crossentropy` evalúa directamente la probabilidad continua de la capa `Sigmoid` antes del corte binario. El umbral actúa después de entrenar y no modifica los pesos ni los gradientes.
4. **¿Qué demostró la verificación de justicia con el SVM (`3.6.5`)?**  
   *Respuesta:* Que aun optimizando también el umbral del SVM Gaussiano RBF sobre el mismo conjunto de validación, la Red Neuronal con `0.80` conserva la ventaja en `F1-Score` (`+0,28 pp`) y bloquea muchos menos sitios legítimos (`350` FP frente a `586` del SVM base).
5. **¿Cómo garantiza la app web que aplica el mismo preprocesamiento que el entrenamiento?**  
   *Respuesta:* `src/extractor.py` extrae las mismas `22` variables en el orden canónico (validado `22/22` con `src.validar_extractor`), `src/predictor.py` escala con `models/scaler.joblib` y lee dinámicamente el umbral `0.80` y la tabla de métricas desde `models/metricas.json`.
