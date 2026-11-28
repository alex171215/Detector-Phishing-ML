"""
Entrenamiento y experimentación metódica de Redes Neuronales en Keras (Integrante 1).

Aprovecha los 20 núcleos de CPU mediante configuración de hilos en TensorFlow.
Entrena las 3 arquitecturas oficiales, genera las curvas de pérdida y exporta
la red ganadora reentrenada al 100% para la App Web.
"""
import json
import multiprocessing
import os
from pathlib import Path

# Optimización para los 20 núcleos de CPU
cores = multiprocessing.cpu_count() or 8
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "1"

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_class_weight

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, regularizers

# Configurar paralelismo en TensorFlow
tf.config.threading.set_intra_op_parallelism_threads(cores)
tf.config.threading.set_inter_op_parallelism_threads(max(1, cores // 4))

from proyecto3.src import config

# Paleta de colores oficial del curso RDA3
AZUL, NAVY, GRIS, CORAL = "#49A0D6", "#152F75", "#878787", "#FF6849"


def main():
    print(f"=== INICIANDO EXPERIMENTACIÓN KERAS (CPU Cores: {cores}) ===")
    
    # 1. Cargar datos y aplicar limpieza idéntica a RDA1 (src/data.py)
    print(f"Cargando dataset desde {config.RUTA_DATASET}...")
    df = pd.read_csv(config.RUTA_DATASET)
    if "tld" in df.columns:
        df["tld"] = df["tld"].fillna("none")
    if config.COLUMNA_URL in df.columns:
        df = df.drop_duplicates(subset=[config.COLUMNA_URL]).reset_index(drop=True)
    print(f"Dataset limpio (sin duplicados, igual a RDA1): {df.shape[0]} filas, {df.shape[1]} columnas.")
    
    X = df[config.FEATURES]
    y = df[config.COLUMNA_OBJETIVO]
    
    # 2. División estratificada 80/20 (idéntica a RDA1: 92.184 train / 23.047 test)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=config.TEST_SIZE, random_state=config.RANDOM_STATE, stratify=y
    )
    print(f"Train set: {len(X_train)} filas | Test set: {len(X_test)} filas.")
    print(f"% Phishing train: {(y_train.mean()*100):.2f}% | test: {(y_test.mean()*100):.2f}%")
    
    # 3. Escalado exclusivo con train (cero data leakage)
    scaler_eval = StandardScaler()
    X_train_scaled = scaler_eval.fit_transform(X_train)
    X_test_scaled = scaler_eval.transform(X_test)
    config.DIR_MODELOS.mkdir(parents=True, exist_ok=True)
    joblib.dump(scaler_eval, config.DIR_MODELOS / "scaler_eval.joblib")
    
    # 4. Cálculo de class_weights
    pesos = compute_class_weight("balanced", classes=np.unique(y_train), y=y_train)
    class_weights = {0: float(pesos[0]), 1: float(pesos[1])}
    print(f"Pesos de balanceo calculados: {class_weights}")
    
    # 5. Definición de los 3 Modelos Oficiales
    n_features = len(config.FEATURES)
    l2_reg = regularizers.l2(config.L2_PENALTY)
    dropout_rate = config.DROPOUT_RATE
    
    def construir_modelo_1():
        # Modelo 1: 32 -> 16 -> 1 con Dropout y L2 (1.281 parámetros)
        keras.utils.set_random_seed(config.RANDOM_STATE)
        m = keras.Sequential([
            keras.Input(shape=(n_features,)),
            layers.Dense(32, activation="relu", kernel_regularizer=l2_reg),
            layers.Dropout(dropout_rate),
            layers.Dense(16, activation="relu", kernel_regularizer=l2_reg),
            layers.Dropout(dropout_rate),
            layers.Dense(1, activation="sigmoid"),
        ], name="Modelo_1_Embudo_32_16")
        m.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
        return m

    def construir_modelo_2():
        # Modelo 2: 32 -> 16 -> 8 -> 1 con Dropout y L2 (1.409 parámetros)
        keras.utils.set_random_seed(config.RANDOM_STATE)
        m = keras.Sequential([
            keras.Input(shape=(n_features,)),
            layers.Dense(32, activation="relu", kernel_regularizer=l2_reg),
            layers.Dropout(dropout_rate),
            layers.Dense(16, activation="relu", kernel_regularizer=l2_reg),
            layers.Dropout(dropout_rate),
            layers.Dense(8, activation="relu", kernel_regularizer=l2_reg),
            layers.Dropout(dropout_rate),
            layers.Dense(1, activation="sigmoid"),
        ], name="Modelo_2_Embudo_32_16_8")
        m.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
        return m

    def construir_modelo_3():
        # Modelo 3: 64 -> 32 -> 1 con Dropout y L2 (3.585 parámetros)
        keras.utils.set_random_seed(config.RANDOM_STATE)
        m = keras.Sequential([
            keras.Input(shape=(n_features,)),
            layers.Dense(64, activation="relu", kernel_regularizer=l2_reg),
            layers.Dropout(dropout_rate),
            layers.Dense(32, activation="relu", kernel_regularizer=l2_reg),
            layers.Dropout(dropout_rate),
            layers.Dense(1, activation="sigmoid"),
        ], name="Modelo_3_Capacidad_64_32")
        m.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
        return m

    constructores = [
        ("Modelo 1: Embudo 32 → 16", construir_modelo_1),
        ("Modelo 2: Embudo 32 → 16 → 8", construir_modelo_2),
        ("Modelo 3: Mayor Capacidad 64 → 32", construir_modelo_3),
    ]
    
    historiales = {}
    modelos_entrenados = {}
    tabla_comparativa = []
    
    print("\n--- ENTRENAMIENTO DE LOS 3 MODELOS CANDIDATOS (50 ÉPOCAS CADA UNO) ---")
    for nombre, ctor in constructores:
        print(f"\nEntrenando {nombre}...")
        modelo = ctor()
        h = modelo.fit(
            X_train_scaled, y_train,
            epochs=config.EPOCHS,
            batch_size=config.BATCH_SIZE,
            validation_split=config.VAL_SPLIT,
            class_weight=class_weights,
            verbose=1
        )
        historiales[nombre] = h.history
        modelos_entrenados[nombre] = modelo
        
        vl = h.history["val_loss"]
        best_ep = int(np.argmin(vl)) + 1
        min_vl = float(min(vl))
        final_vl = float(vl[-1])
        final_acc = float(h.history["val_accuracy"][-1])
        total_params = modelo.count_params()
        
        tabla_comparativa.append({
            "Modelo": nombre,
            "Parámetros": total_params,
            "Mejor Época": best_ep,
            "Mínima Val Loss": round(min_vl, 4),
            "Val Loss Final (Ep 50)": round(final_vl, 4),
            "Val Accuracy Final": round(final_acc, 4)
        })
        print(f"-> {nombre} completado | Mínima val_loss: {min_vl:.4f} en época {best_ep} | Final ep 50: {final_vl:.4f}")
    
    df_comp = pd.DataFrame(tabla_comparativa)
    print("\n=== TABLA COMPARATIVA DE ARQUITECTURAS ===")
    print(df_comp.to_string(index=False))
    
    # 6. Graficar las Curvas de Pérdida y Accuracy (2 filas x 3 columnas)
    print("\nGenerando gráficas de Pérdida y Accuracy vs Época...")
    fig, axes = plt.subplots(2, 3, figsize=(18, 9), sharex=True)
    epocas = range(1, config.EPOCHS + 1)
    
    for col_idx, (nombre, _) in enumerate(constructores):
        h = historiales[nombre]
        best_ep = int(np.argmin(h["val_loss"])) + 1

        # Fila 0: Pérdida (Loss)
        ax_l = axes[0, col_idx]
        ax_l.plot(epocas, h["loss"], color=AZUL, lw=2, label="Entrenamiento")
        ax_l.plot(epocas, h["val_loss"], color=NAVY, lw=2, label="Validación")
        ax_l.axvline(best_ep, color=GRIS, ls="--", lw=1.5, label=f"Mínimo val_loss (época {best_ep})")
        ax_l.set_title(nombre, fontsize=12, fontweight="bold")
        if col_idx == 0:
            ax_l.set_ylabel("Pérdida (Binary Crossentropy)")
        ax_l.grid(True, alpha=0.3)
        ax_l.legend(loc="upper right")

        # Fila 1: Exactitud (Accuracy)
        ax_a = axes[1, col_idx]
        ax_a.plot(epocas, h["accuracy"], color=AZUL, lw=2, label="Entrenamiento")
        ax_a.plot(epocas, h["val_accuracy"], color=NAVY, lw=2, label="Validación")
        ax_a.axvline(best_ep, color=GRIS, ls="--", lw=1.5, label=f"Época óptima ({best_ep})")
        ax_a.set_xlabel("Época")
        if col_idx == 0:
            ax_a.set_ylabel("Exactitud (Accuracy)")
        ax_a.grid(True, alpha=0.3)
        ax_a.legend(loc="lower right")
        
    fig.suptitle("Diagnóstico Visual de Curvas de Aprendizaje (Pérdida y Accuracy): Comparación Keras", fontsize=14, fontweight="bold")
    plt.tight_layout()
    
    ruta_grafico = config.DIR_NOTEBOOKS / "curvas_perdida_modelos.png"
    config.DIR_NOTEBOOKS.mkdir(parents=True, exist_ok=True)
    fig.savefig(ruta_grafico, dpi=200)
    print(f"Gráfico guardado en: {ruta_grafico}")
    
    # 7. Selección de la Red Ganadora y Guardado del Modelo de Evaluación (80% train)
    ganador_idx = int(np.argmin([row["Mínima Val Loss"] for row in tabla_comparativa]))
    ganador_nombre = tabla_comparativa[ganador_idx]["Modelo"]
    mejor_ep_ganador = tabla_comparativa[ganador_idx]["Mejor Época"]
    print(f"\n🏆 Red Ganadora seleccionada: {ganador_nombre} (Época óptima: {mejor_ep_ganador})")
    
    modelo_base_ganador = modelos_entrenados[ganador_nombre]
    ruta_eval = config.DIR_MODELOS / "modelo_red_eval.keras"
    modelo_base_ganador.save(ruta_eval)
    print(f"Modelo de evaluación (entrenado solo con 80% train) guardado en: {ruta_eval}")
    
    # 8. Reentrenamiento Final con el 100% de los Datos para Producción (App Web)
    print("\n--- REENTRENAMIENTO AL 100% DE LOS DATOS PARA LA APP WEB ---")
    config.DIR_MODELOS.mkdir(parents=True, exist_ok=True)
    
    scaler_final = StandardScaler()
    X_all_scaled = scaler_final.fit_transform(X)
    joblib.dump(scaler_final, config.RUTA_SCALER)
    print(f"Scaler del 100% guardado en: {config.RUTA_SCALER}")
    
    pesos_all = compute_class_weight("balanced", classes=np.unique(y), y=y)
    class_weights_all = {0: float(pesos_all[0]), 1: float(pesos_all[1])}
    
    # Clonar arquitectura ganadora
    keras.utils.set_random_seed(config.RANDOM_STATE)
    modelo_prod = keras.models.clone_model(modelo_base_ganador)
    modelo_prod.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
    
    print(f"Entrenando modelo de producción con el 100% de datos ({len(X)} filas) durante {mejor_ep_ganador} épocas...")
    modelo_prod.fit(
        X_all_scaled, y,
        epochs=mejor_ep_ganador,
        batch_size=config.BATCH_SIZE,
        class_weight=class_weights_all,
        verbose=1
    )
    
    # Guardar modelo en formato nativo Keras
    modelo_prod.save(config.RUTA_MODELO_RED)
    print(f"✅ Modelo de producción exportado exitosamente en: {config.RUTA_MODELO_RED}")
    
    # 9. Guardar historial y resumen para ensamblar el notebook
    resumen_experimento = {
        "tabla_comparativa": tabla_comparativa,
        "ganador": ganador_nombre,
        "mejor_epoca": mejor_ep_ganador,
        "historiales": {k: {m: [float(v) for v in vals] for m, vals in hist.items()} for k, hist in historiales.items()}
    }
    ruta_json = config.DIR_MODELOS / "experimento_keras.json"
    ruta_json.write_text(json.dumps(resumen_experimento, indent=2), encoding="utf-8")
    print(f"Resultados de experimentación guardados en: {ruta_json}")
    print("\n=== EXPERIMENTACIÓN COMPLETADA CON ÉXITO ===")


if __name__ == "__main__":
    main()
