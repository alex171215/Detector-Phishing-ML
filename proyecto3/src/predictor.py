"""
Inferencia dual: la misma URL pasa por el modelo tradicional (SVM gaussiano RBF)
y por la red neuronal (Keras 32-16-1) al mismo tiempo.

La app SOLO usa este archivo:
    estado_modelos()      → qué artefactos de models/ existen (para la barra de estado)
    predecir_dual(url)    → ResultadoDual con la predicción de ambos modelos
    leer_metricas()       → métricas de prueba (20 %) exportadas desde el notebook

Preprocesamiento (igual que en el entrenamiento, cargado desde archivos exportados):
    URL → extractor.py (22 variables, orden config.FEATURES)
        → scaler.joblib (StandardScaler ajustado con el 100 % de los datos)
        → modelo_tradicional.joblib  y  modelo_red.keras
Ambos modelos de producción se entrenaron sobre el MISMO scaler.joblib, por eso
basta un solo escalador (lo permite el enunciado: "si ambos usan el mismo, basta un archivo").
"""
import json
import os
from dataclasses import dataclass, field
from functools import lru_cache

import joblib
import numpy as np

from src import config
from src.extractor import extract_features_from_url, normalizar_url, resumen_url

# Silencia los mensajes informativos de TensorFlow en la consola.
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

UMBRAL_POR_DEFECTO = 0.5   # se usa solo si metricas.json no trae el umbral de la red

# Solo se muestran como referencia en la app; los modelos NO las usan.
PALABRAS_SENSIBLES = ["login", "verify", "secure", "account", "update", "bank",
                      "banco", "pago", "free", "bonus", "signin"]

ETIQUETAS = {0: "Benigna", 1: "Phishing"}


# ==============================================================================
# Carga de artefactos (una sola vez por proceso gracias a lru_cache)
# ==============================================================================

@lru_cache(maxsize=1)
def cargar_scaler():
    return joblib.load(config.RUTA_SCALER)


@lru_cache(maxsize=1)
def cargar_red():
    from tensorflow import keras      # import diferido: TensorFlow tarda en cargar
    return keras.models.load_model(config.RUTA_MODELO_RED)


@lru_cache(maxsize=1)
def cargar_tradicional():
    return joblib.load(config.RUTA_MODELO_TRADICIONAL)


def estado_modelos() -> dict:
    """True/False según exista cada archivo exportado en proyecto3/models/."""
    return {
        "scaler": config.RUTA_SCALER.exists(),
        "red": config.RUTA_MODELO_RED.exists(),
        "tradicional": config.RUTA_MODELO_TRADICIONAL.exists(),
        "metricas": config.RUTA_METRICAS.exists(),
    }


def leer_metricas() -> dict:
    """Métricas de prueba exportadas por el notebook (nunca escritas a mano)."""
    if not config.RUTA_METRICAS.exists():
        return {}
    return json.loads(config.RUTA_METRICAS.read_text(encoding="utf-8"))


def umbral_red() -> float:
    """
    Umbral de decisión de la red: P(phishing) >= umbral → clase 1.
    Se elige en el notebook (sección 3.10) sobre el conjunto de VALIDACIÓN
    y se exporta en metricas.json["red_neuronal"]["umbral"]; así la app usa
    exactamente la misma regla con la que se reportaron las métricas.
    """
    try:
        return float(leer_metricas()["red_neuronal"]["umbral"])
    except (KeyError, TypeError, ValueError):
        return UMBRAL_POR_DEFECTO


# ==============================================================================
# Resultado
# ==============================================================================

@dataclass
class ResultadoDual:
    url: str
    # Modelo tradicional (SVM gaussiano RBF): solo la clase (no se pide su probabilidad)
    clase_svm: int | None              # None si aún no existe modelo_tradicional.joblib
    # Red neuronal (Keras)
    clase_nn: int
    prob_clase_1: float                # P(phishing) que entrega model.predict()
    probabilidad_mostrada: float       # probabilidad de la CLASE PREDICHA: p si es 1, 1 − p si es 0
    umbral: float                      # umbral de decisión aplicado a P(phishing)
    coinciden: bool | None             # None si falta el SVM
    resumen: dict = field(default_factory=dict)
    palabras_sensibles: list = field(default_factory=list)
    variables: dict = field(default_factory=dict)   # las 22 variables extraídas (sin escalar)
    aviso: str | None = None           # mensaje si falta algún modelo


# ==============================================================================
# Inferencia
# ==============================================================================

def predecir_dual(url: str) -> ResultadoDual:
    """Extrae las 22 variables, las escala y predice con ambos modelos."""
    url = normalizar_url(url)

    # 1) Mismas 22 variables y mismo orden que en el entrenamiento
    X = extract_features_from_url(url)                 # DataFrame 1 x 22
    # 2) Mismo escalado (StandardScaler exportado desde el notebook)
    X_scaled = cargar_scaler().transform(X)            # ndarray 1 x 22

    # 3) Red neuronal: predict() devuelve la probabilidad de la clase 1 (phishing)
    umbral = umbral_red()
    prob_1 = float(cargar_red().predict(X_scaled, verbose=0)[0][0])
    clase_nn = 1 if prob_1 >= umbral else 0
    prob_mostrada = prob_1 if clase_nn == 1 else 1.0 - prob_1

    # 4) Modelo tradicional: SVM gaussiano RBF (solo la clase)
    clase_svm, aviso = None, None
    if config.RUTA_MODELO_TRADICIONAL.exists():
        clase_svm = int(cargar_tradicional().predict(X_scaled)[0])
    else:
        aviso = ("El modelo tradicional (modelo_tradicional.joblib) todavía no se ha "
                 "exportado desde el notebook (Parte 3).")

    return ResultadoDual(
        url=url,
        clase_svm=clase_svm,
        clase_nn=clase_nn,
        prob_clase_1=prob_1,
        probabilidad_mostrada=prob_mostrada,
        umbral=umbral,
        coinciden=None if clase_svm is None else (clase_svm == clase_nn),
        resumen=resumen_url(url),
        palabras_sensibles=[w for w in PALABRAS_SENSIBLES if w in url.lower()],
        variables=X.iloc[0].to_dict(),
        aviso=aviso,
    )


if __name__ == "__main__":
    for u in ["https://www.espe.edu.ec/",
              "https://bancopichincha-seguridad.webcindario.com/login.php?id=8823"]:
        r = predecir_dual(u)
        print(u, "→ SVM:", r.clase_svm, "| Red:", r.clase_nn,
              f"(P(phishing)={r.prob_clase_1:.3f}, umbral {r.umbral:.2f})", "| coinciden:", r.coinciden)
