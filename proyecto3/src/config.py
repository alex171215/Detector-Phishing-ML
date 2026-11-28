"""
Configuración central del Proyecto 3: Redes Neuronales vs Modelo Tradicional.

Define rutas, constantes de reproducibilidad, columnas excluidas
y las 22 variables numéricas del dataset oficial.
"""
from pathlib import Path

# ------------------------------------------------------------------------------
# Rutas
# ------------------------------------------------------------------------------
RAIZ_PROYECTO3 = Path(__file__).resolve().parent.parent
RAIZ_GLOBAL = RAIZ_PROYECTO3.parent

DIR_DATOS = RAIZ_GLOBAL
RUTA_DATASET = DIR_DATOS / "Dataset.csv"

DIR_MODELOS = RAIZ_PROYECTO3 / "models"
DIR_NOTEBOOKS = RAIZ_PROYECTO3 / "notebooks"

RUTA_MODELO_RED = DIR_MODELOS / "modelo_red.keras"
RUTA_SCALER = DIR_MODELOS / "scaler.joblib"
RUTA_MODELO_TRADICIONAL = DIR_MODELOS / "modelo_tradicional.joblib"
RUTA_METRICAS = DIR_MODELOS / "metricas.json"

# ------------------------------------------------------------------------------
# Datos y Variables
# ------------------------------------------------------------------------------
COLUMNA_OBJETIVO = "label"          # 0 = benigna, 1 = phishing
COLUMNA_URL = "url"

# Columnas de texto no predictivas
COLUMNAS_EXCLUIDAS = ["url", "dom", "tld"]

# 22 variables numéricas oficiales
FEATURES: list[str] = [
    # Longitudes y estructura
    "url_len", "dom_len", "tld_len", "subdom_cnt", "path_len", "query_len",
    # Indicadores binarios
    "is_ip", "is_https",
    # Conteos de caracteres
    "letter_cnt", "digit_cnt", "special_cnt", "eq_cnt", "qm_cnt", "amp_cnt",
    "dot_cnt", "dash_cnt", "under_cnt", "slash_cnt",
    # Proporciones y entropía
    "letter_ratio", "digit_ratio", "spec_ratio", "entropy",
]

# ------------------------------------------------------------------------------
# Hiperparámetros y Entrenamiento
# ------------------------------------------------------------------------------
RANDOM_STATE = 42
TEST_SIZE = 0.20
VAL_SPLIT = 0.20
EPOCHS = 50
BATCH_SIZE = 64
L2_PENALTY = 0.001
DROPOUT_RATE = 0.20
