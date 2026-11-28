"""
Script para crear el paquete de entrega del Proyecto PhishGuard.
Fusiona los 5 notebooks en uno maestro y genera un ZIP organizado.

Uso: python scripts/crear_entrega.py
"""

import json
import zipfile
import shutil
from pathlib import Path
from datetime import datetime

# ─────────────────────────────────────────────────────────────────────────────
# RUTAS BASE
# ─────────────────────────────────────────────────────────────────────────────
BASE_DIR = Path(__file__).resolve().parent.parent
NOTEBOOKS_DIR = BASE_DIR / "notebooks"
DOCS_DIR = BASE_DIR / "docs"
MODELS_DIR = BASE_DIR / "models"
SRC_DIR = BASE_DIR / "src"
SCRIPTS_DIR = BASE_DIR / "scripts"
DATA_DIR = BASE_DIR / "data"

# Carpeta temporal y nombre del ZIP de entrega
ENTREGA_DIR = BASE_DIR / "entrega_phishguard"
ZIP_OUTPUT = BASE_DIR / "Entrega_PhishGuard.zip"


# ─────────────────────────────────────────────────────────────────────────────
# 1. FUSIONAR LOS 5 NOTEBOOKS EN UNO MAESTRO
# ─────────────────────────────────────────────────────────────────────────────

def cargar_notebook(path: Path) -> dict:
    """Lee un archivo .ipynb y retorna su contenido como dict."""
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def crear_celda_separador(titulo: str) -> dict:
    """
    Crea una celda Markdown de separación entre secciones para que el
    notebook maestro sea fácil de navegar.
    """
    return {
        "cell_type": "markdown",
        "id": f"sep_{titulo.lower().replace(' ', '_')[:30]}",
        "metadata": {},
        "source": [
            f"---\n",
            f"# {titulo}\n",
            f"---\n"
        ]
    }


def fusionar_notebooks() -> Path:
    """
    Une los 5 notebooks del proyecto en un único notebook maestro ordenado.
    Retorna la ruta del notebook generado.
    """
    # Orden de los notebooks y título de separador
    notebooks_orden = [
        ("01_eda_preprocesamiento.ipynb",
         "PARTE 1 — Análisis Exploratorio de Datos (EDA) y Preprocesamiento"),
        ("02_regresion_logistica.ipynb",
         "PARTE 2 — Modelo 1: Regresión Logística"),
        ("03_svm_gaussiano.ipynb",
         "PARTE 3 — Modelo 2: SVM con Kernel Gaussiano (RBF)"),
        ("04_svm_lineal.ipynb",
         "PARTE 4 — Modelo 3: SVM Lineal"),
        ("05_comparacion_modelos.ipynb",
         "PARTE 5 — Comparación de Modelos y Exportación del Modelo Final"),
    ]

    print("[*] Fusionando notebooks...")

    # Tomar la metadata del primer notebook como base
    nb_base = cargar_notebook(NOTEBOOKS_DIR / notebooks_orden[0][0])
    celdas_maestro = []

    # ── Encabezado del notebook maestro ──────────────────────────────────────
    encabezado = {
        "cell_type": "markdown",
        "id": "encabezado_maestro",
        "metadata": {},
        "source": [
            "# PhishGuard — Notebook Maestro\n",
            "## Detección de URLs de Phishing con Machine Learning\n",
            "\n",
            "**Autores:** Alejandro Flores · Paúl Rosero · Gloria Chushig  \n",
            f"**Fecha de generación:** {datetime.now().strftime('%Y-%m-%d')}  \n",
            "\n",
            "---\n",
            "\n",
            "## Índice\n",
            "1. [Contexto y pregunta de negocio](#contexto)\n",
            "2. [Análisis exploratorio de datos (EDA)](#eda)\n",
            "3. [Preparación de datos](#preparacion)\n",
            "4. [Modelado — Regresión Logística](#lr)\n",
            "5. [Modelado — SVM Gaussiano (RBF)](#svm-rbf)\n",
            "6. [Modelado — SVM Lineal](#svm-lineal)\n",
            "7. [Comparación de modelos y selección final](#comparacion)\n",
            "8. [Exportación del modelo final](#exportacion)\n",
            "\n",
            "---\n",
            "\n",
            "> **Reproducibilidad:** ejecuta todas las celdas en orden desde cero.\n",
            "> El dataset se lee desde `../data/Dataset.csv`.\n",
            "> Los modelos exportados se guardan en `../models/`.\n"
        ]
    }
    celdas_maestro.append(encabezado)

    # ── Agregar celdas de cada notebook ──────────────────────────────────────
    ids_vistos = set()

    for nombre_archivo, titulo_separador in notebooks_orden:
        nb_path = NOTEBOOKS_DIR / nombre_archivo
        if not nb_path.exists():
            print(f"  [!] No se encontro: {nombre_archivo} - saltando...")
            continue

        nb = cargar_notebook(nb_path)
        print(f"  [OK] Incorporando: {nombre_archivo} ({len(nb['cells'])} celdas)")

        # Separador visual entre secciones
        celdas_maestro.append(crear_celda_separador(titulo_separador))

        for celda in nb["cells"]:
            # Asegurar que los IDs de celda sean únicos en el notebook fusionado
            cell_id = celda.get("id", "")
            if cell_id in ids_vistos:
                import hashlib
                celda = dict(celda)  # copia superficial
                celda["id"] = hashlib.md5(
                    f"{nombre_archivo}_{cell_id}".encode()
                ).hexdigest()[:8]
            ids_vistos.add(celda.get("id", ""))
            celdas_maestro.append(celda)

    # ── Construir notebook final ──────────────────────────────────────────────
    nb_maestro = {
        "nbformat": nb_base["nbformat"],
        "nbformat_minor": nb_base["nbformat_minor"],
        "metadata": nb_base["metadata"],
        "cells": celdas_maestro
    }

    output_path = ENTREGA_DIR / "notebook" / "PhishGuard_Notebook_Maestro.ipynb"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(nb_maestro, f, ensure_ascii=False, indent=1)

    print(f"  [OK] Notebook maestro creado: {output_path.name}")
    print(f"     Total de celdas: {len(celdas_maestro)}")
    return output_path


# ─────────────────────────────────────────────────────────────────────────────
# 2. COPIAR CÓDIGO FUENTE DE LA APLICACIÓN WEB
# ─────────────────────────────────────────────────────────────────────────────

def copiar_codigo_fuente():
    """
    Copia el código fuente de la aplicación web al directorio de entrega:
    app.py, src/, scripts/, models/, requirements.txt
    """
    print("\n[*] Copiando codigo fuente de la aplicacion web...")

    destino = ENTREGA_DIR / "codigo_fuente_app"
    destino.mkdir(parents=True, exist_ok=True)

    # app.py (interfaz Streamlit)
    src_app = BASE_DIR / "app.py"
    if src_app.exists():
        shutil.copy2(src_app, destino / "app.py")
        print("  [OK] app.py")

    # requirements.txt
    req = BASE_DIR / "requirements.txt"
    if req.exists():
        shutil.copy2(req, destino / "requirements.txt")
        print("  [OK] requirements.txt")

    # README.md
    readme = BASE_DIR / "README.md"
    if readme.exists():
        shutil.copy2(readme, destino / "README.md")
        print("  [OK] README.md")

    # Módulo src/
    dest_src = destino / "src"
    if SRC_DIR.exists():
        shutil.copytree(SRC_DIR, dest_src, dirs_exist_ok=True)
        print("  [OK] src/ (extractor, predictor, config, data, training, evaluation)")

    # Scripts de entrenamiento
    dest_scripts = destino / "scripts"
    if SCRIPTS_DIR.exists():
        shutil.copytree(SCRIPTS_DIR, dest_scripts, dirs_exist_ok=True,
                        ignore=shutil.ignore_patterns("crear_entrega.py"))
        print("  [OK] scripts/ (entrenar.py, validar_extractor.py)")

    # Modelos exportados
    dest_models = destino / "models"
    dest_models.mkdir(parents=True, exist_ok=True)
    for modelo in MODELS_DIR.glob("*.pkl"):
        shutil.copy2(modelo, dest_models / modelo.name)
        print(f"  [OK] models/{modelo.name}")
    for json_file in MODELS_DIR.glob("*.json"):
        shutil.copy2(json_file, dest_models / json_file.name)
        print(f"  [OK] models/{json_file.name}")

    # Carpeta data/ con README (sin el Dataset.csv grande)
    dest_data = destino / "data"
    dest_data.mkdir(parents=True, exist_ok=True)
    readme_data = dest_data / "README.txt"
    with open(readme_data, "w", encoding="utf-8") as f:
        f.write(
            "Dataset.csv no incluido por tamaño (~15 MB).\n"
            "Descarga el dataset original de Kaggle:\n"
            "https://www.kaggle.com/datasets/harisudhan411/"
            "phishing-and-legitimate-urls\n\n"
            "Coloca el archivo como: data/Dataset.csv\n"
        )
    print("  [OK] data/README.txt (Dataset.csv excluido por tamano)")

    print(f"  [OK] Codigo fuente copiado a: {destino}")


# ─────────────────────────────────────────────────────────────────────────────
# 3. COPIAR INFORME PDF
# ─────────────────────────────────────────────────────────────────────────────

def copiar_informe():
    """Copia el informe PDF al directorio de entrega."""
    print("\n[*] Copiando informe PDF...")

    destino = ENTREGA_DIR / "informe"
    destino.mkdir(parents=True, exist_ok=True)

    informe_src = DOCS_DIR / "Informe_PhishGuard.pdf"
    if informe_src.exists():
        shutil.copy2(informe_src, destino / "Informe_PhishGuard.pdf")
        print("  [OK] Informe_PhishGuard.pdf")
    else:
        print("  [!] Informe_PhishGuard.pdf no encontrado en docs/")


# ─────────────────────────────────────────────────────────────────────────────
# 4. GENERAR README DE ENTREGA
# ─────────────────────────────────────────────────────────────────────────────

def generar_readme_entrega():
    """Crea un README explicativo en la raíz del ZIP de entrega."""
    readme_path = ENTREGA_DIR / "README_ENTREGA.md"
    contenido = f"""# Entrega — Proyecto PhishGuard
## Detección de URLs de Phishing con Machine Learning

**Fecha:** {datetime.now().strftime('%Y-%m-%d')}  
**Autores:** Alejandro Flores · Paúl Rosero · Gloria Chushig

---

## Estructura del paquete de entrega

```
Entrega_PhishGuard.zip
├── README_ENTREGA.md          ← Este archivo
│
├── notebook/
│   └── PhishGuard_Notebook_Maestro.ipynb   ← Notebook unificado con todo el proceso
│
├── informe/
│   └── Informe_PhishGuard.pdf              ← Informe de la aplicación web (~5 págs)
│
└── codigo_fuente_app/
    ├── app.py                 ← Interfaz web Streamlit
    ├── requirements.txt       ← Dependencias Python
    ├── README.md              ← Instrucciones de instalación y ejecución
    ├── src/                   ← Módulos Python del proyecto
    │   ├── extractor.py       ← Extrae las 22 variables de cualquier URL
    │   ├── predictor.py       ← Carga el modelo y realiza predicciones
    │   ├── config.py          ← Constantes y configuración global
    │   ├── data.py            ← Carga y limpieza del dataset
    │   ├── training.py        ← Pipeline de entrenamiento
    │   ├── evaluation.py      ← Métricas y visualizaciones
    │   └── preprocessing.py   ← Preprocesamiento de features
    ├── scripts/
    │   ├── entrenar.py        ← Entrena y exporta los modelos
    │   └── validar_extractor.py ← Valida coherencia del extractor vs dataset
    ├── models/
    │   ├── modelo_lr.pkl      ← Modelo exportado: Regresión Logística
    │   ├── modelo_svm.pkl     ← Modelo exportado: SVM Lineal
    │   ├── modelo_svm_rbf.pkl ← Modelo exportado: SVM Gaussiano (ganador)
    │   └── metricas.json      ← Métricas finales de los 3 modelos
    └── data/
        └── README.txt         ← Instrucciones para descargar el dataset
```

---

## Cómo ejecutar la aplicación web localmente

```bash
# 1. Clonar/descomprimir el proyecto
cd codigo_fuente_app

# 2. Instalar dependencias
pip install -r requirements.txt

# 3. Lanzar la interfaz web
streamlit run app.py
```

## Cómo reproducir el notebook desde cero

1. Descarga el dataset (ver `data/README.txt`) y colócalo en `data/Dataset.csv`
2. Abre `notebook/PhishGuard_Notebook_Maestro.ipynb` en Jupyter
3. Ejecuta todas las celdas en orden (Kernel → Restart & Run All)
"""
    with open(readme_path, "w", encoding="utf-8") as f:
        f.write(contenido)
    print("\n  [OK] README_ENTREGA.md generado")


# ─────────────────────────────────────────────────────────────────────────────
# 5. CREAR EL ZIP FINAL
# ─────────────────────────────────────────────────────────────────────────────

def crear_zip():
    """Empaqueta toda la carpeta entrega_phishguard/ en un ZIP."""
    print(f"\n[*] Creando ZIP de entrega: {ZIP_OUTPUT.name}...")

    with zipfile.ZipFile(ZIP_OUTPUT, "w", zipfile.ZIP_DEFLATED) as zf:
        for archivo in ENTREGA_DIR.rglob("*"):
            if archivo.is_file():
                arcname = archivo.relative_to(ENTREGA_DIR.parent)
                zf.write(archivo, arcname)

    size_mb = ZIP_OUTPUT.stat().st_size / (1024 * 1024)
    print(f"  [OK] ZIP creado: {ZIP_OUTPUT}")
    print(f"     Tamano: {size_mb:.1f} MB")


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────

def main():
    print("=" * 60)
    print("   GENERADOR DE ENTREGA — PhishGuard")
    print("=" * 60)

    # Limpiar directorio de entrega si ya existe
    if ENTREGA_DIR.exists():
        shutil.rmtree(ENTREGA_DIR)
    ENTREGA_DIR.mkdir(parents=True)

    # Eliminar ZIP anterior si existe
    if ZIP_OUTPUT.exists():
        ZIP_OUTPUT.unlink()

    # Ejecutar pasos
    fusionar_notebooks()
    copiar_informe()
    copiar_codigo_fuente()
    generar_readme_entrega()
    crear_zip()

    # Limpiar carpeta temporal
    shutil.rmtree(ENTREGA_DIR)

    print("\n" + "=" * 60)
    print("  [LISTO] ENTREGA GENERADA EXITOSAMENTE")
    print(f"  Archivo: {ZIP_OUTPUT}")
    print("=" * 60)


if __name__ == "__main__":
    main()
