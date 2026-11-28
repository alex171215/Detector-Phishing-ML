# Entrega — Proyecto PhishGuard
## Detección de URLs de Phishing con Machine Learning

**Fecha:** 2026-10-10  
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
