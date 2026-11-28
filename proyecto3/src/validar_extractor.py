"""
Comprueba que src/extractor.py calcula las 22 variables IGUAL que Dataset.csv.
Si no coinciden, la app daría predicciones distintas a las del notebook.

Uso (desde la carpeta proyecto3/):
    python -m src.validar_extractor          # 300 URLs al azar
    python -m src.validar_extractor 2000
"""
import sys

import numpy as np
import pandas as pd

from src import config
from src.extractor import extract_features_from_url


def _ruta_dataset():
    # El notebook lee ../../Dataset.csv (raíz del repo); RDA1 lo guardaba en data/.
    for ruta in (config.RUTA_DATASET, config.RAIZ_GLOBAL / "data" / "Dataset.csv"):
        if ruta.exists():
            return ruta
    sys.exit("No se encontró Dataset.csv ni en la raíz del repo ni en data/.")


def main(n: int = 300) -> int:
    df = pd.read_csv(_ruta_dataset()).drop_duplicates(subset=[config.COLUMNA_URL])
    muestra = df.sample(min(n, len(df)), random_state=config.RANDOM_STATE)

    errores = {c: 0 for c in config.FEATURES}
    for _, fila in muestra.iterrows():
        calc = extract_features_from_url(str(fila[config.COLUMNA_URL])).iloc[0]
        for c in config.FEATURES:
            if not np.isclose(float(calc[c]), float(fila[c]), atol=1e-3):
                errores[c] += 1

    print(f"Comparación sobre {len(muestra)} URLs del dataset:")
    for c in config.FEATURES:
        print(f"  {c:<14} {'✅' if errores[c] == 0 else f'❌ {errores[c]} diferencias'}")
    ok = sum(v == 0 for v in errores.values())
    print(f"\n{ok}/{len(config.FEATURES)} variables idénticas al dataset.")
    return 0 if ok == len(config.FEATURES) else 1


if __name__ == "__main__":
    sys.exit(main(int(sys.argv[1]) if len(sys.argv) > 1 else 300))
