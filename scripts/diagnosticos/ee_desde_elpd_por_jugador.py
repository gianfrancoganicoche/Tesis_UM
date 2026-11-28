import numpy as np
import pandas as pd

CARPETA = "reports/m03_contraste_h1/"
CORRIDAS = {
    "referencia (todas las temporadas)": "h1_final_completos_elpd_por_jugador.csv",
    "sin 2021": "h1_final_sin2021_elpd_por_jugador.csv",
    "sin 2019-2021": "h1_final_sin2019_2021_elpd_por_jugador.csv",
}

for nombre, archivo in CORRIDAS.items():
    d = pd.read_csv(CARPETA + archivo)
    dif = d["completo"] - d["sin_ctx"]  # una diferencia por jugador
    n = len(dif)
    delta = dif.sum()
    ee = np.sqrt(n) * dif.std()  # std con ddof=1 (el default de pandas)
    print(f"{nombre:36s} jugadores={n:5d}  delta={delta:8.1f}  EE={ee:5.1f}  delta/EE={delta/ee:5.1f}")