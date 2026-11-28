"""
participacion_vs_valor_pocos_minutos.py -- Relacion cruda entre participacion en produccion y valor, segun los minutos.

Pregunta (28/11/2026): con pocos minutos jugados, la participacion en produccion (goles + asistencias por 90, en z-score
por posicion y temporada) discrimina el valor del jugador? Y con muchos minutos, cuanto de su efecto es de la
participacion y cuanto de los minutos?

Es un diagnostico descriptivo con pandas y numpy: NO usa PyMC ni efecto de jugador, asi que no reemplaza al modelo. Sirve
para entender por que el signo de la participacion cambiaba entre las muestras con y sin filas de pocos minutos.

Que hace, en orden:
  1. Arma la muestra: sub-23 de primera division europea (capa 3) con posicion, valor, edad y minutos.
  2. Tabla 1: por tramo de minutos, cuantas filas hay, cuantas tienen z de participacion y el valor medio (log).
     OJO: el z solo existe desde 180 minutos y 2 partidos (piso de d09), asi que por debajo no hay participacion.
  3. Tabla 2: relacion participacion-valor en pocos minutos (180 a 449) frente a las filas solidas (450 o mas):
     correlacion cruda y pendiente CONTROLADA por edad, posicion, exito deportivo y compañeros.
  4. Tabla 3: la misma pendiente controlada dentro de cada tramo de minutos. Si la pendiente de los tramos es mas chica
     que la de las filas solidas juntas, parte del efecto de la participacion es en realidad de los minutos.

Pendiente controlada (Frisch-Waugh-Lovell): se restan de y y de z lo que explican los controles (regresion lineal) y se
regresa el residuo de y sobre el residuo de z. Es la misma pendiente que daria una regresion con z y los controles
juntos. El error estandar se agrupa por jugador (un mismo jugador aparece en varias temporadas).

USO:
    uv run scripts/diagnosticos/participacion_vs_valor_pocos_minutos.py

Salidas: reports/participacion_vs_valor_pocos_minutos/tabla1_minutos.csv, tabla2_tramos.csv y tabla3_por_tramo.csv
(separador ; y coma decimal, para que Excel en español no corra las columnas).
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

_RAIZ_SCRIPTS = Path(__file__).resolve().parents[1]  # scripts/
for _carpeta in ("config", "dataset", "eda", "diagnosticos", "modelado"):
    sys.path.insert(0, str(_RAIZ_SCRIPTS / _carpeta))

import config  # noqa: E402
import e08_poblacion_por_capa as e08  # noqa: E402

COL_DV = "log_valor_mercado"
COL_Z = "z_participacion_produccion"
COL_MIN = "minutos_totales"
COL_JUG = "player_id"
COL_POS = "posicion_amplia_predominante"
EDAD_CENTRO, EDAD_ESCALA = 20.0, 2.0  # igual que m02: x = (edad - 20) / 2
LIMITES = [-1, 0, 90, 180, 270, 450, 900, 1800, np.inf]
ETIQUETAS = ["0", "1-90", "91-180", "181-270", "271-450", "451-900", "901-1800", ">1800"]


def residuos(y, X):
    """Residuo de la regresion lineal de y sobre X (con constante)."""
    X1 = np.column_stack([np.ones(len(X)), X])
    beta = np.linalg.lstsq(X1, y, rcond=None)[0]
    return y - X1 @ beta


def pendiente_controlada(sub, controles):
    """
    Pendiente de z sobre el valor, controlando por `controles` (matriz con las mismas filas que `sub`, en el mismo orden),
    con error estandar agrupado por jugador. Devuelve (pendiente, error estandar).
    """
    y, z = sub[COL_DV].to_numpy(float), sub[COL_Z].to_numpy(float)
    ry, rz = residuos(y, controles), residuos(z, controles)
    suma_zz = rz @ rz
    pendiente = (rz @ ry) / suma_zz
    error = ry - pendiente * rz
    por_jugador = pd.Series(rz * error).groupby(sub[COL_JUG].to_numpy()).sum()
    return pendiente, np.sqrt((por_jugador ** 2).sum()) / suma_zz


def armar_muestra(dataset):
    """Capa 3 (sub-23, primera division europea) con posicion, valor, edad y minutos."""
    d = dataset[
        e08.mascara_capa(dataset, "es_sub23")
        & e08.mascara_capa(dataset, "es_poblacion_h1")
        & dataset[COL_POS].notna()
        & dataset[COL_DV].notna()
        & dataset["edad"].notna()
        & dataset[COL_MIN].notna()
    ].copy()
    d["tramo"] = pd.cut(d[COL_MIN], LIMITES, labels=ETIQUETAS)
    return d.reset_index(drop=True)


def matriz_controles(d):
    """Edad (x, x^2), posicion (dummies), exito deportivo y valor de los compañeros."""
    x = (d["edad"].to_numpy(float) - EDAD_CENTRO) / EDAD_ESCALA
    posicion = pd.get_dummies(d[COL_POS], drop_first=True).to_numpy(float)
    exito = d["pca_exito_deportivo"].fillna(0).to_numpy(float)
    comp = d["companieros_valor_promedio"]
    comp = comp.fillna(comp.mean()).to_numpy(float)
    return np.column_stack([x, x ** 2, posicion, exito, comp])


def guardar(tabla, ruta):
    tabla.to_csv(ruta, sep=";", decimal=",", index=False)


def main():
    salida = config.ruta_reports_script(Path(__file__).stem)
    d = armar_muestra(e08.cargar_dataset_modelado())
    controles = matriz_controles(d)
    print(f"\nMuestra: {len(d)} filas, {d[COL_JUG].nunique()} jugadores (sub-23, primera division europea).")

    # --- Tabla 1: minutos, filas con z y valor medio -------------------------------------------------------------
    t1 = d.groupby("tramo", observed=True).agg(
        filas=(COL_DV, "size"), filas_con_z=(COL_Z, "count"), log_valor_medio=(COL_DV, "mean")
    ).round(2).reset_index()
    print("\nTabla 1. Filas por tramo de minutos (el z de participacion solo existe desde 180 minutos):")
    print(t1.to_string(index=False))
    guardar(t1, salida / "tabla1_minutos.csv")

    # --- Tabla 2: pocos minutos frente a filas solidas -----------------------------------------------------------
    con_z = d[COL_Z].notna()
    tramos = {
        "180 a 449 minutos": con_z & (d[COL_MIN] < 450),
        "450 minutos o mas": con_z & (d[COL_MIN] >= 450),
    }
    filas = []
    for nombre, mascara in tramos.items():
        sub = d[mascara]
        pend, ee = pendiente_controlada(sub, controles[mascara.to_numpy()])
        filas.append({
            "tramo": nombre, "filas": len(sub), "jugadores": sub[COL_JUG].nunique(),
            "corr_cruda": round(np.corrcoef(sub[COL_Z], sub[COL_DV])[0, 1], 3),
            "pendiente_controlada": round(pend, 3), "error_estandar": round(ee, 3),
        })
    t2 = pd.DataFrame(filas)
    print("\nTabla 2. Participacion y valor: pocos minutos frente a filas solidas:")
    print(t2.to_string(index=False))
    guardar(t2, salida / "tabla2_tramos.csv")

    # --- Tabla 3: la misma pendiente dentro de cada tramo de minutos ---------------------------------------------
    filas = []
    for tramo, sub in d[con_z].groupby("tramo", observed=True):
        if len(sub) < 40:  # muy pocas filas: la pendiente no dice nada
            continue
        mascara = d.index.isin(sub.index)
        pend, ee = pendiente_controlada(sub, controles[mascara])
        filas.append({
            "minutos": tramo, "filas": len(sub),
            "corr_cruda": round(np.corrcoef(sub[COL_Z], sub[COL_DV])[0, 1], 3),
            "pendiente_controlada": round(pend, 3), "error_estandar": round(ee, 3),
        })
    t3 = pd.DataFrame(filas)
    print("\nTabla 3. Pendiente controlada dentro de cada tramo de minutos:")
    print(t3.to_string(index=False))
    guardar(t3, salida / "tabla3_por_tramo.csv")
    print(f"\nListo. Tablas en {salida}")


if __name__ == "__main__":
    main()
