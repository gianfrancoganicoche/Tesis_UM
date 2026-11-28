"""
Diagnostico (28/11/2026): perfiles de jugador (clusters) y si el efecto del contexto cambia entre perfiles.

PREGUNTA: ¿el efecto del contexto (club y liga) sobre el valor es el mismo para todos los jugadores, o cambia
segun el tipo de jugador? Es una prueba adicional, descriptiva, que no reemplaza al modelo bayesiano.

COMO SE HACE (3 pasos):
  1. PERFILES SIN MIRAR EL VALOR NI EL CONTEXTO. K-means sobre variables del propio jugador: edad, posicion y las
     variables continuas de rendimiento y atributos (las binarias se dejan afuera, porque dominarian los grupos).
     Nunca entran el valor de mercado ni el contexto: si entraran, el analisis seria circular.
  2. ELECCION DE k. Se prueban k = 2..10 y se miran tres cosas: la inercia (METODO DEL CODO: cuanto baja la
     dispersion dentro de los grupos al sumar un grupo mas), la silueta (que tan separados estan los grupos) y la
     estabilidad (cuanto se parecen los grupos al rehacerlos con remuestras de las filas, medida con ARI). Por
     defecto se elige el k del codo (--criterio codo); con --criterio silueta, el de mayor silueta entre 3 y 6;
     con --k se fija a mano. Se guarda el grafico del codo (fig_codo.png): conviene mirarlo, porque el codo es un
     criterio visual y el metodo automatico (distancia a la recta que une los extremos) es solo una guia.
  3. EFECTO DEL CONTEXTO POR PERFIL. En cada perfil, regresion lineal del log del valor sobre edad (polinomio de
     grado 2), posicion, rendimiento, atributos y las variables de contexto, con errores estandar agrupados por
     jugador. Se compara el coeficiente de cada variable de contexto entre perfiles (prueba aproximada de
     heterogeneidad, ver abajo).

LIMITES (importa leerlos antes de citar algo):
  * Es descriptivo y SIN efecto por jugador (alfa_i): los coeficientes mezclan efecto dentro y entre jugadores.
  * Los perfiles son por FILA (jugador-temporada): un jugador puede cambiar de perfil entre temporadas. Se informa
    cuantos lo hacen.
  * Los grupos de k-means siempre existen, aunque los datos no tengan grupos naturales. Mirar silueta y estabilidad.
  * La prueba de heterogeneidad trata a los perfiles como independientes; como un jugador puede estar en mas de uno,
    es aproximada. La prueba formal es el modelo bayesiano con pendientes por perfil (DELTA ELPD), si el diagnostico
    da algo.

USO (misma muestra que el modelo final):
    uv run scripts/diagnosticos/clusters_perfiles_jugador.py --companieros-previo --solo-minutos-solidos --solo-datos-completos
    uv run scripts/diagnosticos/clusters_perfiles_jugador.py --companieros-previo --solo-minutos-solidos --solo-datos-completos --k 4

SALIDAS (reports/clusters_perfiles_jugador/, separador ; y decimal ,):
    tabla1_eleccion_k.csv, tabla2_perfiles.csv, tabla3_efectos_por_perfil.csv, tabla4_heterogeneidad.csv, fig_codo.png

Requiere: scikit-learn
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

_RAIZ_SCRIPTS = Path(__file__).resolve().parents[1]  # scripts/
for _carpeta in ("config", "dataset", "eda", "diagnosticos", "modelado", "modelo_no_lineal"):
    sys.path.insert(0, str(_RAIZ_SCRIPTS / _carpeta))

import nl00_muestra as nl00  # noqa: E402  (misma muestra que el modelo final)

SEMILLA = 2026
KS = list(range(2, 11))
N_REMUESTRAS = 20


# ---------------------------------------------------------------------------
# Piezas puras (se prueban con datos sinteticos)
# ---------------------------------------------------------------------------

def columnas_continuas(X, nombres):
    """Indices de las columnas con mas de 2 valores distintos (se descartan las binarias)."""
    return [j for j in range(X.shape[1]) if len(np.unique(X[:, j])) > 2]


def estandarizar(F):
    sd = F.std(axis=0)
    sd[sd == 0] = 1.0
    return (F - F.mean(axis=0)) / sd


def evaluar_k(F, ks, semilla=SEMILLA, n_remuestras=N_REMUESTRAS):
    """Por cada k: inercia, silueta y estabilidad (ARI medio entre los grupos de la muestra completa y los de remuestras)."""
    from sklearn.cluster import KMeans
    from sklearn.metrics import adjusted_rand_score, silhouette_score

    rng = np.random.default_rng(semilla)
    filas = []
    for k in ks:
        km = KMeans(n_clusters=k, n_init=10, random_state=semilla).fit(F)
        etiquetas = km.labels_
        sil = float(silhouette_score(F, etiquetas, sample_size=min(5000, len(F)), random_state=semilla))
        aris = []
        for _ in range(n_remuestras):
            idx = rng.integers(0, len(F), len(F))
            kb = KMeans(n_clusters=k, n_init=3, random_state=int(rng.integers(1_000_000))).fit(F[idx])
            aris.append(adjusted_rand_score(etiquetas, kb.predict(F)))
        filas.append({"k": k, "inercia": float(km.inertia_), "silueta": sil,
                      "estabilidad_ari": float(np.mean(aris)), "tamano_min": int(np.bincount(etiquetas).min())})
    return pd.DataFrame(filas)


def elegir_k(tabla, k_min=3, k_max=6):
    sub = tabla[(tabla["k"] >= k_min) & (tabla["k"] <= k_max)]
    return int(sub.loc[sub["silueta"].idxmax(), "k"])


def elegir_k_codo(ks, inercias):
    """
    Codo de la curva de inercia. Se normalizan k e inercia a [0, 1] y se elige el k cuyo punto queda mas lejos de la
    recta que une el primero con el ultimo (la curva es convexa y decreciente, asi que el punto mas alejado es donde
    la curva se dobla). Es una guia: si la curva no tiene un codo claro, el resultado no es confiable.
    """
    ks, inercias = np.asarray(ks, float), np.asarray(inercias, float)
    x = (ks - ks[0]) / (ks[-1] - ks[0])
    y = (inercias - inercias.min()) / (inercias.max() - inercias.min())
    distancia = np.abs((y[-1] - y[0]) * (x - x[0]) - (x[-1] - x[0]) * (y - y[0])) / np.hypot(x[-1] - x[0], y[-1] - y[0])
    return int(ks[int(np.argmax(distancia))])


def grafico_codo(tabla, k_codo, k_usado, ruta):
    """Inercia contra k (codo) y silueta / estabilidad contra k. Guarda un PNG."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ejes = plt.subplots(1, 2, figsize=(11, 4.2))
    ejes[0].plot(tabla["k"], tabla["inercia"], marker="o", color="#0072B2")
    ejes[0].axvline(k_codo, color="#E69F00", linestyle="--", label=f"codo (k = {k_codo})")
    if k_usado != k_codo:
        ejes[0].axvline(k_usado, color="#999999", linestyle=":", label=f"k usado ({k_usado})")
    ejes[0].set_xlabel("Numero de perfiles (k)")
    ejes[0].set_ylabel("Inercia (dispersion dentro de los grupos)")
    ejes[0].set_title("Metodo del codo")
    ejes[0].legend()
    ejes[1].plot(tabla["k"], tabla["silueta"], marker="o", color="#0072B2", label="silueta")
    ejes[1].plot(tabla["k"], tabla["estabilidad_ari"], marker="s", color="#D55E00", label="estabilidad (ARI)")
    ejes[1].axvline(k_usado, color="#999999", linestyle=":")
    ejes[1].set_xlabel("Numero de perfiles (k)")
    ejes[1].set_title("Separacion y estabilidad de los grupos")
    ejes[1].legend()
    fig.tight_layout()
    fig.savefig(ruta, dpi=200)
    plt.close(fig)


def ols_agrupado(y, X, grupos):
    """
    MCO con errores estandar robustos agrupados por jugador (sandwich con correccion de muestra chica).
    Devuelve (beta, se, n_parametros_efectivos). Usa pseudoinversa, asi que una columna constante o colineal
    dentro del perfil no rompe el calculo (su coeficiente queda en 0).
    """
    n, p = X.shape
    XtX_inv = np.linalg.pinv(X.T @ X)
    beta = XtX_inv @ (X.T @ y)
    e = y - X @ beta
    G = int(grupos.max()) + 1
    U = X * e[:, None]
    S = np.zeros((G, p))
    np.add.at(S, grupos, U)
    meat = S.T @ S
    g_efectivos = len(np.unique(grupos))
    rango = int(np.linalg.matrix_rank(X))
    factor = (g_efectivos / max(g_efectivos - 1, 1)) * ((n - 1) / max(n - rango, 1))
    V = factor * XtX_inv @ meat @ XtX_inv
    return beta, np.sqrt(np.clip(np.diag(V), 0, None)), rango


def heterogeneidad(b, se):
    """
    Prueba aproximada de que el coeficiente es el mismo en todos los perfiles: Q = suma de ((b_c - b_medio) / se_c)^2,
    con b_medio el promedio ponderado por 1/se^2; Q ~ chi-cuadrado con (perfiles - 1) grados de libertad si no hay
    diferencias y los perfiles son independientes. Devuelve (Q, gl, p).
    """
    from scipy.stats import chi2

    b, se = np.asarray(b, float), np.asarray(se, float)
    w = 1.0 / se ** 2
    bm = (w * b).sum() / w.sum()
    Q = float((w * (b - bm) ** 2).sum())
    gl = len(b) - 1
    return Q, gl, float(chi2.sf(Q, gl))


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def guardar(tabla, ruta):
    tabla.to_csv(ruta, sep=";", decimal=",", index=False, encoding="utf-8-sig")


def main(argv=None):
    parser = argparse.ArgumentParser(description="Perfiles de jugador (clusters) y efecto del contexto por perfil.")
    parser.add_argument("--k", type=int, default=0, help="Numero de perfiles. Si no se pasa, se usa --criterio.")
    parser.add_argument("--criterio", choices=["codo", "silueta"], default="codo",
                        help="Como elegir k si no se pasa --k: codo de la inercia (por defecto) o mayor silueta entre 3 y 6.")
    parser.add_argument("--peso-posicion", type=float, default=1.0, dest="peso_posicion",
                        help="Peso de los indicadores de posicion en el clustering (1 = igual que las demas variables).")
    nl00.agregar_argumentos(parser)
    args, desconocidos = parser.parse_known_args(argv)
    if desconocidos:
        raise SystemExit(f"Opciones no reconocidas: {desconocidos}.")

    import config

    ruta = config.ruta_reports_script(Path(__file__).stem)
    d, meta = nl00.cargar_muestra(args, verbose=False)
    df = d["df"].reset_index(drop=True)
    n = len(d["y"])
    jug = d["jug_idx"].astype(int)

    edad = np.asarray(d["edad"], float)
    x_edad = (edad - 20.0) / 2.0 if np.median(edad) > 10 else edad
    print(f"Edad: mediana {np.median(edad):.2f} (si es ~20 son anos; si es ~0 ya viene centrada).")
    pos = np.asarray(d["pos_idx"]).astype(int)
    pos_dummies = np.eye(int(pos.max()) + 1)[pos]
    nombres_pos = {}
    if "posicion_amplia_predominante" in df.columns:
        for p_ in np.unique(pos):
            nombres_pos[int(p_)] = str(df.loc[pos == p_, "posicion_amplia_predominante"].iloc[0])
    nombre_pos = lambda p_: nombres_pos.get(int(p_), f"pos{int(p_)}")  # noqa: E731

    Xr, Xa, Xc = np.asarray(d["X_rend"], float), np.asarray(d["X_atr"], float), np.asarray(d["X_ctx"], float)
    cr, ca = columnas_continuas(Xr, meta["cols_rend"]), columnas_continuas(Xa, meta["cols_atr"])
    nombres_f = ["edad"] + [meta["cols_rend"][j] for j in cr] + [meta["cols_atr"][j] for j in ca]
    F = np.column_stack([x_edad, Xr[:, cr], Xa[:, ca]])
    F = estandarizar(F)
    F = np.column_stack([F, args.peso_posicion * pos_dummies])
    print(f"Variables del clustering ({F.shape[1]}): {', '.join(nombres_f)} + posicion (indicadores). "
          f"No entran el valor ni el contexto.")

    tabla1 = evaluar_k(F, KS)
    tabla1["reduccion_inercia_pct"] = 100 * (-tabla1["inercia"].pct_change()).fillna(np.nan)
    k_codo = elegir_k_codo(tabla1["k"], tabla1["inercia"])
    print("\nEleccion de k (inercia: mas baja = grupos mas compactos, y reduccion_inercia_pct es cuanto baja al sumar un grupo; "
          "silueta: mas alto = grupos mas separados; estabilidad ARI: 1 = grupos identicos al remuestrear):")
    with pd.option_context("display.width", 200, "display.float_format", "{:,.3f}".format):
        print(tabla1.to_string(index=False))
    print(f"\nCodo de la inercia: k = {k_codo}. Mayor silueta entre 3 y 6: k = {elegir_k(tabla1)}.")
    k = args.k or (k_codo if args.criterio == "codo" else elegir_k(tabla1))
    print(f"Se usa k = {k}" + (" (pedido con --k)." if args.k else f" (criterio: {args.criterio})."))
    grafico_codo(tabla1, k_codo, k, ruta / "fig_codo.png")

    from sklearn.cluster import KMeans

    etiquetas = KMeans(n_clusters=k, n_init=10, random_state=SEMILLA).fit(F).labels_
    cambian = pd.Series(etiquetas).groupby(jug).nunique()
    print(f"Jugadores con filas en mas de un perfil: {int((cambian > 1).sum())} de {len(cambian)} "
          f"({100 * (cambian > 1).mean():.0f} %; de los que tienen mas de una fila: "
          f"{100 * (cambian[pd.Series(jug).value_counts().sort_index().values > 1] > 1).mean():.0f} %).")

    # ---- Tabla 2: como es cada perfil
    y_log = d["y"] + meta["media_y"]
    perfiles = []
    for c in range(k):
        m = etiquetas == c
        fila = {"perfil": c, "filas": int(m.sum()), "jugadores": int(len(np.unique(jug[m]))),
                "edad_media": float(edad[m].mean() if np.median(edad) > 10 else x_edad[m].mean() * 2 + 20),
                "valor_mediano_eur": float(np.exp(np.median(y_log[m])))}
        for p_ in np.unique(pos):
            fila["pct_" + nombre_pos(p_)] = float(100 * (pos[m] == p_).mean())
        for j, nombre in zip(cr, [meta["cols_rend"][j] for j in cr]):
            fila[nombre] = float(Xr[m, j].mean())
        for j in ca:
            fila[meta["cols_atr"][j]] = float(Xa[m, j].mean())
        perfiles.append(fila)
    tabla2 = pd.DataFrame(perfiles)
    print("\nPerfiles (medias; las variables de rendimiento van estandarizadas, 0 = promedio de la muestra):")
    with pd.option_context("display.width", 250, "display.max_columns", 50, "display.float_format", "{:,.2f}".format):
        print(tabla2.to_string(index=False))

    # ---- Tabla 3 y 4: efecto del contexto por perfil
    controles = np.column_stack([np.ones(n), x_edad, x_edad ** 2, pos_dummies[:, 1:], Xr, Xa])
    nombres_ctx = list(meta["cols_ctx"])
    X_total = np.column_stack([controles, Xc])
    j0 = controles.shape[1]
    filas = []
    for c in range(k):
        m = etiquetas == c
        _, g = np.unique(jug[m], return_inverse=True)
        beta, se, rango = ols_agrupado(y_log[m] - y_log[m].mean(), X_total[m], g)
        for i, nombre in enumerate(nombres_ctx):
            filas.append({"perfil": c, "variable": nombre, "coef": float(beta[j0 + i]), "se": float(se[j0 + i]),
                          "z": float(beta[j0 + i] / se[j0 + i]) if se[j0 + i] > 0 else np.nan, "filas": int(m.sum())})
    tabla3 = pd.DataFrame(filas)
    print("\nEfecto del contexto por perfil (coeficiente por desvio estandar de la variable, en log del valor; EE agrupado por jugador):")
    print(tabla3.pivot(index="variable", columns="perfil", values="coef").round(3).to_string())
    print("\nz (coeficiente / EE):")
    print(tabla3.pivot(index="variable", columns="perfil", values="z").round(1).to_string())

    het = []
    for nombre in nombres_ctx:
        sub = tabla3[tabla3["variable"] == nombre]
        Q, gl, p = heterogeneidad(sub["coef"], sub["se"])
        het.append({"variable": nombre, "Q": Q, "gl": gl, "p": p, "coef_min": float(sub["coef"].min()),
                    "coef_max": float(sub["coef"].max())})
    tabla4 = pd.DataFrame(het)
    print("\nHeterogeneidad entre perfiles (prueba aproximada; p chico = el coeficiente no es el mismo en todos los perfiles):")
    with pd.option_context("display.width", 200, "display.float_format", "{:,.3f}".format):
        print(tabla4.to_string(index=False))

    guardar(tabla1, ruta / "tabla1_eleccion_k.csv")
    guardar(tabla2, ruta / "tabla2_perfiles.csv")
    guardar(tabla3, ruta / "tabla3_efectos_por_perfil.csv")
    guardar(tabla4, ruta / "tabla4_heterogeneidad.csv")
    print(f"\nListo. Tablas en {ruta}.")


if __name__ == "__main__":
    main()
