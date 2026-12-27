"""
m08 (26/12/2026): las dos interacciones exploratorias, rehechas con el valor de los companeros en log.

QUE HACE (version frecuentista, ML con intercepto aleatorio por jugador, como m07; tarda segundos):

  A. EXITO DEL CLUB x MINUTOS (y x produccion ofensiva), muestra sub-23 del modelo final.
     Se agregan al modelo el logaritmo de los minutos (centrado), exito x log(minutos) y exito x produccion
     (z_participacion_produccion). Se contrasta cada interaccion por separado (1 gl) y las dos juntas (2 gl).
     Version "total" (sin promedios de Mundlak) y version "dentro" (con los promedios de Mundlak del contexto y de
     los terminos agregados). Tambien por periodo (2013-2019 y 2020-2025, solo version total).
     Efecto de +1 DE de exito por terciles de produccion y minutos (600 y 3.000).

  B. EXITO DEL CLUB x EDAD, jugadores de todas las edades (curva de edad de grado 4, centrada en 25 y escala 5).
     Version "total", version "dentro" y version "de una temporada a la otra" (primeras diferencias, EE agrupados por
     jugador). Efecto de +1 DE de exito a los 20, 25 y 30 anios. Total y por periodo.

SUPUESTOS: igual que m07 (el LRT supone bien especificada la covarianza; se reporta el Wald con EE agrupados por jugador,
que es el que hay que mirar). Es un analisis exploratorio, no entra en el modelo final.

USO:
    uv run scripts/modelado/m08_interacciones.py --companieros-log
    uv run scripts/modelado/m08_interacciones.py --companieros-log --solo A      (o --solo B)

SALIDAS: reports/m08_interacciones/interacciones.csv
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import chi2, norm

_RAIZ_SCRIPTS = Path(__file__).resolve().parents[1]
for _c in ("config", "dataset", "eda", "diagnosticos", "modelado", "modelo_no_lineal"):
    sys.path.insert(0, str(_RAIZ_SCRIPTS / _c))

import m07_lrt_frecuentista as m07  # noqa: E402


# ---------------------------------------------------------------- carga

def cargar(args, todas_las_edades):
    """Misma muestra que el modelo final (nl00); con todas las edades recentra la curva de edad como m03."""
    import e08_poblacion_por_capa as e08
    import m02_modelo_base as m02
    import nl00_muestra as nl00

    original = e08.cargar_dataset_modelado
    centro = (m02.EDAD_CENTRO, m02.EDAD_ESCALA)
    if todas_las_edades:
        def todos():
            ds = original()
            ds["es_poblacion_h1"] = ds["edad"].notna()
            return ds
        e08.cargar_dataset_modelado = todos
        m02.EDAD_CENTRO, m02.EDAD_ESCALA = 25.0, 5.0
    try:
        d, meta = nl00.cargar_muestra(args, verbose=False)
    finally:
        e08.cargar_dataset_modelado = original
        m02.EDAD_CENTRO, m02.EDAD_ESCALA = centro
    return d, meta


# ---------------------------------------------------------------- diseno

def subconjunto(d, meta, mascara):
    """Submuestra consistente: reindexa jugadores y temporadas, y saca los promedios de Mundlak."""
    jug = np.unique(d["jug_idx"][mascara], return_inverse=True)[1]
    temp_orig = d["temp_idx"][mascara]
    temps = np.unique(temp_orig)
    temp = np.searchsorted(temps, temp_orig)
    d2 = {"y": d["y"][mascara], "edad": d["edad"][mascara], "pos_idx": d["pos_idx"][mascara], "jug_idx": jug,
          "temp_idx": temp, "df": d["df"].loc[mascara].reset_index(drop=True)}
    for k in ("X_ctx", "X_rend", "X_atr"):
        d2[k] = d[k][mascara]
    d2["X_mun"] = np.zeros((mascara.sum(), 0))
    m2 = dict(meta)
    m2["temporadas"] = [meta["temporadas"][t] for t in temps]
    m2["cols_mun"] = []
    m2["n_jugadores"] = int(jug.max()) + 1
    return d2, m2


def medias_jugador(v, jug):
    n = np.bincount(jug).astype(float)
    return (np.bincount(jug, weights=v) / n)[jug]


def armar(d, meta, grado, extras, dentro):
    """X del modelo final (sin Mundlak si no es `dentro`) + columnas extra (+ sus promedios por jugador si `dentro`)."""
    d = dict(d)
    if not dentro:
        d["X_mun"] = np.zeros((len(d["y"]), 0))
        meta = dict(meta, cols_mun=[])
    X, nombres = m07.matriz_disenio(d, meta, grado)
    cols, nom = [X], list(nombres)
    for k, v in extras.items():
        cols.append(v[:, None])
        nom.append(k)
    if dentro:
        for k, v in extras.items():
            cols.append(medias_jugador(v, d["jug_idx"])[:, None])
            nom.append("mun_" + k)
    return np.column_stack(cols), nom


def contrastar(y, X, nom, jug, completo, sacar):
    idx = [nom.index(c) for c in sacar]
    restr = m07.ajustar_ml(y, np.delete(X, idx, axis=1), jug)
    lr = 2 * (completo["ll"] - restr["ll"])
    b = completo["beta"][idx]
    wald = float(b @ np.linalg.solve(completo["V"][np.ix_(idx, idx)], b))
    gl = len(idx)
    return lr, float(chi2.sf(lr, gl)), wald, float(chi2.sf(wald, gl))


def ee_coef(res, nom, nombre):
    k = nom.index(nombre)
    return res["beta"][k], float(np.sqrt(res["V"][k, k]))


def efecto(res, nom, combos):
    """Efecto lineal sum(c_k b_k) y su EE agrupado, en % (exp(b) - 1)."""
    c = np.zeros(len(res["beta"]))
    for nombre, peso in combos.items():
        c[nom.index(nombre)] = peso
    b = float(c @ res["beta"])
    se = float(np.sqrt(c @ res["V"] @ c))
    return b, se


def pct(b):
    return 100 * (np.exp(b) - 1)


# ---------------------------------------------------------------- A: exito x minutos / produccion

def parte_a(args, salida):
    d, meta = cargar(args, False)
    df = d["df"]
    ex = d["X_ctx"][:, meta["cols_ctx"].index("pca_exito_deportivo")]
    rend = list(meta["cols_rend"])
    prod = d["X_rend"][:, rend.index("z_participacion_produccion")]
    lmin_raw = np.log(df["minutos_totales"].to_numpy(dtype=float))
    lmin_media = lmin_raw.mean()
    lmin = lmin_raw - lmin_media
    extras = {"log_minutos": lmin, "exito_x_minutos": ex * lmin, "exito_x_produccion": ex * prod}
    print("\n" + "=" * 78)
    print(f"A. EXITO DEL CLUB x MINUTOS y x PRODUCCION  ({len(d['y'])} filas, {meta['n_jugadores']} jugadores, sub-23)")
    print("=" * 78)
    for modo, dentro in (("total", False), ("dentro del jugador", True)):
        X, nom = armar(d, meta, 2, extras, dentro)
        res = m07.ajustar_ml(d["y"], X, d["jug_idx"])
        print(f"\n[{modo}] sigma_alfa = {res['sigma_alfa']:.3f}")
        b, se = ee_coef(res, nom, "pca_exito_deportivo")
        print(f"  exito (a minutos y produccion medios): {b:+.3f} (EE {se:.3f}) -> {pct(b):+.1f} % por DE")
        for etiqueta, sacar in (("exito x minutos", ["exito_x_minutos"]),
                                ("exito x produccion", ["exito_x_produccion"]),
                                ("las dos juntas", ["exito_x_minutos", "exito_x_produccion"])):
            lr, p_lr, w, p_w = contrastar(d["y"], X, nom, d["jug_idx"], res, sacar)
            coef = ""
            if len(sacar) == 1:
                b1, s1 = ee_coef(res, nom, sacar[0])
                coef = f"coef {b1:+.3f} (EE {s1:.3f})  "
            print(f"  {etiqueta:<20s} {coef}LRT {lr:7.1f} p = {p_lr:.3g} | Wald agrupado {w:7.1f} p = {p_w:.3g}")
            salida.append({"parte": "A", "modo": modo, "contraste": etiqueta, "gl": len(sacar), "LR": lr, "p_LR": p_lr,
                           "Wald": w, "p_Wald": p_w})
        if not dentro:
            terc = np.quantile(prod, [1 / 3, 2 / 3])
            grupos = {"produce poco": prod[prod <= terc[0]].mean(),
                      "produce medio": prod[(prod > terc[0]) & (prod <= terc[1])].mean(),
                      "produce mucho": prod[prod > terc[1]].mean()}
            print("  Efecto de +1 DE de exito (en %), segun produccion y minutos:")
            for g, pv in grupos.items():
                fila = []
                for mins in (600, 3000):
                    bb, ss = efecto(res, nom, {"pca_exito_deportivo": 1.0,
                                               "exito_x_minutos": float(np.log(mins) - lmin_media),
                                               "exito_x_produccion": float(pv)})
                    fila.append(f"{mins} min: {pct(bb):+.1f} % (EE {100 * ss:.1f} pp)")
                print(f"    {g:<14s} " + "   ".join(fila))
    # por periodo
    print("\n  Por periodo (total):")
    for nombre, mascara in (("2013-2019", df["season"].to_numpy() <= 2019), ("2020-2025", df["season"].to_numpy() >= 2020)):
        d2, m2 = subconjunto(d, meta, mascara)
        e2 = {k: v[mascara] for k, v in extras.items()}
        X, nom = armar(d2, m2, 2, e2, False)
        res = m07.ajustar_ml(d2["y"], X, d2["jug_idx"])
        lr, p_lr, w, p_w = contrastar(d2["y"], X, nom, d2["jug_idx"], res, ["exito_x_minutos"])
        b1, s1 = ee_coef(res, nom, "exito_x_minutos")
        print(f"    {nombre} ({mascara.sum()} filas): exito x minutos {b1:+.3f} (EE {s1:.3f}), LRT p = {p_lr:.3g}, Wald p = {p_w:.3g}")
        salida.append({"parte": "A", "modo": f"total {nombre}", "contraste": "exito x minutos", "gl": 1, "LR": lr,
                       "p_LR": p_lr, "Wald": w, "p_Wald": p_w})


# ---------------------------------------------------------------- B: exito x edad

def mco_agrupado(y, X, grupo):
    k = X.shape[1]
    XtX = X.T @ X
    A = np.linalg.pinv(XtX)
    beta = A @ (X.T @ y)
    e = y - X @ beta
    scores = np.column_stack([np.bincount(grupo, weights=X[:, j] * e) for j in range(k)])
    G = len(np.unique(grupo))
    V = G / (G - 1) * A @ (scores.T @ scores) @ A
    return beta, V


def primeras_diferencias(d, meta, ex, edad_c, grado):
    """Delta y sobre Delta de X entre temporadas consecutivas del mismo jugador."""
    X, nom = armar(d, meta, grado, {"exito_x_edad": ex * edad_c}, False)
    jug, temp = d["jug_idx"], d["temp_idx"]
    orden = np.lexsort((temp, jug))
    j, t, y, X = jug[orden], temp[orden], d["y"][orden], X[orden]
    ok = (j[1:] == j[:-1]) & (t[1:] - t[:-1] == 1)
    dy = (y[1:] - y[:-1])[ok]
    dX = (X[1:] - X[:-1])[ok]
    grupo = np.unique(j[1:][ok], return_inverse=True)[1]
    mantener = [c for c in range(dX.shape[1]) if np.abs(dX[:, c]).max() > 1e-12]
    nom2 = [nom[c] for c in mantener]
    dX = dX[:, mantener]
    beta, V = mco_agrupado(dy, dX, grupo)
    return {"beta": beta, "V": V}, nom2, int(ok.sum())


def parte_b(args, salida):
    d, meta = cargar(args, True)
    df = d["df"]
    edad_c = (d["edad"] - 25.0) / 5.0
    ex = d["X_ctx"][:, meta["cols_ctx"].index("pca_exito_deportivo")]
    grado = 4
    print("\n" + "=" * 78)
    print(f"B. EXITO DEL CLUB x EDAD  ({len(d['y'])} filas, {meta['n_jugadores']} jugadores, todas las edades)")
    print("=" * 78)
    extras = {"exito_x_edad": ex * edad_c}

    def reporta(nombre, res, nom):
        fila = []
        for a in (20, 25, 30):
            bb, ss = efecto(res, nom, {"pca_exito_deportivo": 1.0, "exito_x_edad": (a - 25) / 5.0})
            fila.append(f"{a} anios: {pct(bb):+.1f} % (EE {100 * ss:.1f} pp)")
        print(f"  [{nombre}] efecto de +1 DE de exito: " + "   ".join(fila))

    for modo, dentro in (("total", False), ("dentro del jugador", True)):
        X, nom = armar(d, meta, grado, extras, dentro)
        res = m07.ajustar_ml(d["y"], X, d["jug_idx"])
        lr, p_lr, w, p_w = contrastar(d["y"], X, nom, d["jug_idx"], res, ["exito_x_edad"])
        b1, s1 = ee_coef(res, nom, "exito_x_edad")
        print(f"\n[{modo}] exito x edad: {b1:+.3f} por 5 anios (EE {s1:.3f}), LRT {lr:.1f} p = {p_lr:.3g}, Wald agrupado {w:.1f} p = {p_w:.3g}")
        reporta(modo, res, nom)
        salida.append({"parte": "B", "modo": modo, "contraste": "exito x edad", "gl": 1, "LR": lr, "p_LR": p_lr,
                       "Wald": w, "p_Wald": p_w})
    res, nom, n_pares = primeras_diferencias(d, meta, ex, edad_c, grado)
    b1, s1 = ee_coef(res, nom, "exito_x_edad")
    z = b1 / s1
    print(f"\n[de una temporada a la otra, {n_pares} pares] exito x edad: {b1:+.3f} (EE {s1:.3f}), Wald p = {2 * norm.sf(abs(z)):.3g}")
    reporta("primeras diferencias", res, nom)
    salida.append({"parte": "B", "modo": "primeras diferencias", "contraste": "exito x edad", "gl": 1, "LR": np.nan,
                   "p_LR": np.nan, "Wald": z * z, "p_Wald": 2 * norm.sf(abs(z))})
    print("\n  Por periodo (primeras diferencias, exito x edad):")
    for nombre, mascara in (("2013-2019", df["season"].to_numpy() <= 2019), ("2020-2025", df["season"].to_numpy() >= 2020)):
        d2, m2 = subconjunto(d, meta, mascara)
        res2, nom2, n2 = primeras_diferencias(d2, m2, ex[mascara], edad_c[mascara], grado)
        b2, s2 = ee_coef(res2, nom2, "exito_x_edad")
        print(f"    {nombre} ({n2} pares): {b2:+.3f} (EE {s2:.3f}), Wald p = {2 * norm.sf(abs(b2 / s2)):.3g}")
        salida.append({"parte": "B", "modo": f"primeras diferencias {nombre}", "contraste": "exito x edad", "gl": 1,
                       "LR": np.nan, "p_LR": np.nan, "Wald": (b2 / s2) ** 2, "p_Wald": 2 * norm.sf(abs(b2 / s2))})


def main():
    import config
    import nl00_muestra as nl00

    parser = argparse.ArgumentParser(description="m08: interacciones exploratorias (exito x minutos, exito x edad).")
    nl00.agregar_argumentos(parser)
    parser.add_argument("--solo", choices=["A", "B"], default=None)
    parser.set_defaults(companieros_previo=True, solo_minutos_solidos=True, solo_datos_completos=True)
    args = parser.parse_args()
    salida = []
    if args.solo in (None, "A"):
        parte_a(args, salida)
    if args.solo in (None, "B"):
        parte_b(args, salida)
    ruta = config.ruta_reports_script(Path(__file__).stem) / ("interacciones_comp_log.csv" if args.companieros_log else "interacciones.csv")
    pd.DataFrame(salida).to_csv(ruta, index=False)
    print(f"\nListo. Tabla en {ruta}")


if __name__ == "__main__":
    main()
