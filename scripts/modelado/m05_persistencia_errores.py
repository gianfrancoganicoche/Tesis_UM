"""
m05_persistencia_errores.py -- Punto 9 (persistencia de los errores): que estructura reproduce el Wooldridge.

Contexto (28/11/2026): el modelo final con AR(1) da rho = 0,82 pero el Wooldridge observado (pendiente ~ -0,01 a
-0,03, rho implicado ~ 0,94) es mas persistente que el que implica ese AR(1) (-0,096). Este script mira el problema
sin PyMC, con el semivariograma de los residuos de efectos fijos por jugador, y contesta tres cosas:

  1. Que forma tiene la persistencia: el semivariograma g(k) = Var(u_{t+k} - u_t) / 2 por brecha k (en temporadas).
     Con un AR(1) estacionario g(k) = s_e^2 + s_ar^2 (1 - rho^k) se aplana; con un camino aleatorio (nivel local)
     g(k) = s_e^2 + (s_eta^2 / 2) k crece en linea recta. El efecto fijo del jugador se cancela en las diferencias.
  2. Cual de las estructuras ajusta mejor (AR(1), camino aleatorio con ruido, o las dos juntas) y que pendiente de
     Wooldridge implica cada una. La pendiente es una funcion de g(2)/g(1): pendiente = g(2) / (2 g(1)) - 1
     (iid: g(2) = g(1) y pendiente -0,5; camino aleatorio: g(2) = 2 g(1) y pendiente 0).
  3. Si es un efecto de seleccion de las tripletas: compara g(1) entre los jugadores con tres temporadas seguidas
     (los que usa el Wooldridge) y el resto.
  4. Si el supuesto del Wooldridge se cumple: la pendiente = (S2 - Sx - Sy) / (2 Sx) solo se traduce en un rho
     (rho ~ 1 + 2 pendiente) si los dos cambios consecutivos tienen la misma varianza (Sx = Sy). Se mide Sx (cambio mas
     viejo), Sy (cambio mas reciente), la correlacion entre ambos cambios y g(1) por edad.

Los residuos salen de una regresion de efectos fijos por jugador (equivalente al efecto DENTRO del Mundlak) con la
curva de edad por posicion, contexto, rendimiento y efecto de temporada; u = y - parte fija, que incluye alfa_i y el
error. No requiere PyMC: usa m02 y m03 solo para armar la misma muestra.

USO (modelo final):
    uv run scripts/modelado/m05_persistencia_errores.py --companieros-previo --solo-minutos-solidos --solo-datos-completos
Opciones: --excluir-temporadas 2013 2014 2015, --sin-porteros, --lag-max 8, --min-pares 100.

Salidas: reports/m05_persistencia_errores/<etiqueta>_semivariograma.csv, _ajustes.csv y reports/figuras/
m05_persistencia_errores/<etiqueta>_semivariograma.png.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import least_squares

_RAIZ_SCRIPTS = Path(__file__).resolve().parents[1]  # scripts/
for _carpeta in ("config", "dataset", "eda", "diagnosticos", "modelado"):
    sys.path.insert(0, str(_RAIZ_SCRIPTS / _carpeta))

import config  # noqa: E402
import m02_modelo_base as m02  # noqa: E402
import m03_contraste_h1 as m03  # noqa: E402


# ---------------------------------------------------------------------------
# Piezas puras (se prueban con datos sinteticos)
# ---------------------------------------------------------------------------

def residuos_efectos_fijos(d):
    """
    u = y - X b, con b estimado por efectos fijos por jugador (desvios respecto del promedio del jugador).
    X: curva de edad cuadratica por posicion, contexto, rendimiento y dummies de temporada. Las columnas que no varian
    dentro del jugador (atributos, promedios de Mundlak) no entran: desaparecen al restar el promedio.
    u contiene alfa_i + e_it (alfa_i se cancela en las diferencias que usa el semivariograma).
    """
    x = (np.asarray(d["edad"], dtype=float) - m02.EDAD_CENTRO) / m02.EDAD_ESCALA
    pos = np.asarray(d["pos_idx"])
    n_pos = int(pos.max()) + 1
    cols = []
    for k in range(n_pos):
        es = (pos == k).astype(float)
        cols += [es * x, es * x ** 2]
    temp = np.asarray(d["temp_idx"])
    for t in range(1, int(temp.max()) + 1):
        cols.append((temp == t).astype(float))
    X = np.column_stack(cols + [d["X_ctx"], d["X_rend"]])
    y = np.asarray(d["y"], dtype=float)
    j = np.asarray(d["jug_idx"])
    n = np.bincount(j).astype(float)

    def centrar(a):
        a = np.atleast_2d(a.T).T if a.ndim == 1 else a
        medias = np.column_stack([np.bincount(j, weights=a[:, c]) / n for c in range(a.shape[1])])
        return a - medias[j]

    Xc, yc = centrar(X), centrar(y[:, None])[:, 0]
    b, *_ = np.linalg.lstsq(Xc, yc, rcond=None)
    return y - X @ b


def semivariograma(df, col_u, lag_max):
    """
    Por brecha k = 1..lag_max: semivarianza g(k) = media de (u_{t+k} - u_t)^2 / 2 sobre todos los pares de filas del mismo
    jugador separados k temporadas, con error estandar agrupado por jugador. Devuelve un DataFrame.
    """
    base = df[[m02.COL_JUGADOR, m02.COL_TEMPORADA, col_u]]
    clave = [m02.COL_JUGADOR, m02.COL_TEMPORADA]
    filas = []
    for k in range(1, lag_max + 1):
        previo = base.assign(**{m02.COL_TEMPORADA: base[m02.COL_TEMPORADA] + k}).rename(columns={col_u: "u0"})
        par = base.merge(previo, on=clave)
        if par.empty:
            continue
        sq = ((par[col_u] - par["u0"]) ** 2 / 2).to_numpy()
        jug = par[m02.COL_JUGADOR].to_numpy()
        g = float(sq.mean())
        por_j = pd.Series(sq - g).groupby(jug).sum()
        se = float(np.sqrt((por_j ** 2).sum()) / len(sq))
        filas.append({"brecha": k, "semivarianza": g, "se": se, "pares": int(len(sq)), "jugadores": int(len(por_j))})
    return pd.DataFrame(filas)


def pendiente_implicada(g1, g2):
    """Pendiente del Wooldridge que implica un semivariograma: g(2) / (2 g(1)) - 1."""
    return g2 / (2.0 * g1) - 1.0


# Estructuras candidatas: devuelven g(k) a partir de los parametros (todos >= 0; rho en (0, 1))
def g_ar1(k, p):
    s_e2, s_ar2, rho = p
    return s_e2 + s_ar2 * (1.0 - rho ** k)


def g_rw(k, p):
    s_e2, s_eta2 = p
    return s_e2 + 0.5 * s_eta2 * k


def g_rw_ar1(k, p):
    s_e2, s_eta2, s_ar2, rho = p
    return s_e2 + 0.5 * s_eta2 * k + s_ar2 * (1.0 - rho ** k)


CANDIDATAS = {
    "AR(1) + ruido": (g_ar1, [0.02, 0.5, 0.8], [0, 0, 0.0], [1, 10, 0.999]),
    "camino aleatorio + ruido (nivel local)": (g_rw, [0.02, 0.1], [0, 0], [1, 10]),
    "camino aleatorio + AR(1) + ruido": (g_rw_ar1, [0.02, 0.05, 0.3, 0.7], [0, 0, 0, 0.0], [1, 10, 10, 0.999]),
}


def ajustar_candidatas(vg):
    """Minimos cuadrados ponderados por el error estandar de cada brecha. Devuelve un DataFrame con un ajuste por fila."""
    k = vg["brecha"].to_numpy(dtype=float)
    g = vg["semivarianza"].to_numpy()
    se = vg["se"].to_numpy()
    out = []
    for nombre, (f, p0, lo, hi) in CANDIDATAS.items():
        if len(k) <= len(p0):
            continue
        r = least_squares(lambda p: (f(k, p) - g) / se, p0, bounds=(lo, hi))
        chi2 = float((r.fun ** 2).sum())
        g1, g2 = float(f(np.array([1.0]), r.x)[0]), float(f(np.array([2.0]), r.x)[0])
        out.append({"estructura": nombre, "parametros": np.round(r.x, 4).tolist(), "chi2": chi2, "gl": int(len(k) - len(p0)),
                    "g1_ajustada": g1, "pendiente_wooldridge_implicada": pendiente_implicada(g1, g2),
                    "_f": f, "_p": r.x})
    return out


def tripletas(df):
    """Filas con las dos temporadas anteriores consecutivas: u, u1, u2 y los cambios dy = u - u1 (reciente), dx = u1 - u2 (viejo)."""
    clave = [m02.COL_JUGADOR, m02.COL_TEMPORADA]
    base = df[clave + ["u"]]
    u1 = base.assign(**{m02.COL_TEMPORADA: base[m02.COL_TEMPORADA] + 1}).rename(columns={"u": "u1"})
    u2 = base.assign(**{m02.COL_TEMPORADA: base[m02.COL_TEMPORADA] + 2}).rename(columns={"u": "u2"})
    t = df.merge(u1, on=clave).merge(u2, on=clave)
    t["dy"] = t["u"] - t["u1"]
    t["dx"] = t["u1"] - t["u2"]
    return t


def pares_lag1(df):
    """Pares de temporadas consecutivas con la edad de la anterior (edad0) y g = (u - u0)^2 / 2."""
    clave = [m02.COL_JUGADOR, m02.COL_TEMPORADA]
    base = df[clave + ["u", "edad"]]
    prev = base.assign(**{m02.COL_TEMPORADA: base[m02.COL_TEMPORADA] + 1}).rename(columns={"u": "u0", "edad": "edad0"})[clave + ["u0", "edad0"]]
    par = base.merge(prev, on=clave)
    par["g"] = (par["u"] - par["u0"]) ** 2 / 2
    return par


def jugadores_con_tripleta(df):
    """Jugadores con al menos tres temporadas consecutivas (los que usa el Wooldridge)."""
    t = df[[m02.COL_JUGADOR, m02.COL_TEMPORADA]].drop_duplicates()
    s = set(map(tuple, t.to_numpy()))
    return {j for j, a in s if (j, a + 1) in s and (j, a + 2) in s}


# ---------------------------------------------------------------------------

def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--companieros-previo", action="store_true", dest="companieros_previo")
    parser.add_argument("--solo-minutos-solidos", action="store_true", dest="solo_minutos_solidos")
    parser.add_argument("--umbral-minutos", type=float, default=450.0, dest="umbral_minutos")
    parser.add_argument("--solo-datos-completos", action="store_true", dest="solo_datos_completos")
    parser.add_argument("--sin-porteros", action="store_true", dest="sin_porteros")
    parser.add_argument("--excluir-temporadas", type=int, nargs="+", default=[], dest="excluir_temporadas")
    parser.add_argument("--lag-max", type=int, default=8, dest="lag_max")
    parser.add_argument("--min-pares", type=int, default=100, dest="min_pares",
                        help="Brechas con menos pares que esto no entran al ajuste.")
    parser.add_argument("--etiqueta", default=None)
    args = parser.parse_args(argv)

    import e08_poblacion_por_capa as e08
    etiqueta = args.etiqueta or ("persistencia" + ("_comp_prev" if args.companieros_previo else "")
                                 + (f"_min{int(args.umbral_minutos)}" if args.solo_minutos_solidos else "")
                                 + ("_completos" if args.solo_datos_completos else "")
                                 + ("_sinporteros" if args.sin_porteros else "")
                                 + ("_sin" + "_".join(map(str, args.excluir_temporadas)) if args.excluir_temporadas else ""))
    ruta_reports = config.ruta_reports_script(Path(__file__).stem)
    ruta_figuras = config.ruta_figuras_script(Path(__file__).stem)

    dataset = e08.cargar_dataset_modelado()
    if args.companieros_previo:
        candidatos = sorted(config.RUTA_DATOS_PROCESSED.glob("companieros_previo_*.csv"))
        if not candidatos:
            raise SystemExit("No hay data/processed/companieros_previo_*.csv: correr scripts/dataset/d10_construir_companieros_previo.py.")
        previo = pd.read_csv(candidatos[-1])
        dataset = dataset.rename(columns={"companieros_valor_promedio": "companieros_valor_promedio_misma_temp"})
        dataset = dataset.merge(previo[["player_id", "season", "companieros_valor_previo"]], on=["player_id", "season"], how="left")
        dataset["companieros_valor_promedio"] = dataset["companieros_valor_previo"]
    if args.sin_porteros:
        dataset = dataset[~dataset[m02.COL_POSICION].astype(str).str.lower().eq("arquero")]
    d, meta = m02.preparar_datos(dataset)
    if args.solo_minutos_solidos:
        d, meta, _ = m03.filtrar_minutos_solidos(d, meta, args.umbral_minutos)
    if args.solo_datos_completos:
        d, meta, _ = m03.filtrar_datos_completos(d, meta)
    if args.excluir_temporadas:
        df_previo = d["df"]
        d, meta, mascara = m03.filtrar_temporadas(d, meta, args.excluir_temporadas)
        d["df"] = df_previo.iloc[np.flatnonzero(mascara)].reset_index(drop=True)
    print(f"\nMuestra: {len(d['y'])} filas, {meta['n_jugadores']} jugadores.")

    df = d["df"][[m02.COL_JUGADOR, m02.COL_TEMPORADA]].copy()
    df["u"] = residuos_efectos_fijos(d)

    # 1. Wooldridge sobre los residuos de efectos fijos (comparable con el de m02)
    wool = m02.prueba_wooldridge(df, "u")
    print(f"\nWooldridge (residuos de efectos fijos): pendiente = {wool['pendiente']:.3f} (SE {wool['se_agrupado']:.3f}), "
          f"{wool['tripletas']} tripletas, {wool['jugadores']} jugadores; rho implicado ~ {wool['rho_implicado']:.2f}.")

    # 2. Semivariograma
    vg = semivariograma(df, "u", args.lag_max)
    vg_ok = vg[vg["pares"] >= args.min_pares].reset_index(drop=True)
    print("\nSemivariograma g(k) = Var(u_{t+k} - u_t) / 2 (el efecto de jugador se cancela):")
    with pd.option_context("display.width", 200, "display.float_format", "{:,.4f}".format):
        print(vg.to_string(index=False))
    if len(vg_ok) >= 2:
        print(f"\nCon los dos primeros g: g(2)/g(1) = {vg_ok.loc[1, 'semivarianza'] / vg_ok.loc[0, 'semivarianza']:.2f} -> pendiente del Wooldridge "
              f"{pendiente_implicada(vg_ok.loc[0, 'semivarianza'], vg_ok.loc[1, 'semivarianza']):.3f} "
              f"(iid: 1,00 y -0,50; camino aleatorio: 2,00 y 0,00).")

    # 3. Ajuste de estructuras
    ajustes = ajustar_candidatas(vg_ok)
    print(f"\nAjuste de estructuras al semivariograma (brechas con >= {args.min_pares} pares: {vg_ok['brecha'].tolist()}):")
    tabla = pd.DataFrame([{k: v for k, v in a.items() if not k.startswith("_")} for a in ajustes])
    with pd.option_context("display.width", 220, "display.max_colwidth", 60, "display.float_format", "{:,.3f}".format):
        print(tabla.to_string(index=False))
    print("  (chi2 chico = ajusta mejor; parametros: ruido, varianza del paso / del AR, rho. La pendiente implicada se compara con la observada.)")

    # 4. Seleccion de tripletas
    con_trip = jugadores_con_tripleta(df)
    df["con_tripleta"] = df[m02.COL_JUGADOR].isin(con_trip)
    sel = []
    for nombre, sub in (("con tripleta", df[df["con_tripleta"]]), ("sin tripleta", df[~df["con_tripleta"]])):
        v = semivariograma(sub, "u", 2)
        if len(v):
            fila = {"grupo": nombre, "jugadores": int(sub[m02.COL_JUGADOR].nunique()), "filas": len(sub),
                    "g1": float(v.loc[0, "semivarianza"]), "pares_1": int(v.loc[0, "pares"])}
            if len(v) > 1:
                fila["g2"] = float(v.loc[1, "semivarianza"])
                fila["g2_sobre_g1"] = fila["g2"] / fila["g1"]
            sel.append(fila)
    sel = pd.DataFrame(sel)
    print("\nSeleccion de las tripletas (g(1) y g(2) entre jugadores con y sin tres temporadas seguidas):")
    with pd.option_context("display.width", 200, "display.float_format", "{:,.4f}".format):
        print(sel.to_string(index=False))

    # 5. Simetria de los cambios dentro de las tripletas (supuesto del Wooldridge)
    t = tripletas(df.assign(edad=d["edad"]))
    sim = {}
    if len(t) >= 30:
        sx, sy, s2 = float((t["dx"] ** 2).mean()), float((t["dy"] ** 2).mean()), float(((t["dx"] + t["dy"]) ** 2).mean())
        corr = float(np.corrcoef(t["dx"], t["dy"])[0, 1])
        por_j = pd.Series((t["dx"] - t["dx"].mean()) * (t["dy"] - t["dy"].mean())).groupby(t[m02.COL_JUGADOR].to_numpy()).sum()
        se_corr = float(np.sqrt((por_j ** 2).sum()) / (len(t) * t["dx"].std() * t["dy"].std()))
        sim = {"tripletas": len(t), "Sx_cambio_viejo": sx, "Sy_cambio_reciente": sy, "Sx_sobre_Sy": sx / sy, "S2": s2,
               "pendiente": (s2 - sx - sy) / (2 * sx), "corr_cambios": corr, "se_corr": se_corr}
        print(f"\nSimetria de los cambios (tripletas: {len(t)}): varianza del cambio mas viejo Sx = {sx:.3f}; del mas reciente Sy = {sy:.3f} "
              f"(Sx/Sy = {sx / sy:.2f}; con estacionariedad deberia ser 1).")
        print(f"  Correlacion entre cambios consecutivos = {corr:.3f} (SE {se_corr:.3f}); camino aleatorio: 0; AR(1) con rho = 0,83 sin ruido: {-(1 - 0.83) / 2:.3f}; iid: -0,5.")
        print("  Si Sx > Sy el Wooldridge no se traduce en un rho (rho ~ 1 + 2 pendiente supone Sx = Sy); la correlacion entre cambios si es comparable.")
    par = pares_lag1(df.assign(edad=d["edad"]))
    por_edad = par.groupby(pd.cut(par["edad0"], [0, 18.5, 19.5, 20.5, 21.5, 22.5, 40])).agg(g1=("g", "mean"), pares=("g", "size")).reset_index()
    por_edad["edad_t_menos_1"] = por_edad["edad0"].astype(str)
    print("\nSemivarianza de lag 1 por edad (edad en la temporada anterior): si baja con la edad, los errores no son homocedasticos.")
    with pd.option_context("display.width", 200, "display.float_format", "{:,.3f}".format):
        print(por_edad[["edad_t_menos_1", "g1", "pares"]].to_string(index=False))

    # Salidas
    vg.to_csv(ruta_reports / f"{etiqueta}_semivariograma.csv", index=False)
    tabla.to_csv(ruta_reports / f"{etiqueta}_ajustes.csv", index=False)
    sel.to_csv(ruta_reports / f"{etiqueta}_seleccion_tripletas.csv", index=False)
    pd.DataFrame([{**wool, **sim}]).to_csv(ruta_reports / f"{etiqueta}_wooldridge_efectos_fijos.csv", index=False)
    por_edad[["edad_t_menos_1", "g1", "pares"]].to_csv(ruta_reports / f"{etiqueta}_g1_por_edad.csv", index=False)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.errorbar(vg["brecha"], vg["semivarianza"], yerr=1.96 * vg["se"], fmt="o", color="black", label="observado (IC 95 %)", zorder=3)
    kk = np.linspace(1, max(vg["brecha"].max(), 2), 60)
    for a in ajustes:
        ax.plot(kk, a["_f"](kk, a["_p"]), label=f"{a['estructura']} (chi2 {a['chi2']:.1f})")
    ax.set_xlabel("Brecha entre temporadas (k)")
    ax.set_ylabel("Semivarianza g(k)")
    ax.set_title("Persistencia de los errores: semivariograma de los residuos de efectos fijos")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(ruta_figuras / f"{etiqueta}_semivariograma.png", dpi=150)
    print(f"\nListo. Tablas en {ruta_reports}, figura en {ruta_figuras}.")


if __name__ == "__main__":
    main()
