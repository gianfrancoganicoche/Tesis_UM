"""
nl04c (28/11/2026): COEFICIENTE de la interaccion exito deportivo del club x produccion ofensiva, con la muestra final.

POR QUE EXISTE: m03 --mas ctx_x_prod mostro que agregar la interaccion mejora la prediccion de jugadores nuevos
(delta ELPD +38 a +40, unos 3,7 SE; con target_accept 0.99 y 0 divergencias). El delta ELPD dice que ayuda, no en que
direccion. Aca se ajusta UNA vez el modelo final + la interaccion con todas las filas y se responde:

    ¿cuanto pesa el exito deportivo del club (por 1 desvio) en jugadores con produccion baja, media y alta?

    efecto_exito(p) = b_ctx[pca_exito_deportivo] + b_inter * (p - promedio de produccion)

Resultado (28/11/2026, muestra final): b_inter = +0,076 (94 %: 0,060 a 0,091), POSITIVO: el exito del club pesa MAS cuando la
produccion propia es alta (efecto de +1 desvio: +14 % del valor con produccion p10, +34 % con p90). Es lo que ya insinuaban los
clusters (coeficiente de exito mayor en los perfiles de alta produccion). La hipotesis inicial, de signo contrario (el club
como senal cuando el rendimiento propio informa poco), NO se sostiene.

ESCALAS: el contexto va estandarizado (1 desvio); la produccion (z_participacion_produccion) se usa en sus unidades
originales; `b_inter` se reporta en esas unidades (se deshace la division por el desvio de nl04). Con --mundlak,
b_ctx es el efecto DENTRO del jugador (igual que en m02/m03); la interaccion modifica esa pendiente.
`pct_valor` = (exp(efecto) - 1) * 100: cambio porcentual del valor esperado por +1 desvio de exito del club.

SALIDAS (reports/nl04c_interaccion_ctx_prod/):
    <etiqueta>_efecto_por_nivel.csv    efecto del exito del club segun produccion (percentiles 10, 25, 50, 75, 90)
    <etiqueta>_interaccion.csv         coeficiente de la interaccion y probabilidad de que sea negativo
    <etiqueta>_resumen_ajuste.csv      convergencia

POR POSICION (--paquete ctx_x_prod_pos): una interaccion por posicion en el mismo modelo; el efecto del exito del club en el
promedio de produccion es comun. Se corre despues de m03 --mas ctx_x_prod ctx_x_prod_pos (ver abajo).

USO:
    uv run scripts/modelo_no_lineal/nl04c_interaccion_ctx_prod.py --mundlak --temporada rw --companieros-previo --solo-minutos-solidos --solo-datos-completos --objetivo-aceptacion 0.99 --tune 2000 --draws 1500 --etiqueta inter_ctx_prod

Requiere: uv add pymc nutpie arviz
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

_RAIZ_SCRIPTS = Path(__file__).resolve().parents[1]  # scripts/
for _carpeta in ("config", "dataset", "eda", "diagnosticos", "modelado", "modelo_no_lineal"):
    sys.path.insert(0, str(_RAIZ_SCRIPTS / _carpeta))

import nl00_muestra as nl00  # noqa: E402
import nl04_extensiones_bayesianas as nl04  # noqa: E402

PERCENTILES = (10, 25, 50, 75, 90)


# ---------------------------------------------------------------------------
# Piezas puras (se prueban con datos sinteticos, sin PyMC)
# ---------------------------------------------------------------------------

def resumir(x):
    """Media, desvio, intervalo del 94 % y probabilidad de que sea > 0, de un vector de draws."""
    x = np.asarray(x, dtype=float)
    lo, hi = np.percentile(x, [3, 97])
    return {"media": float(x.mean()), "desvio": float(x.std(ddof=1)), "p3": float(lo), "p97": float(hi),
            "prob_mayor_0": float((x > 0).mean())}


def efecto_por_nivel(b_exito, b_inter, produccion, promedio_produccion, percentiles=PERCENTILES):
    """
    b_exito, b_inter: (S,) draws; produccion: valores de la variable en la muestra.
    Devuelve una fila por percentil con el efecto del exito del club (por 1 desvio) a ese nivel de produccion.
    """
    filas = []
    for q in percentiles:
        p = float(np.percentile(produccion, q))
        ef = b_exito + b_inter * (p - promedio_produccion)
        r = resumir(ef)
        filas.append({"percentil_produccion": q, "produccion": p, "efecto_log": r["media"], "desvio": r["desvio"],
                      "p3": r["p3"], "p97": r["p97"], "prob_mayor_0": r["prob_mayor_0"],
                      "pct_valor": (np.exp(r["media"]) - 1) * 100,
                      "pct_valor_p3": (np.exp(r["p3"]) - 1) * 100, "pct_valor_p97": (np.exp(r["p97"]) - 1) * 100})
    return pd.DataFrame(filas)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main(argv=None):
    parser = argparse.ArgumentParser(description="nl04c: coeficiente de la interaccion exito del club x produccion.")
    parser.add_argument("--paquete", choices=["ctx_x_prod", "ctx_x_prod_pos"], default="ctx_x_prod",
                        help="ctx_x_prod_pos separa la interaccion por posicion.")
    parser.add_argument("--temporada", choices=["ninguno", "rw"], default="rw")
    parser.add_argument("--grado-edad", type=int, default=2)
    parser.add_argument("--mundlak", action="store_true")
    nl00.agregar_argumentos(parser)
    parser.add_argument("--etiqueta", default=None)
    parser.add_argument("--objetivo-aceptacion", type=float, default=0.99)
    parser.add_argument("--draws", type=int, default=1500)
    parser.add_argument("--tune", type=int, default=2000)
    parser.add_argument("--cadenas", type=int, default=4)
    parser.add_argument("--muestreador", choices=["pymc", "nutpie"], default="nutpie")
    args, desconocidos = parser.parse_known_args(argv)
    if desconocidos:
        raise SystemExit(f"Opciones no reconocidas: {desconocidos}. Revisar que el script este actualizado (ver --help).")

    import arviz as az
    import config
    import m02_modelo_base as m02
    import pymc as pm

    etiqueta = args.etiqueta or ("inter_ctx_prod" if args.paquete == "ctx_x_prod" else "inter_ctx_prod_pos")
    ruta_reports = config.ruta_reports_script(Path(__file__).stem)

    d, meta = nl00.cargar_muestra(args)
    paquete = args.paquete
    X_ext, _ = nl04.construir_extensiones(d, meta, [paquete])
    X_sin_escalar, nombres_sin = nl04.columnas_paquete(d, meta, paquete)
    kept = [c for c in range(X_sin_escalar.shape[1]) if X_sin_escalar[:, c].std() >= 1e-9]
    escalas = np.array([X_sin_escalar[:, c].std() for c in kept])
    nombres_kept = [nombres_sin[c] for c in kept]
    dm = nl04.con_extension(d, X_ext)
    produccion = d["X_rend"][:, meta["cols_rend"].index(nl04.VAR_PRODUCCION)]
    j_exito = meta["cols_ctx"].index(nl04.VAR_EXITO)

    modelo, _, _ = m02.construir_modelo(dm, meta, args.grado_edad, args.temporada, "normal", mundlak=args.mundlak)
    kw = {"nuts_sampler": "nutpie"} if args.muestreador == "nutpie" else {}
    print(f"\nAjuste con todas las filas ({len(dm['y'])} filas, {meta['n_jugadores']} jugadores), paquete = {paquete}")
    with modelo:
        idata = pm.sample(draws=args.draws, tune=args.tune, chains=args.cadenas, target_accept=args.objetivo_aceptacion,
                          random_seed=m02.SEMILLA, progressbar=False, **kw)

    sin_alfa = [v for v in idata.posterior.data_vars if not v.startswith("alfa") and not v.endswith("_raw")]
    resumen = m02.resumen_compatible(az, idata, sin_alfa)
    c_rhat, c_ess = m02.columna(resumen, "r_hat", "rhat"), m02.columna(resumen, "ess_bulk")
    conv = {"rhat_max": float(resumen[c_rhat].max()), "ess_bulk_min": float(resumen[c_ess].min()),
            "divergencias": int(idata.sample_stats["diverging"].sum())}
    pd.DataFrame([conv]).to_csv(ruta_reports / f"{etiqueta}_resumen_ajuste.csv", index=False)
    print(f"Convergencia: R-hat max {conv['rhat_max']:.3f}, ESS min {conv['ess_bulk_min']:.0f}, divergencias {conv['divergencias']}")

    post = idata.posterior
    b_ctx = post["b_ctx"].stack(s=("chain", "draw")).transpose("s", ...).to_numpy()
    b_atr = post["b_atr"].stack(s=("chain", "draw")).transpose("s", ...).to_numpy()
    b_cols = b_atr[:, b_atr.shape[1] - len(kept):] / escalas  # las extensiones son las ultimas columnas de X_atr
    b_exito = b_ctx[:, j_exito]
    p_prom = float(produccion.mean())

    filas_int, filas_nivel = [], []
    for c, nom in enumerate(nombres_kept):
        if paquete == "ctx_x_prod_pos":
            pos_nom = nom.split("_x_")[0]
            filtro = np.asarray(d["pos_idx"]) == meta["posiciones"].index(pos_nom)
        else:
            pos_nom, filtro = "todas", np.ones(len(produccion), dtype=bool)
        ri = resumir(b_cols[:, c])
        filas_int.append({"posicion": pos_nom, "filas": int(filtro.sum()), "sd_produccion": float(produccion[filtro].std()), **ri,
                          "prob_negativo": 1 - ri["prob_mayor_0"]})
        t = efecto_por_nivel(b_exito, b_cols[:, c], produccion[filtro], p_prom)
        t.insert(0, "posicion", pos_nom)
        filas_nivel.append(t)
    tabla_int = pd.DataFrame(filas_int)
    tabla = pd.concat(filas_nivel, ignore_index=True)
    tabla_int.to_csv(ruta_reports / f"{etiqueta}_interaccion.csv", index=False)
    tabla.to_csv(ruta_reports / f"{etiqueta}_efecto_por_nivel.csv", index=False)

    print(f"\nEfecto del exito del club en el promedio de produccion (comun a todas las posiciones): {b_exito.mean():.3f}")
    print("\nInteraccion exito del club x produccion (log del valor por 1 desvio de exito y 1 unidad de produccion):")
    with pd.option_context("display.width", 200, "display.float_format", "{:.3f}".format):
        print(tabla_int.to_string(index=False))
    print("\nEfecto del exito del club (+1 desvio) segun la produccion del jugador, dentro de cada posicion (intervalo 94 %):")
    with pd.option_context("display.width", 200, "display.float_format", "{:.3f}".format):
        print(tabla.to_string(index=False))
    sube = (tabla_int["media"] > 0).sum()
    print(f"\nLectura: la interaccion es positiva en {sube} de {len(tabla_int)} grupos (positiva = el exito del club pesa mas con mas produccion). "
          "Los grupos con pocas filas o poca variacion de produccion (arqueros) tienen intervalos anchos. "
          "Es un hallazgo exploratorio (la hipotesis salio de mirar los mismos datos).")
    print(f"\nListo. Tablas en {ruta_reports}.")

if __name__ == "__main__":
    main()
