"""
f03: confirmacion final de la etapa predictiva (F6). Se corre UNA vez, con el diseno ya congelado por f01 y f02.

DISENO
  * Se entrena con las temporadas anio-inicio..2023 y se predicen 2024 y 2025 POR SEPARADO (dos cortes con el mismo
    modelo entrenado: la brecha respecto del entrenamiento es de 1 y de 2 temporadas).
  * Pasos frecuentistas (los de f02): paso0 valor previo, paso1 edad+posicion, paso2 +rendimiento, paso3 +contexto,
    paso4 boosting, y la sensibilidad paso3s/paso5 con valor previo.
  * Pasos bayesianos (modelo jerarquico de m02, intercepto aleatorio por jugador, sin efecto de temporada, sin Mundlak):
    b_paso1 = edad+posicion, b_paso2 = +rendimiento y atributos, b_paso3 = +contexto. Se ajusta cada uno UNA vez con los
    datos <= 2023 y se predice la media posterior del predictor lineal:
        jugador conocido (con filas de entrenamiento): incluye su efecto de jugador (media posterior de alfa_i)
        jugador nuevo: efecto de jugador = 0 (la prediccion marginal)
    No usa Mundlak: el promedio del jugador incluiria las temporadas a predecir.
  * Nivel de precios: no hay efecto de temporada, asi que 2024 y 2025 se predicen con el nivel de 2013..2023. Se reporta
    el error crudo y el recentrado (se resta el sesgo medio de cada anio y paso), igual que en f02.

COMO CORRERLO
    uv run scripts/modelado/f03_confirmacion_final.py --companieros-log
  Variantes: --todas-las-edades --grado-edad 2 (sensibilidad), --sin-bayes (solo la parte frecuentista, tarda segundos),
  --rapido (500/500, 2 cadenas; solo para probar que corre).

SALIDAS en reports/f03_confirmacion_final/ (sufijos _todas_edades y/o _comp_log):
    cortes.csv, resumen.csv, diferencias.csv, predicciones.csv, convergencia.csv
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

_AQUI = Path(__file__).resolve().parent
for _p in (_AQUI, _AQUI.parent, _AQUI.parent / "modelo_no_lineal"):
    sys.path.insert(0, str(_p))

import f02_prediccion_origen_movil as f02  # noqa: E402

ANIOS_PRUEBA = (2024, 2025)
ULTIMO_ENTRENAMIENTO = 2023
BLOQUES_QUITAR = {"b_paso1": ("rend", "atr", "ctx"), "b_paso2": ("ctx",), "b_paso3": ()}


def modelo_del_paso(d, meta, paso):
    """Diccionario del modelo con los bloques que no entran en el paso reemplazados por una columna de ceros."""
    import m03_contraste_h1 as m03

    out = d
    for b in BLOQUES_QUITAR[paso]:
        out = m03.quitar_bloque(out, b, meta)
    return out


def ajustar_bayes(d_tr, meta_tr, args, semilla):
    """Ajusta el modelo jerarquico y devuelve (medias posteriores en el formato de predictor_lineal, convergencia)."""
    import arviz as az
    import pymc as pm
    import m02_modelo_base as m02

    modelo, _, usar_temporada = m02.construir_modelo(d_tr, meta_tr, args.grado_edad, "ninguno", "normal",
                                                     mundlak=False, ar1=False)
    tune, draws, chains = (500, 500, 2) if args.rapido else (1000, 1000, 4)
    tune, draws, chains = args.tune or tune, args.draws or draws, args.cadenas or chains
    kw = {"nuts_sampler": "nutpie"} if args.muestreador == "nutpie" else {}
    with modelo:
        idata = pm.sample(draws=draws, tune=tune, chains=chains, target_accept=args.objetivo_aceptacion,
                          random_seed=semilla, progressbar=False, **kw)
    sin_alfa = [v for v in idata.posterior.data_vars if not v.startswith("alfa") and not v.endswith("_raw")]
    resumen = m02.resumen_compatible(az, idata, sin_alfa)
    c_rhat, c_ess = m02.columna(resumen, "r_hat", "rhat"), m02.columna(resumen, "ess_bulk")
    conv = {"rhat_max": float(resumen[c_rhat].max()) if c_rhat else np.nan,
            "ess_bulk_min": float(resumen[c_ess].min()) if c_ess else np.nan,
            "divergencias": int(idata.sample_stats["diverging"].sum())}
    return m02.medias_posteriores(idata, usar_temporada, meta_tr["n_jugadores"]), conv


def predecir_con_medias(p, d, te, jug_train_uniq, grado_edad):
    """Predictor lineal (en la escala centrada de y) para las filas `te`: alfa_i si el jugador estaba en el entrenamiento, 0 si no."""
    import m02_modelo_base as m02

    jug = d["jug_idx"][te]
    pos = np.searchsorted(jug_train_uniq, jug)
    pos = np.clip(pos, 0, len(jug_train_uniq) - 1)
    conocido = jug_train_uniq[pos] == jug
    alfa = np.append(p["alfa"], 0.0)  # el ultimo lugar es el efecto 0 de los jugadores nuevos
    d_te = {k: v[te] for k, v in d.items() if k != "df"}
    d_te["jug_idx"] = np.where(conocido, pos, len(p["alfa"]))
    P_edad = m02.potencias_edad(d_te["edad"], grado_edad)
    p2 = {**p, "alfa": alfa}
    return m02.predictor_lineal(p2, d_te, P_edad, False), conocido


def predicciones_bayes(d, meta, args):
    """Una fila por (anio de prueba, paso bayesiano, jugador-temporada). Devuelve (DataFrame, convergencia)."""
    import m02_modelo_base as m02
    import m03_contraste_h1 as m03

    temporada = d["df"]["season"].to_numpy()
    jugador = d["df"]["player_id"].to_numpy()
    y_log = d["y"] + meta["media_y"]
    previo = d["df"]["log_valor_previo"].to_numpy(dtype=float)
    rezago = d["df"]["rezago_previo"].to_numpy(dtype=float)
    tr = (temporada >= args.anio_inicio) & (temporada <= ULTIMO_ENTRENAMIENTO)
    uniq_tr = np.unique(d["jug_idx"][tr])
    bloques, convs = [], []
    for paso in ("b_paso1", "b_paso2", "b_paso3"):
        t0 = time.time()
        dm = modelo_del_paso(d, meta, paso)
        d_tr, meta_tr = m03.subconjunto(dm, meta, tr)
        p, conv = ajustar_bayes(d_tr, meta_tr, args, m02.SEMILLA + len(convs))
        aviso = "" if conv["rhat_max"] <= 1.01 and conv["divergencias"] == 0 else "  <-- revisar convergencia"
        print(f"  {paso}: {time.time() - t0:5.0f}s  R-hat max {conv['rhat_max']:.3f}  ESS min {conv['ess_bulk_min']:.0f}  "
              f"div {conv['divergencias']}{aviso}", flush=True)
        convs.append({"paso": paso, **conv, "n_entrenamiento": int(tr.sum())})
        for Y in ANIOS_PRUEBA:
            te = temporada == Y
            if te.sum() == 0:
                continue
            mu, conocido = predecir_con_medias(p, dm, te, uniq_tr, args.grado_edad)
            en_ref = (~np.isnan(previo[te])) & (rezago[te] == 1)
            bloques.append(pd.DataFrame({"anio_prueba": Y, "jugador": jugador[te], "y": y_log[te], "conocido": conocido,
                                         "en_ref": en_ref, "paso": paso, "pred": mu + meta["media_y"],
                                         "n_entrenamiento": int(tr.sum())}))
    return pd.concat(bloques, ignore_index=True), pd.DataFrame(convs)


def main():
    import config
    import e08_poblacion_por_capa as e08
    import m02_modelo_base as m02
    import nl00_muestra as nl00

    parser = argparse.ArgumentParser(description="f03: confirmacion final, entrenar <=2023 y predecir 2024 y 2025.")
    nl00.agregar_argumentos(parser)
    parser.add_argument("--todas-las-edades", action="store_true", dest="todas_las_edades")
    parser.add_argument("--anio-inicio", type=int, default=2013, dest="anio_inicio")
    parser.add_argument("--grado-edad", type=int, default=2, dest="grado_edad")
    parser.add_argument("--sin-bayes", action="store_true", dest="sin_bayes", help="Solo los pasos frecuentistas.")
    parser.add_argument("--rapido", action="store_true")
    parser.add_argument("--objetivo-aceptacion", type=float, default=0.95, dest="objetivo_aceptacion")
    parser.add_argument("--draws", type=int, default=None)
    parser.add_argument("--tune", type=int, default=None)
    parser.add_argument("--cadenas", type=int, default=None)
    parser.add_argument("--muestreador", choices=["pymc", "nutpie"], default="nutpie")
    parser.set_defaults(companieros_previo=True, solo_minutos_solidos=True, solo_datos_completos=True)
    args = parser.parse_args()

    if args.todas_las_edades:
        original = e08.cargar_dataset_modelado

        def _todas():
            x = original()
            x["es_poblacion_h1"] = x["edad"].notna()
            return x

        e08.cargar_dataset_modelado = _todas
        m02.EDAD_CENTRO, m02.EDAD_ESCALA = 25.0, 5.0
        print("Poblacion: todas las edades.")

    d, meta = nl00.cargar_muestra(args, verbose=False)
    if not meta.get("companieros_log", False):
        print("AVISO: companieros_valor_promedio CRUDA. Usar --companieros-log.")
    temporada = d["df"]["season"].to_numpy()
    for Y in ANIOS_PRUEBA:
        print(f"Temporada {Y}: {int((temporada == Y).sum())} filas de prueba.")
    if not np.isin(ANIOS_PRUEBA, np.unique(temporada)).all():
        raise SystemExit("La muestra no tiene filas de 2024 y/o 2025.")
    print(f"Entrenamiento: {args.anio_inicio}..{ULTIMO_ENTRENAMIENTO}, {int(((temporada >= args.anio_inicio) & (temporada <= ULTIMO_ENTRENAMIENTO)).sum())} filas.")

    partes = [f02.predecir_cortes(d, meta, list(ANIOS_PRUEBA), args.anio_inicio, con_valor_previo=True,
                                  ultimo_entrenamiento=ULTIMO_ENTRENAMIENTO)]
    conv = pd.DataFrame()
    if not args.sin_bayes:
        print("\nAjustando los modelos bayesianos (3 ajustes):")
        pb, conv = predicciones_bayes(d, meta, args)
        partes.append(pb)
    pred = f02.agregar_errores(pd.concat(partes, ignore_index=True))

    cortes, resumen, difs = f02.tabla_cortes(pred), f02.tabla_resumen(pred), f02.diferencias(pred)
    pd.set_option("display.width", 220)
    fmt = "{:,.3f}".format
    t = cortes[cortes["grupo"] == "todos"]
    for col in ("rmse", "rmse_recentrado", "sesgo"):
        print(f"\n=== {col} por anio de prueba (todos los jugadores) ===")
        print(t.pivot(index="anio_prueba", columns="paso", values=col).rename(columns=f02.NOMBRES).to_string(float_format=fmt))
    print("\n=== Agrupado 2024+2025 ===")
    print(resumen[["paso", "grupo", "n", "rmse", "rmse_recentrado", "mae", "r2", "sesgo"]].to_string(index=False, float_format=fmt))
    print("\n=== Diferencias de a pares (error cuadratico; positivo = el segundo paso mejora) ===")
    print(difs.to_string(index=False, float_format=fmt))
    if len(conv):
        print("\n=== Convergencia ===")
        print(conv.to_string(index=False, float_format=fmt))

    ruta = f02._ruta_reports(config, Path(__file__).stem)
    sufijo = ("_todas_edades" if args.todas_las_edades else "") + ("_comp_log" if meta.get("companieros_log", False) else "")
    cortes.to_csv(ruta / f"cortes{sufijo}.csv", index=False)
    resumen.to_csv(ruta / f"resumen{sufijo}.csv", index=False)
    difs.to_csv(ruta / f"diferencias{sufijo}.csv", index=False)
    pred.rename(columns={"jugador": "player_id"}).to_csv(ruta / f"predicciones{sufijo}.csv", index=False)
    if len(conv):
        conv.to_csv(ruta / f"convergencia{sufijo}.csv", index=False)
    print(f"\nListo. Tablas en {ruta}")


if __name__ == "__main__":
    main()
