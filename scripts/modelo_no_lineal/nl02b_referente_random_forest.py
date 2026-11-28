"""
nl02b (28/11/2026): segunda vara NO LINEAL -- random forest -- contra el modelo lineal bayesiano (y el boosting),
sobre las mismas filas, los mismos pliegues por jugador y las mismas variables que nl02.

POR QUE UNA SEGUNDA VARA: el boosting (nl02) y el random forest aprenden de manera distinta (el boosting corrige
errores en secuencia; el forest promedia muchos arboles independientes). Si los dos coinciden en cuanto mejoran al
lineal, la conclusion no depende del algoritmo elegido.

COMO SE HACE JUSTO (igual que nl02):
  * mismas filas y mismos pliegues (m03.asignar_pliegues, semilla 2026): todas las filas de un jugador van al
    mismo pliegue, asi que se predicen jugadores NUEVOS;
  * el forest NO ve a alfa_i ni al jugador;
  * mismas variables (nl02.construir_features): edad, posicion, temporada, contexto, rendimiento y atributos; con
    --medias-jugador, tambien los promedios por jugador (equivalente al Mundlak);
  * la posicion entra como 4 indicadores (el forest de scikit-learn no maneja categoricas);
  * los hiperparametros se eligen SOLO con los datos de entrenamiento de cada pliegue (CV interna agrupada por
    jugador).

IMPORTANTE: pasar las mismas opciones de muestra que a nl01 (--companieros-previo --solo-minutos-solidos
--solo-datos-completos); si las filas no coinciden, el script se detiene.

QUE SE REPORTA: RMSE, MAE y R2 en jugadores nuevos; diferencia de error cuadratico medio por jugador (regla de
2 SE) del forest contra el lineal y, si existen las predicciones de nl02 con la misma etiqueta, contra el boosting.

USO (modelo final):
    uv run scripts/modelo_no_lineal/nl02b_referente_random_forest.py --etiqueta lineal_final --medias-jugador --companieros-previo --solo-minutos-solidos --solo-datos-completos
    ... --rapido    # prueba de humo

Lee reports/nl01_predicciones_lineal/<etiqueta>_predicciones.csv (y, si existe, reports/nl02_referente_boosting/<etiqueta>_predicciones.csv).
SALIDAS (reports/nl02b_referente_random_forest/):
    <etiqueta>_predicciones.csv, <etiqueta>_metricas.csv, <etiqueta>_comparacion.csv, <etiqueta>_hiperparametros.csv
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
import nl02_referente_boosting as nl02  # noqa: E402  (reutiliza features, metricas y comparacion)

GRILLA = {
    "n_estimators": [300],
    "max_features": [0.33, 0.6],
    "min_samples_leaf": [5, 20, 50],
}
GRILLA_RAPIDA = {"n_estimators": [100], "max_features": [0.5], "min_samples_leaf": [20]}


# ---------------------------------------------------------------------------
# Piezas puras (se prueban con datos sinteticos)
# ---------------------------------------------------------------------------

def features_forest(X):
    """La posicion (codigo entero) pasa a indicadores; el resto de las columnas queda igual."""
    if "posicion" not in X.columns:
        return X.copy()
    pos = pd.get_dummies(X["posicion"].astype(int), prefix="pos").astype(float)
    return pd.concat([X.drop(columns=["posicion"]).reset_index(drop=True), pos.reset_index(drop=True)], axis=1)


def elegir_hiperparametros(X, y, grupos, grilla, k_interno=3, semilla=2026):
    """Mejor combinacion por RMSE con CV interna agrupada por jugador, SOLO con datos de entrenamiento."""
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.model_selection import GroupKFold

    mejor, mejor_rmse = None, np.inf
    for params in nl02.combinaciones(grilla):
        errores = []
        for tr, va in GroupKFold(n_splits=k_interno).split(X, y, grupos):
            m = RandomForestRegressor(random_state=semilla, n_jobs=-1, **params)
            m.fit(X.iloc[tr], y[tr])
            errores.append(((y[va] - m.predict(X.iloc[va])) ** 2).mean())
        rmse = float(np.sqrt(np.mean(errores)))
        if rmse < mejor_rmse:
            mejor, mejor_rmse = params, rmse
    return mejor, mejor_rmse


def predecir_por_pliegue(X, y, jug_idx, pliegue_fila, grilla, semilla=2026):
    """Random forest fuera de muestra: ajusta con los demas pliegues y predice el pliegue retenido."""
    from sklearn.ensemble import RandomForestRegressor

    pred = np.full(len(y), np.nan)
    filas = []
    for f in np.unique(pliegue_fila):
        te = pliegue_fila == f
        tr = ~te
        params, rmse_interno = elegir_hiperparametros(X[tr].reset_index(drop=True), y[tr], jug_idx[tr], grilla, semilla=semilla)
        m = RandomForestRegressor(random_state=semilla, n_jobs=-1, **params)
        m.fit(X[tr], y[tr])
        pred[te] = m.predict(X[te])
        filas.append({"pliegue": int(f), "rmse_interno": rmse_interno, **params})
        print(f"  pliegue {int(f) + 1}: RMSE interno {rmse_interno:.3f}, {params}")
    return pred, pd.DataFrame(filas)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main(argv=None):
    parser = argparse.ArgumentParser(description="nl02b: referente de random forest contra el modelo lineal.")
    parser.add_argument("--etiqueta", required=True, help="Etiqueta de nl01 (lee sus predicciones).")
    parser.add_argument("--medias-jugador", action="store_true", dest="medias_jugador",
                        help="Agrega promedios por jugador (usar solo si nl01 se corrio con --mundlak).")
    parser.add_argument("--excluir-variables", nargs="+", default=[], dest="excluir_variables",
                        help="Variables (o bloques ctx/rend/atr) que el forest NO usa.")
    parser.add_argument("--rapido", action="store_true", help="Grilla minima (prueba de humo).")
    nl00.agregar_argumentos(parser)
    args, desconocidos = parser.parse_known_args(argv)
    if desconocidos:
        raise SystemExit(f"Opciones no reconocidas: {desconocidos}. Revisar que el script este actualizado (ver --help).")

    import config

    ruta_nl01 = config.ruta_reports_script("nl01_predicciones_lineal") / f"{args.etiqueta}_predicciones.csv"
    if not ruta_nl01.exists():
        raise SystemExit(f"No existe {ruta_nl01}: correr primero nl01 con --etiqueta {args.etiqueta}.")
    ruta_nl02 = config.ruta_reports_script("nl02_referente_boosting") / f"{args.etiqueta}_predicciones.csv"
    ruta_reports = config.ruta_reports_script(Path(__file__).stem)

    d, meta = nl00.cargar_muestra(args, verbose=False)
    lin = pd.read_csv(ruta_nl01)
    df = d["df"].reset_index(drop=True)
    y = d["y"] + meta["media_y"]
    if len(lin) != len(y) or not np.allclose(lin["y_log"].to_numpy(), y) or not (lin["player_id"].to_numpy() == df["player_id"].to_numpy()).all():
        raise SystemExit("Las filas de nl01 no coinciden con la muestra actual (¿otras opciones de muestra, o cambio el dataset?). "
                         "Pasar las mismas opciones que a nl01, o volver a correrlo.")
    pliegue_fila = lin["pliegue"].to_numpy()

    X = features_forest(nl02.construir_features(d, meta, args.medias_jugador, args.excluir_variables))
    print(f"Variables del random forest: {X.shape[1]} (posicion como indicadores).")
    grilla = GRILLA_RAPIDA if args.rapido else GRILLA
    print(f"Grilla: {len(nl02.combinaciones(grilla))} combinaciones x CV interna de 3 pliegues, por cada uno de {len(np.unique(pliegue_fila))} pliegues.")
    pred_rf, hiper = predecir_por_pliegue(X, y, d["jug_idx"], pliegue_fila, grilla)

    modelos = {"lineal_bayesiano": lin["mu_lineal"].to_numpy(), "random_forest": pred_rf}
    if ruta_nl02.exists():
        bo = pd.read_csv(ruta_nl02)
        if len(bo) == len(y) and np.allclose(bo["y_log"].to_numpy(), y) and (bo["player_id"].to_numpy() == df["player_id"].to_numpy()).all():
            modelos["boosting"] = bo["mu_boosting"].to_numpy()
        else:
            print("AVISO: las predicciones de nl02 no coinciden con esta muestra; no se compara con el boosting.")
    else:
        print(f"Sin predicciones de nl02 con la etiqueta {args.etiqueta}: no se compara con el boosting.")

    filas = []
    for nombre, p in modelos.items():
        filas.append({"modelo": nombre, "pliegue": "todos", **nl02.metricas(y, p)})
        for f in np.unique(pliegue_fila):
            m = pliegue_fila == f
            filas.append({"modelo": nombre, "pliegue": int(f), **nl02.metricas(y[m], p[m])})
    tabla_met = pd.DataFrame(filas)
    rmse = {n: tabla_met.query("modelo == @n and pliegue == 'todos'")["rmse"].iloc[0] for n in modelos}

    comps = []
    for base in [n for n in modelos if n != "random_forest"]:
        c = nl02.comparar_error(y, modelos[base], pred_rf, d["jug_idx"])
        c.update({"base": base, "rmse_base": rmse[base], "rmse_random_forest": rmse["random_forest"],
                  "mejora_rmse_pct": 100 * (rmse[base] - rmse["random_forest"]) / rmse[base]})
        comps.append(c)
    comp = pd.DataFrame(comps)

    salida = {"fila": lin["fila"], "player_id": lin["player_id"], "season": lin["season"], "pliegue": pliegue_fila, "y_log": y}
    for n, p in modelos.items():
        salida["mu_" + ("lineal" if n == "lineal_bayesiano" else n)] = p
    pd.DataFrame(salida).to_csv(ruta_reports / f"{args.etiqueta}_predicciones.csv", index=False)
    tabla_met.to_csv(ruta_reports / f"{args.etiqueta}_metricas.csv", index=False)
    comp.to_csv(ruta_reports / f"{args.etiqueta}_comparacion.csv", index=False)
    hiper.to_csv(ruta_reports / f"{args.etiqueta}_hiperparametros.csv", index=False)

    print("\nJugadores nuevos, todos los pliegues (escala del log del valor):")
    with pd.option_context("display.width", 200, "display.float_format", "{:,.3f}".format):
        print(tabla_met[tabla_met["pliegue"] == "todos"].to_string(index=False))
        print("\nPor pliegue (RMSE):")
        print(tabla_met[tabla_met["pliegue"] != "todos"].pivot(index="pliegue", columns="modelo", values="rmse").to_string())
    for _, c in comp.iterrows():
        print(f"\nDiferencia de error cuadratico medio por jugador ({c['base']} - random forest): {c['delta_ecm']:+.4f} "
              f"(SE {c['se']:.4f}, {c['delta_sobre_se']:.1f} SE); el forest mejora al {100 * c['pct_jugadores_mejora_b']:.0f}% de los jugadores; "
              f"RMSE {c['rmse_base']:.3f} -> {c['rmse_random_forest']:.3f} ({c['mejora_rmse_pct']:+.1f}%).")
        print("Diferencia clara (|delta| > 2 SE)." if c["diferencia_clara"] else "Diferencia NO clara (|delta| <= 2 SE).")
    print(f"\nListo. Tablas en {ruta_reports}.")


if __name__ == "__main__":
    main()
