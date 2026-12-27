"""
f01 (26/12/2026): curva de aprendizaje para elegir el PRIMER ORIGEN de la validacion de origen movil (etapa F6).

PREGUNTA: ¿cuantas temporadas de entrenamiento hacen falta para predecir bien la temporada siguiente? El primer
origen de los cortes moviles (f02) es el ultimo ano de entrenamiento a partir del cual agregar mas temporadas ya
no mejora la prediccion de forma apreciable.

NIVEL DE PRECIOS: los modelos no tienen efecto de temporada, asi que el nivel medio de cada ano de prueba (que sube con la
inflacion del mercado) entra como sesgo, y ese sesgo crece cuanto mas lejos esta el promedio de la ventana. Eso hace que
el error crudo EMPEORE al sumar temporadas viejas aunque haya mas datos. Por eso el criterio se aplica por defecto sobre el
error recentrado (se le resta a cada ano de prueba su sesgo medio); el crudo se reporta al lado (--nivel crudo).

COMO SE MIDE: para cada temporada de prueba Y (por defecto 2019 a 2023) se entrena con las `m` temporadas
inmediatamente anteriores (Y-m ... Y-1), con m = 1, 2, ..., y se predice Y. Como la prueba es la misma para todos
los m, la comparacion entre m y m+1 es de a pares (mismas filas). Las ventanas terminan siempre en Y-1, asi que
lo unico que cambia entre m es cuantas temporadas hay, no que tan recientes son.

MODELOS (ajuste lineal por minimos cuadrados, sin efecto de jugador ni de temporada: predicen a cualquier jugador
con lo observado en la temporada de prueba):
  paso1: posicion + curva de edad por posicion (grado 2)
  paso2: paso1 + rendimiento + atributos
  paso3: paso2 + contexto
  paso4: boosting (HistGradientBoosting, hiperparametros fijos moderados) con las mismas variables de paso3 y la
         posicion como categorica; sin temporada como variable (un arbol no extrapola el nivel de precios).
El primer origen sugerido es el MAYOR de los m de los cuatro pasos, porque todos se comparan sobre los mismos cortes
(el boosting suele necesitar mas datos que el lineal).

CRITERIO (por paso): el menor m tal que agregar una temporada mas mejora el error cuadratico en menos de 1 error estandar
(diferencia de a pares, agrupada por jugador). Con ese m, el primer origen es 2012 + m (se entrena con 2013..2012+m).
Es una guia, no una regla: se mira tambien la curva.

REFERENCIA: el valor de la temporada anterior (`log_valor_previo`, solo filas con ese dato) como prediccion directa.
Se reporta el error del modelo sobre ese mismo subconjunto para que sean comparables.

SALVAGUARDA: 2024 y 2025 son la confirmacion final (f03) y no se usan para decidir nada. El script se detiene si
se piden como temporada de prueba (a menos que se pase --permitir-holdout, no recomendado).

NOTA: las variables ya vienen estandarizadas con toda la muestra (d09/m02); eso no es una fuga relevante para una
curva de aprendizaje y se acepta.

USO (desde la raiz del repo):
    uv run scripts/modelado/f01_curva_aprendizaje.py --companieros-previo --solo-minutos-solidos --solo-datos-completos
    (opcional) --todas-las-edades   --anios-prueba 2019 2020 2021 2022 2023   --modelo-criterio paso2

SALIDAS (reports/f01_curva_aprendizaje/): curva_por_anio.csv, curva_agregada.csv, curva_aprendizaje.png
(con sufijo _todas_edades y/o _comp_log segun las opciones; --companieros-log viene de nl00).
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

_RAIZ_SCRIPTS = Path(__file__).resolve().parents[1]  # scripts/
for _carpeta in ("config", "dataset", "eda", "diagnosticos", "modelado", "modelo_no_lineal"):
    sys.path.insert(0, str(_RAIZ_SCRIPTS / _carpeta))

PASOS = ("paso1", "paso2", "paso3", "paso4")
ANIO_INICIO = 2013
GRADO_EDAD = 2


# ---------------------------------------------------------------------------
# Piezas puras
# ---------------------------------------------------------------------------

def matriz_pasos(d, meta, grado_edad=GRADO_EDAD):
    """Matrices de disenio (sin efectos de jugador ni de temporada) para paso1, paso2 y paso3."""
    import m02_modelo_base as m02

    n_pos = len(meta["posiciones"])
    pos = np.eye(n_pos)[d["pos_idx"]]
    P = m02.potencias_edad(d["edad"], grado_edad)
    base = np.column_stack([pos] + [pos * P[:, [g]] for g in range(grado_edad)])
    paso1 = base
    paso2 = np.column_stack([base, d["X_rend"], d["X_atr"]])
    paso3 = np.column_stack([paso2, d["X_ctx"]])
    paso4 = np.column_stack([d["edad"], d["pos_idx"], d["X_rend"], d["X_atr"], d["X_ctx"]])  # posicion = columna 1
    return {"paso1": paso1, "paso2": paso2, "paso3": paso3, "paso4": paso4}


def ajustar_predecir(X_tr, y_tr, X_te, boosting=False):
    if boosting:
        from sklearn.ensemble import HistGradientBoostingRegressor

        categorica = [False, True] + [False] * (X_tr.shape[1] - 2)
        m = HistGradientBoostingRegressor(learning_rate=0.05, max_iter=300, max_leaf_nodes=8, min_samples_leaf=50,
                                          l2_regularization=1.0, categorical_features=categorica,
                                          early_stopping=False, random_state=2026)
        return m.fit(X_tr, y_tr).predict(X_te)
    beta = np.linalg.lstsq(X_tr, y_tr, rcond=None)[0]
    return X_te @ beta


def se_agrupado(valores, grupos):
    """Media de `valores` y su error estandar agrupando por `grupos` (jugador)."""
    valores = np.asarray(valores, dtype=float)
    _, inv = np.unique(grupos, return_inverse=True)
    n = len(valores)
    media = valores.mean()
    suma = np.bincount(inv, weights=valores - media)
    return float(media), float(np.sqrt((suma ** 2).sum()) / n)


# ---------------------------------------------------------------------------
# Principal
# ---------------------------------------------------------------------------

def construir_curva(d, meta, anios_prueba, ventanas_max=None):
    """Devuelve (filas por anio y m, errores cuadraticos por fila para cada paso, m y anio de prueba)."""
    temporada = d["df"]["season"].to_numpy()
    jugador = d["df"]["player_id"].to_numpy()
    y = d["y"]
    media_y = meta["media_y"]
    y_log = y + media_y  # nivel (log del valor) para comparar con log_valor_previo
    previo = d["df"]["log_valor_previo"].to_numpy(dtype=float)
    rezago = d["df"]["rezago_previo"].to_numpy(dtype=float)
    mats = matriz_pasos(d, meta)

    filas, registros = [], []
    for Y in anios_prueba:
        te = temporada == Y
        m_max = Y - ANIO_INICIO
        if ventanas_max:
            m_max = min(m_max, ventanas_max)
        for m in range(1, m_max + 1):
            tr = (temporada >= Y - m) & (temporada <= Y - 1)
            if tr.sum() < 50 or te.sum() == 0:
                continue
            conocidos = np.isin(jugador[te], jugador[tr])
            sub = te & ~np.isnan(previo) & (rezago == 1)
            fila_sub = np.where(sub[te])[0]
            for paso in PASOS:
                pred = ajustar_predecir(mats[paso][tr], y[tr], mats[paso][te], boosting=(paso == "paso4"))
                err = y[te] - pred
                sesgo = float(err.mean())
                fila = {"anio_prueba": Y, "m": m, "paso": paso, "n_entrenamiento": int(tr.sum()),
                        "n_prueba": int(te.sum()), "pct_jugadores_conocidos": float(conocidos.mean()),
                        "rmse": float(np.sqrt((err ** 2).mean())), "sesgo": sesgo,
                        "rmse_recentrado": float(np.sqrt(((err - sesgo) ** 2).mean()))}
                if conocidos.any():
                    fila["rmse_conocidos"] = float(np.sqrt((err[conocidos] ** 2).mean()))
                if (~conocidos).any():
                    fila["rmse_nuevos"] = float(np.sqrt((err[~conocidos] ** 2).mean()))
                if len(fila_sub):
                    err_prev = y_log[te][fila_sub] - previo[te][fila_sub]
                    fila["n_subset_valor_previo"] = int(len(fila_sub))
                    fila["rmse_modelo_subset"] = float(np.sqrt((err[fila_sub] ** 2).mean()))
                    fila["rmse_valor_previo_subset"] = float(np.sqrt((err_prev ** 2).mean()))
                filas.append(fila)
                registros.append({"anio_prueba": Y, "m": m, "paso": paso,
                                  "jugador": jugador[te], "err2": err ** 2,
                                  "err2_rec": (err - sesgo) ** 2})
    return pd.DataFrame(filas), registros


def agregar(registros, paso, m_comunes, clave="err2"):
    """Por m: RMSE agrupado y, de m a m+1, mejora media del error cuadratico con su error estandar."""
    por_m = {}
    for r in registros:
        if r["paso"] != paso or r["m"] > max(m_comunes):
            continue
        por_m.setdefault(r["m"], {})[r["anio_prueba"]] = r
    filas = []
    for m in m_comunes:
        anios = sorted(por_m.get(m, {}))
        if not anios:
            continue
        e2 = np.concatenate([por_m[m][a][clave] for a in anios])
        fila = {"m": m, "paso": paso, "n_filas_prueba": len(e2), "rmse_agrupado": float(np.sqrt(e2.mean()))}
        if m + 1 in por_m and all(a in por_m[m + 1] for a in anios):
            e2n = np.concatenate([por_m[m + 1][a][clave] for a in anios])
            jug = np.concatenate([por_m[m][a]["jugador"] for a in anios])
            mejora, se = se_agrupado(e2 - e2n, jug)
            fila.update({"mejora_al_sumar_una_temporada": mejora, "se_mejora": se,
                         "mejora_sobre_se": mejora / se if se > 0 else np.nan})
        filas.append(fila)
    return pd.DataFrame(filas)


def elegir_m(agr, umbral_se=1.0):
    """Menor m tal que sumar una temporada mejora menos de `umbral_se` errores estandar."""
    cand = agr.dropna(subset=["mejora_sobre_se"])
    for _, r in cand.iterrows():
        if r["mejora_sobre_se"] < umbral_se:
            return int(r["m"])
    return None


def main():
    import config
    import e08_poblacion_por_capa as e08
    import m02_modelo_base as m02
    import nl00_muestra as nl00

    parser = argparse.ArgumentParser(description="f01: curva de aprendizaje para elegir el primer origen de f02.")
    nl00.agregar_argumentos(parser)
    parser.add_argument("--todas-las-edades", action="store_true", dest="todas_las_edades",
                        help="Poblacion de todas las edades en lugar de sub-23 (recentra la curva de edad en 25, escala 5).")
    parser.add_argument("--anios-prueba", type=int, nargs="+", default=[2019, 2020, 2021, 2022, 2023], dest="anios_prueba")
    parser.add_argument("--nivel", choices=["recentrado", "crudo"], default="recentrado",
                        help="recentrado (por defecto): a cada temporada de prueba se le resta su sesgo medio, para que el nivel "
                             "de precios de ese ano (que ninguna ventana puede conocer) no tape el efecto de tener mas datos. "
                             "crudo: error sin corregir.")
    parser.add_argument("--umbral-se", type=float, default=1.0, dest="umbral_se")
    parser.add_argument("--permitir-holdout", action="store_true", dest="permitir_holdout")
    parser.set_defaults(companieros_previo=True, solo_minutos_solidos=True, solo_datos_completos=True)
    args = parser.parse_args()

    if not args.permitir_holdout and any(a >= 2024 for a in args.anios_prueba):
        raise SystemExit("2024 y 2025 son la confirmacion final y no se usan para elegir el origen. "
                         "Si de verdad hace falta, pasar --permitir-holdout.")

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
    faltan = [c for c in ("player_id", "season", "log_valor_previo", "rezago_previo") if c not in d["df"].columns]
    if faltan:
        raise SystemExit(f"Faltan columnas en la muestra: {faltan}")

    anios = sorted(args.anios_prueba)
    tabla, registros = construir_curva(d, meta, anios)
    m_comunes = list(range(1, min(anios) - ANIO_INICIO + 1))

    print(f"\nMuestra: {len(d['y'])} filas, {meta['n_jugadores']} jugadores. Temporadas de prueba: {anios}.")
    print(f"Ventanas comparables: m = {m_comunes[0]} a {m_comunes[-1]} temporadas.\n")

    agregadas = []
    for paso in PASOS:
        agr = agregar(registros, paso, m_comunes, "err2_rec" if args.nivel == "recentrado" else "err2")
        agregadas.append(agr)
        print(f"--- {paso} ---")
        with pd.option_context("display.width", 200, "display.float_format", "{:,.4f}".format):
            print(agr.drop(columns=["paso"]).to_string(index=False))
        print()
    agr_todas = pd.concat(agregadas, ignore_index=True)

    ref = tabla[tabla["paso"] == "paso3"].dropna(subset=["rmse_valor_previo_subset"])
    if len(ref):
        ult = ref.sort_values("m").groupby("anio_prueba").tail(1)
        print(f"Referencia (valor de la temporada anterior) contra paso3 con la ventana mas larga, "
              f"solo filas con rezago 1:")
        with pd.option_context("display.width", 200, "display.float_format", "{:,.3f}".format):
            print(ult[["anio_prueba", "m", "n_subset_valor_previo", "rmse_modelo_subset", "rmse_valor_previo_subset"]]
                  .to_string(index=False))
        print()

    m_pasos = {paso: elegir_m(agr_todas[agr_todas["paso"] == paso], args.umbral_se) for paso in PASOS}
    for paso, mp in m_pasos.items():
        txt = "ninguna ventana cumple" if mp is None else f"m = {mp} (entrenar con {ANIO_INICIO}..{2012 + mp})"
        print(f"  {paso}: {txt}")
    if any(mp is None for mp in m_pasos.values()):
        m_star = None
        print(f"\nAlgun paso sigue mejorando al agregar temporadas hasta m = {m_comunes[-1]}: no hay un origen temprano que "
              f"sirva a los cuatro. Mirar la curva y, si hace falta, usar mas temporadas de prueba tardias.")
    else:
        m_star = max(m_pasos.values())
        print(f"\n=> Primer origen sugerido: entrenar con {ANIO_INICIO}..{2012 + m_star} y predecir {2013 + m_star} "
              f"(m = {m_star}, el mayor de los cuatro pasos; criterio: sumar una temporada mejora menos de {args.umbral_se:g} EE).")

    ruta = _ruta_reports(config, Path(__file__).stem)
    # Sufijo para no pisar las salidas de otras variantes (todas las edades / companieros en log).
    sufijo = ("_todas_edades" if args.todas_las_edades else "") + ("_comp_log" if getattr(args, "companieros_log", False) else "")
    tabla.to_csv(ruta / f"curva_por_anio{sufijo}.csv", index=False)
    agr_todas.to_csv(ruta / f"curva_agregada{sufijo}.csv", index=False)
    _grafico(agr_todas, ruta / f"curva_aprendizaje{sufijo}.png", m_star)
    print(f"\nListo. Tablas en {ruta}")


def _ruta_reports(config, nombre):
    if hasattr(config, "ruta_reports_script"):
        return config.ruta_reports_script(nombre)
    ruta = Path(config.RUTA_REPORTS) / nombre
    ruta.mkdir(parents=True, exist_ok=True)
    return ruta


def _grafico(agr, destino, m_star):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        try:
            import estilo_graficos
            estilo_graficos.aplicar_estilo()
        except Exception:
            pass
        fig, ax = plt.subplots(figsize=(7, 4))
        for paso in PASOS:
            s = agr[agr["paso"] == paso]
            ax.plot(s["m"], s["rmse_agrupado"], marker="o", label=paso)
        if m_star:
            ax.axvline(m_star, color="gray", linestyle="--", linewidth=1)
        ax.set_xlabel("Temporadas de entrenamiento (m)")
        ax.set_ylabel("RMSE en la temporada siguiente (log del valor)")
        ax.legend()
        fig.tight_layout()
        fig.savefig(destino, dpi=150)
        plt.close(fig)
    except Exception as exc:  # el grafico es accesorio
        print(f"(No se pudo guardar el grafico: {exc})")


if __name__ == "__main__":
    main()
