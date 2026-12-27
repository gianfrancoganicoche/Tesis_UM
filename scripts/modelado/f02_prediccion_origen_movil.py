"""
f02 (26/12/2026): validacion de ORIGEN MOVIL con ventana creciente (etapa F6, parte que DECIDE).

PREGUNTA: con lo que se sabia hasta la temporada T-1, ¿que tan bien se predice el valor de mercado (log) de la temporada T
usando lo observado en T (rendimiento y contexto de esa temporada)? Es prediccion con covariables conocidas.

CORTES: para cada temporada de prueba Y desde `--primer-origen`+1 (por defecto 2017, o sea entrenar 2013..2016, el origen
que sugiere f01) hasta `--ultimo-prueba` (por defecto 2023) se entrena con TODAS las temporadas desde `--anio-inicio` (2013)
hasta Y-1 (ventana creciente) y se predice Y. 2024 y 2025 NO se tocan: son la confirmacion final (f03). El script se
detiene si se piden como prueba (salvo --permitir-holdout, no recomendado).

PASOS (iguales a f01; ajuste lineal sin efecto de jugador ni de temporada, salvo el boosting):
  paso0: referencia = valor de la temporada anterior (`log_valor_previo`), solo filas con rezago 1.
  paso1: posicion + curva de edad por posicion.
  paso2: paso1 + rendimiento + atributos.
  paso3: paso2 + contexto.
  paso4: boosting con las mismas variables de paso3 (sin temporada como variable).
SENSIBILIDAD CON VALOR PREVIO (por defecto; --sin-valor-previo la saca): dos pasos extra que usan solo las filas con valor de
la temporada anterior (rezago 1), tanto para entrenar como para evaluar:
  paso3s: igual que paso3 pero entrenado solo con esas filas (para que la comparacion sea de las mismas filas).
  paso5:  paso3s + `log_valor_previo` como variable. Responde: ¿cuanto agrega el contexto/rendimiento cuando YA se conoce el
          valor anterior? Es una pregunta distinta a la de la tesis (que explica el valor sin usar su historia), por eso
          va como sensibilidad y no como paso principal.
Para que el paso 3 use el contexto en la forma correcta, correr con --companieros-log (ver m02.COMPANIEROS_LOG).

QUE SE REPORTA (todo en log del valor):
  * RMSE, MAE, R2 y sesgo por corte y agrupados (todos los cortes juntos). Se mira el error CRUDO y el RECENTRADO (a cada ano de
    prueba se le resta su sesgo medio): el nivel de precios de ese ano no lo puede conocer ningun modelo sin efecto de
    temporada, y el recentrado lo separa de la calidad de la prediccion por jugador.
  * Jugadores CONOCIDOS (con filas en el entrenamiento) y NUEVOS por separado.
  * Diferencias de a pares entre pasos consecutivos (1->2, 2->3, 3->4) en error cuadratico medio, con error estandar agrupado
    por jugador (los jugadores se repiten entre cortes). Positivo = el paso posterior mejora.
  * Cada modelo contra la referencia del valor previo, en el MISMO subconjunto (filas con rezago 1; grupo `subconjunto_ref`).
    Ojo: el paso 0 solo existe para ese subconjunto, asi que su fila `todos` no es comparable con las de los modelos.
  * Lo mismo SIN 2020 y 2021 (--anios-aparte), porque la pandemia distorsiona esos mercados.

NOTA: las variables ya vienen estandarizadas con toda la muestra (d09/m02); no es una fuga relevante para comparar pasos y
se acepta (igual que en f01). Los hiperparametros del boosting estan fijos (los de f01); si se quieren ajustar, hacerlo
solo con estos cortes y nunca con 2024-2025.

USO (desde la raiz del repo):
    uv run scripts/modelado/f02_prediccion_origen_movil.py --companieros-log
    (opcional) --todas-las-edades   --primer-origen 2016   --ultimo-prueba 2023   --anios-aparte 2020 2021

SALIDAS (reports/f02_prediccion_origen_movil/, con sufijo _todas_edades y/o _comp_log segun las opciones):
    cortes.csv (metricas por ano, paso y grupo), resumen.csv (agrupado), diferencias.csv (de a pares),
    predicciones.csv (una fila por jugador-temporada y paso, para graficos y f03), errores_por_anio.png
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

_RAIZ_SCRIPTS = Path(__file__).resolve().parents[1]  # scripts/
for _carpeta in ("config", "dataset", "eda", "diagnosticos", "modelado", "modelo_no_lineal"):
    sys.path.insert(0, str(_RAIZ_SCRIPTS / _carpeta))

PASOS_MODELO = ("paso1", "paso2", "paso3", "paso4")
PASOS_EXTRA = ("paso3s", "paso5")  # sensibilidad con valor previo (solo filas con valor de la temporada anterior)
PASOS_BAYES = ("b_paso1", "b_paso2", "b_paso3")  # los agrega f03 (modelo bayesiano jerarquico, confirmacion final)
PASOS = ("paso0",) + PASOS_MODELO
ORDEN_PASOS = PASOS + PASOS_EXTRA + PASOS_BAYES
NOMBRES = {"paso0": "valor previo", "paso1": "edad + posicion", "paso2": "+ rendimiento",
           "paso3": "+ contexto", "paso4": "boosting", "paso3s": "paso3 (mismas filas)",
           "paso5": "paso3 + valor previo", "b_paso1": "bayes: edad + posicion",
           "b_paso2": "bayes: + rendimiento", "b_paso3": "bayes: + contexto"}


# ---------------------------------------------------------------------------
# Predicciones por corte
# ---------------------------------------------------------------------------

def predecir_cortes(d, meta, anios_prueba, anio_inicio, con_valor_previo=True, ultimo_entrenamiento=None):
    """`ultimo_entrenamiento`: si se da, todos los cortes entrenan hasta ese ano (f03: 2023 para predecir 2024 y 2025);
    si no, ventana creciente hasta Y-1."""
    """Una fila por (anio de prueba, paso, jugador-temporada) con y, prediccion y marcas. y y pred en log del valor."""
    import f01_curva_aprendizaje as f01

    temporada = d["df"]["season"].to_numpy()
    jugador = d["df"]["player_id"].to_numpy()
    y_log = d["y"] + meta["media_y"]
    previo = d["df"]["log_valor_previo"].to_numpy(dtype=float)
    rezago = d["df"]["rezago_previo"].to_numpy(dtype=float)
    mats = f01.matriz_pasos(d, meta)

    bloques = []
    for Y in anios_prueba:
        tr = (temporada >= anio_inicio) & (temporada <= (Y - 1 if ultimo_entrenamiento is None else ultimo_entrenamiento))
        te = temporada == Y
        if tr.sum() < 50 or te.sum() == 0:
            continue
        conocido = np.isin(jugador[te], jugador[tr])
        en_ref = (~np.isnan(previo[te])) & (rezago[te] == 1)
        base = {"anio_prueba": Y, "jugador": jugador[te], "y": y_log[te], "conocido": conocido, "en_ref": en_ref}
        for paso in PASOS_MODELO:
            pred = f01.ajustar_predecir(mats[paso][tr], d["y"][tr], mats[paso][te], boosting=(paso == "paso4")) + meta["media_y"]
            bloques.append(pd.DataFrame({**base, "paso": paso, "pred": pred, "n_entrenamiento": int(tr.sum())}))
        ref = pd.DataFrame({**base, "paso": "paso0", "pred": np.where(en_ref, previo[te], np.nan),
                            "n_entrenamiento": int(tr.sum())})
        bloques.append(ref[ref["en_ref"]])
        if con_valor_previo:
            tr_s = tr & ~np.isnan(previo) & (rezago == 1)
            if tr_s.sum() >= 50 and en_ref.any():
                te_idx = np.where(te)[0][en_ref]
                prev_tr = previo[tr_s]
                centro = float(prev_tr.mean())
                X3_tr, X3_te = mats["paso3"][tr_s], mats["paso3"][te_idx]
                X5_tr = np.column_stack([X3_tr, previo[tr_s] - centro])
                X5_te = np.column_stack([X3_te, previo[te_idx] - centro])
                base_s = {k: (v[en_ref] if hasattr(v, "__len__") and not isinstance(v, str) else v) for k, v in base.items()}
                for paso, (Xa, Xb) in (("paso3s", (X3_tr, X3_te)), ("paso5", (X5_tr, X5_te))):
                    pr = f01.ajustar_predecir(Xa, d["y"][tr_s], Xb) + meta["media_y"]
                    bloques.append(pd.DataFrame({**base_s, "paso": paso, "pred": pr, "n_entrenamiento": int(tr_s.sum())}))
    return pd.concat(bloques, ignore_index=True)


# ---------------------------------------------------------------------------
# Metricas
# ---------------------------------------------------------------------------

def agregar_errores(pred):
    """Agrega err (crudo) y err_rec (recentrado: se resta el sesgo medio de cada anio de prueba y paso)."""
    pred = pred.copy()
    pred["err"] = pred["y"] - pred["pred"]
    pred["err_rec"] = pred["err"] - pred.groupby(["anio_prueba", "paso"])["err"].transform("mean")
    return pred


def metricas(sel):
    """Metricas de un grupo de filas (todas de un mismo paso). Devuelve un dict."""
    if len(sel) == 0:
        return {}
    e, er = sel["err"].to_numpy(), sel["err_rec"].to_numpy()
    sst = ((sel["y"] - sel.groupby("anio_prueba")["y"].transform("mean")) ** 2).sum()
    return {"n": int(len(sel)), "rmse": float(np.sqrt((e ** 2).mean())), "rmse_recentrado": float(np.sqrt((er ** 2).mean())),
            "mae": float(np.abs(e).mean()), "mae_recentrado": float(np.abs(er).mean()),
            "r2": float(1 - (e ** 2).sum() / sst) if sst > 0 else np.nan, "sesgo": float(e.mean())}


def tabla_cortes(pred):
    """Metricas por (anio de prueba, paso, grupo)."""
    filas = []
    grupos = {"todos": lambda s: s, "conocidos": lambda s: s[s["conocido"]], "nuevos": lambda s: s[~s["conocido"]],
              "subconjunto_ref": lambda s: s[s["en_ref"]]}
    for (Y, paso), s in pred.groupby(["anio_prueba", "paso"]):
        for g, f in grupos.items():
            m = metricas(f(s))
            if m:
                filas.append({"anio_prueba": Y, "paso": paso, "grupo": g, "n_entrenamiento": int(s["n_entrenamiento"].iloc[0]), **m})
    return pd.DataFrame(filas)


def tabla_resumen(pred, anios_excluir=()):
    """Agrupado sobre todos los cortes: pooled y, ademas, media de los RMSE por corte con su desvio entre cortes."""
    p = pred[~pred["anio_prueba"].isin(anios_excluir)]
    filas = []
    grupos = {"todos": lambda s: s, "conocidos": lambda s: s[s["conocido"]], "nuevos": lambda s: s[~s["conocido"]],
              "subconjunto_ref": lambda s: s[s["en_ref"]]}
    for paso in [x for x in ORDEN_PASOS if x in set(p["paso"])]:
        s = p[p["paso"] == paso]
        for g, f in grupos.items():
            sg = f(s)
            m = metricas(sg)
            if not m:
                continue
            por_anio = sg.groupby("anio_prueba").apply(lambda x: np.sqrt((x["err"] ** 2).mean()))
            por_anio_rec = sg.groupby("anio_prueba").apply(lambda x: np.sqrt((x["err_rec"] ** 2).mean()))
            k = len(por_anio)
            filas.append({"paso": paso, "grupo": g, "cortes": k, **m,
                          "rmse_media_cortes": float(por_anio.mean()),
                          "rmse_ee_cortes": float(por_anio.std(ddof=1) / np.sqrt(k)) if k > 1 else np.nan,
                          "rmse_rec_media_cortes": float(por_anio_rec.mean()),
                          "rmse_rec_ee_cortes": float(por_anio_rec.std(ddof=1) / np.sqrt(k)) if k > 1 else np.nan})
    return pd.DataFrame(filas)


def _se_agrupado(valores, grupos):
    import f01_curva_aprendizaje as f01
    return f01.se_agrupado(valores, grupos)


def diferencias(pred, anios_excluir=()):
    """Diferencia de a pares en error cuadratico entre dos pasos (positivo = el segundo mejora), error estandar por jugador."""
    p = pred[~pred["anio_prueba"].isin(anios_excluir)]
    ancho = p.pivot_table(index=["anio_prueba", "jugador"], columns="paso", values=["err", "err_rec"], aggfunc="first")
    filas = []
    pares = [("paso1", "paso2", "todas"), ("paso2", "paso3", "todas"), ("paso3", "paso4", "todas"),
             ("paso0", "paso3", "ref"), ("paso0", "paso4", "ref"),
             ("paso0", "paso5", "ref"), ("paso3s", "paso5", "ref"),
             ("b_paso1", "b_paso2", "todas"), ("b_paso2", "b_paso3", "todas"), ("paso3", "b_paso3", "todas"),
             ("paso0", "b_paso3", "ref"), ("paso4", "b_paso3", "todas")]
    for a, b, sub in pares:
        for nivel, col in (("crudo", "err"), ("recentrado", "err_rec")):
            if (col, a) not in ancho or (col, b) not in ancho:
                continue
            ea, eb = ancho[(col, a)], ancho[(col, b)]
            ok = ea.notna() & eb.notna()
            if sub == "ref":
                # recentrar ambos con el sesgo del mismo subconjunto (filas con rezago 1)
                ea2, eb2 = ea[ok], eb[ok]
                if col == "err_rec":
                    ea2 = ea2 - ea2.groupby(level="anio_prueba").transform("mean")
                    eb2 = eb2 - eb2.groupby(level="anio_prueba").transform("mean")
                dif = (ea2 ** 2 - eb2 ** 2)
            else:
                dif = (ea[ok] ** 2 - eb[ok] ** 2)
            if len(dif) == 0:
                continue
            jug = dif.index.get_level_values("jugador").to_numpy()
            media, se = _se_agrupado(dif.to_numpy(), jug)
            filas.append({"comparacion": f"{a} -> {b}", "nivel": nivel, "filas": int(len(dif)),
                          "mejora_mse": media, "ee": se, "mejora_sobre_ee": media / se if se > 0 else np.nan,
                          "nota": "subconjunto con rezago 1" if sub == "ref" else ""})
    return pd.DataFrame(filas)


# ---------------------------------------------------------------------------
# Principal
# ---------------------------------------------------------------------------

def main():
    import config
    import e08_poblacion_por_capa as e08
    import m02_modelo_base as m02
    import nl00_muestra as nl00

    parser = argparse.ArgumentParser(description="f02: validacion de origen movil con ventana creciente.")
    nl00.agregar_argumentos(parser)
    parser.add_argument("--todas-las-edades", action="store_true", dest="todas_las_edades",
                        help="Poblacion de todas las edades en lugar de sub-23 (recentra la curva de edad en 25, escala 5).")
    parser.add_argument("--primer-origen", type=int, default=2016, dest="primer_origen",
                        help="Ultimo ano de entrenamiento del primer corte (por defecto 2016, el que sugiere f01); se predice el siguiente.")
    parser.add_argument("--ultimo-prueba", type=int, default=2023, dest="ultimo_prueba")
    parser.add_argument("--anio-inicio", type=int, default=2013, dest="anio_inicio")
    parser.add_argument("--anios-aparte", type=int, nargs="+", default=[2020, 2021], dest="anios_aparte",
                        help="Anios que se reportan ademas excluidos (pandemia). Pasar --anios-aparte sin valores para no hacerlo.")
    parser.add_argument("--sin-valor-previo", action="store_true", dest="sin_valor_previo",
                        help="No corre la sensibilidad con valor previo (paso3s y paso5).")
    parser.add_argument("--permitir-holdout", action="store_true", dest="permitir_holdout")
    parser.set_defaults(companieros_previo=True, solo_minutos_solidos=True, solo_datos_completos=True)
    args = parser.parse_args()

    if not args.permitir_holdout and args.ultimo_prueba >= 2024:
        raise SystemExit("2024 y 2025 son la confirmacion final (f03) y no se usan para decidir. "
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
    if not meta.get("companieros_log", False):
        print("AVISO: corriendo con companieros_valor_promedio CRUDA. El paso 3 queda mal especificado; "
              "usar --companieros-log (ver m02.COMPANIEROS_LOG).")

    anios = list(range(args.primer_origen + 1, args.ultimo_prueba + 1))
    print(f"\nMuestra: {len(d['y'])} filas, {meta['n_jugadores']} jugadores. Cortes: entrenar {args.anio_inicio}..Y-1, "
          f"predecir Y = {anios[0]}..{anios[-1]} ({len(anios)} cortes).")

    pred = agregar_errores(predecir_cortes(d, meta, anios, args.anio_inicio, con_valor_previo=not args.sin_valor_previo))
    cortes = tabla_cortes(pred)
    resumen = tabla_resumen(pred)
    difs = diferencias(pred)

    pd.set_option("display.width", 220)
    fmt = "{:,.3f}".format
    print("\n=== RMSE por corte (todos los jugadores; crudo / recentrado) ===")
    t = cortes[cortes["grupo"] == "todos"]
    for col in ("rmse", "rmse_recentrado"):
        print(f"\n[{col}]")
        print(t.pivot(index="anio_prueba", columns="paso", values=col).rename(columns=NOMBRES).to_string(float_format=fmt))
    print("\n[sesgo medio por corte (positivo = el modelo subestima el valor)]")
    print(t.pivot(index="anio_prueba", columns="paso", values="sesgo").rename(columns=NOMBRES).to_string(float_format=fmt))

    def mostrar(res, titulo):
        print(f"\n=== {titulo} ===")
        v = res[["paso", "grupo", "n", "rmse", "rmse_recentrado", "mae", "r2", "sesgo", "rmse_media_cortes", "rmse_ee_cortes"]]
        print(v.to_string(index=False, float_format=fmt))

    mostrar(resumen, "Agrupado, todos los cortes")
    print("\n=== Diferencias de a pares (error cuadratico; positivo = el segundo paso mejora) ===")
    print(difs.to_string(index=False, float_format=fmt))

    aparte = [a for a in args.anios_aparte if a in anios]
    resumen_sin, difs_sin = None, None
    if aparte:
        resumen_sin = tabla_resumen(pred, anios_excluir=aparte)
        difs_sin = diferencias(pred, anios_excluir=aparte)
        mostrar(resumen_sin, f"Agrupado SIN {', '.join(map(str, aparte))}")
        print(f"\n=== Diferencias de a pares SIN {', '.join(map(str, aparte))} ===")
        print(difs_sin.to_string(index=False, float_format=fmt))

    ruta = _ruta_reports(config, Path(__file__).stem)
    sufijo = ("_todas_edades" if args.todas_las_edades else "") + ("_comp_log" if meta.get("companieros_log", False) else "")
    cortes.to_csv(ruta / f"cortes{sufijo}.csv", index=False)
    resumen.assign(excluyendo="").to_csv(ruta / f"resumen{sufijo}.csv", index=False)
    difs.assign(excluyendo="").to_csv(ruta / f"diferencias{sufijo}.csv", index=False)
    if resumen_sin is not None:
        resumen_sin.assign(excluyendo=",".join(map(str, aparte))).to_csv(ruta / f"resumen_sin_aparte{sufijo}.csv", index=False)
        difs_sin.assign(excluyendo=",".join(map(str, aparte))).to_csv(ruta / f"diferencias_sin_aparte{sufijo}.csv", index=False)
    pred.rename(columns={"jugador": "player_id"}).to_csv(ruta / f"predicciones{sufijo}.csv", index=False)
    _grafico(cortes, ruta / f"errores_por_anio{sufijo}.png")
    print(f"\nListo. Tablas en {ruta}")


def _ruta_reports(config, nombre):
    if hasattr(config, "ruta_reports_script"):
        return config.ruta_reports_script(nombre)
    ruta = Path(config.RUTA_REPORTS) / nombre
    ruta.mkdir(parents=True, exist_ok=True)
    return ruta


def _grafico(cortes, destino):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        try:
            import estilo_graficos
            estilo_graficos.aplicar_estilo()
        except Exception:
            pass
        t = cortes[cortes["grupo"] == "todos"]
        fig, ejes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
        for ax, col, titulo in ((ejes[0], "rmse", "Error crudo"), (ejes[1], "rmse_recentrado", "Error recentrado por ano")):
            for paso in PASOS + ("paso5",):
                s = t[t["paso"] == paso].sort_values("anio_prueba")
                if len(s):
                    ax.plot(s["anio_prueba"], s[col], marker="o", linestyle=":" if paso in ("paso0", "paso5") else "-", label=NOMBRES[paso])
            ax.set_title(titulo)
            ax.set_xlabel("Temporada de prueba")
        ejes[0].set_ylabel("RMSE (log del valor)")
        ejes[1].legend()
        fig.tight_layout()
        fig.savefig(destino, dpi=150)
        plt.close(fig)
    except Exception as exc:  # el grafico es accesorio
        print(f"(No se pudo guardar el grafico: {exc})")


if __name__ == "__main__":
    main()
