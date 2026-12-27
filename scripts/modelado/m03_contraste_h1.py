"""
m03 (01/11/2026): contraste de H1 con validacion cruzada AGRUPADA POR JUGADOR.

H1: el contexto de equipo y liga explica valor de mercado de los sub-23 mas alla de
la curva de edad (y del resto de las covariables). Se contrasta comparando, con las
mismas filas y los mismos pliegues, el modelo completo de m02 contra el mismo
modelo SIN el bloque de contexto (4 variables):

    delta_ELPD = ELPD(completo) - ELPD(sin contexto)      (> 0 favorece al contexto)

POR QUE NO LOO POR FILA: muchos jugadores tienen una sola fila, y sacarla cambia
mucho alfa_i (Pareto-k alto, ver m02). Aca se deja afuera JUGADORES enteros: se
reparten en K pliegues, se ajusta con K-1 y se evalua sobre los jugadores
retenidos. Es la pregunta que importa: predecir el valor de un jugador NUEVO.

DENSIDAD PREDICTIVA DE UN JUGADOR NUEVO: su efecto alfa_i no se conoce, asi que
se integra. Para un jugador con n filas, el vector de log-valores es normal
multivariado con media mu_fija (todo el predictor menos alfa_i), varianza
sigma_eps^2 en la diagonal y sigma_alfa^2 fuera de ella (simetria compuesta).
Se promedia la densidad sobre los draws posteriores (log-media-exp). La unidad
de evaluacion es el JUGADOR, no la fila.

SE DE LA DIFERENCIA: sqrt(J) * desvio de las diferencias por jugador (J =
jugadores). Regla: |delta| > 2*SE se considera diferencia clara.

OTROS BLOQUES: `--quitar ctx rend atr` compara tambien contra el modelo sin ese
bloque (cada uno cuesta K ajustes mas).
UNA VARIABLE DE CONTEXTO: `--quitar-variable companieros_valor_promedio` (acepta varias)
compara contra el modelo sin esa variable, para ver cuanto del delta de H1 aporta cada una.
Ojo: companieros_valor_promedio puede reflejar calidad no observada del jugador (el
club grande ficha a los buenos), no solo contexto.

BASE SIN VARIABLES (16/11/2026): `--base-sin-variables companieros_valor_promedio` saca esa(s) variable(s)
de contexto (y su promedio de Mundlak) de TODOS los modelos, incluido el "completo". Sirve para repetir H1 o
el efecto dentro (`--quitar ctx ctx_dentro`) sin la variable con fuga.
EXTENSION (16/11/2026): `--extension min_x_rend` agrega a TODOS los modelos las columnas de extension de nl04
(p. ej. pocos_minutos x rendimiento), para ver si H1 cambia con la interaccion de minutos en la base.

NOTAS: (1) la estandarizacion de covariables se hizo con toda la muestra
(preparar_datos de m02); es un detalle menor: no usa y. (2) Solo
verosimilitud normal. (3) Para sacar un bloque se reemplaza por una columna de
ceros; su coeficiente queda en el prior y no afecta la prediccion.

SALIDAS:
    reports/m03_contraste_h1/<etiqueta>_elpd_por_jugador.csv
    reports/m03_contraste_h1/<etiqueta>_comparacion.csv
    reports/m03_contraste_h1/<etiqueta>_convergencia_pliegues.csv

SIN FUGA: `--companieros-previo` usa el promedio del plantel de la temporada ANTERIOR (sin contar al
jugador) en lugar del de la misma temporada. Requiere correr antes d10_construir_companieros_previo.py.
Ej.: uv run scripts/modelado/m03_contraste_h1.py --companieros-previo --mundlak --temporada rw --extension min_x_rend

USO (una variable): uv run scripts/modelado/m03_contraste_h1.py --quitar-variable companieros_valor_promedio --temporada rw --etiqueta h1_rw_var

MODELO FINAL (27/11/2026): --solo-minutos-solidos (>= 450 minutos) y --solo-datos-completos (saca las filas sin edad de
debut o goles recibidos confiables) usan el mismo criterio que m02. --excluir-temporadas 2013 2014 2015 da la sensibilidad
desde 2016. Se guarda <etiqueta>_marca_datos_completos.csv con la marca por fila. --quitar ctx ctx_dentro compara contra
el modelo sin todo el contexto y sin su efecto dentro del jugador.
--ar1: validacion cruzada con error AR(1) (ELPD por jugador = densidad conjunta de todas sus filas con la covarianza
K del AR(1)). Verificado contra scipy; cuesta mas de 10 horas con los ajustes completos, correr solo.

PUNTO 1 / m06 (28/11/2026): `--solo-con-reputacion --excluir-temporadas 2013 2014 2015 2016 --mas reputacion_vendedor` compara el
modelo final (R0) contra el mismo modelo con la reputacion del club vendedor (R2) en la misma submuestra 2017-2025 con valor.

PUNTO 3 (28/11/2026): `--mas pos_x_rend pos_x_ctx` agrega un modelo `mas_<paquete>` = completo + pendientes por posicion
(rendimiento o contexto) y reporta delta = mas_<paquete> - completo (> 0 favorece al paquete). Es el P3 contra P0 del plan
y, de paso, evalua si la curva/efectos por posicion aportan (H2). Los paquetes de posicion no se dividen por su desvio.
Con `--mas` solo, usar `--quitar` vacio no es posible: se puede pasar `--quitar ctx_dentro` (o ctx) para tener tambien esa fila.

USO:
    uv run scripts/modelado/m03_contraste_h1.py --rapido             # prueba de humo
    uv run scripts/modelado/m03_contraste_h1.py                      # K=5, 1000/1000, 4 cadenas
    uv run scripts/modelado/m03_contraste_h1.py --temporada rw --etiqueta h1_rw

Requiere: uv add pymc nutpie arviz
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import logsumexp

_RAIZ_SCRIPTS = Path(__file__).resolve().parents[1]  # scripts/
for _carpeta in ("config", "dataset", "eda", "diagnosticos", "modelado"):
    sys.path.insert(0, str(_RAIZ_SCRIPTS / _carpeta))

# `ctx_dentro` (solo con --mundlak): saca el efecto DENTRO del contexto pero conserva sus promedios
# por jugador, para medir si el cambio de contexto de un mismo jugador mejora la prediccion.
BLOQUES = {"ctx": "X_ctx", "rend": "X_rend", "atr": "X_atr", "ctx_dentro": "X_ctx"}
SEMILLA_PLIEGUES = 2026


# ---------------------------------------------------------------------------
# Piezas puras (se prueban con datos sinteticos, sin PyMC)
# ---------------------------------------------------------------------------

def asignar_pliegues(jug_idx, k, semilla=SEMILLA_PLIEGUES):
    """Pliegue (0..k-1) de cada FILA; todas las filas de un jugador van al mismo pliegue."""
    jugadores = np.unique(jug_idx)
    orden = np.random.default_rng(semilla).permutation(jugadores)
    pliegue_de = {int(j): i % k for i, j in enumerate(orden)}
    return np.array([pliegue_de[int(j)] for j in jug_idx])


def subconjunto(d, meta, mascara):
    """Recorta las filas del diccionario del modelo y reindexa los jugadores a 0..J-1."""
    uniq, nuevo = np.unique(d["jug_idx"][mascara], return_inverse=True)
    sub = {k: v[mascara] for k, v in d.items() if k != "df"}
    sub["jug_idx"] = nuevo
    return sub, {**meta, "n_jugadores": int(len(uniq))}


def _poner_cero_mundlak(out, d, meta, nombres):
    """Con --mundlak, el promedio por jugador de cada variable que se saca tambien se saca."""
    if meta is None or "X_mun" not in d:
        return
    X = d["X_mun"].copy()
    for j, c in enumerate(meta["cols_mun"]):
        if c.replace("mun_", "", 1) in nombres:
            X[:, j] = 0.0
    out["X_mun"] = X


def quitar_bloque(d, bloque, meta=None):
    """Reemplaza un bloque de covariables por una columna de ceros (queda sin efecto)."""
    clave = BLOQUES[bloque]
    out = dict(d)
    out[clave] = np.zeros((len(d["y"]), 1))
    if meta is not None and bloque != "ctx_dentro":
        nombres = {"ctx": meta["cols_ctx"], "rend": meta["cols_rend"]}.get(bloque, [])
        _poner_cero_mundlak(out, d, meta, nombres)
    return out


def recalcular_mundlak(d, meta):
    """Recalcula el promedio por jugador sobre las filas que quedan en `d` (tras filtrar temporadas)."""
    if "X_mun" not in d:
        return d
    X = np.zeros_like(d["X_mun"])
    n = np.bincount(d["jug_idx"]).astype(float)
    for j, c in enumerate(meta["cols_mun"]):
        nombre = c.replace("mun_", "", 1)
        if nombre in meta["cols_ctx"]:
            col = d["X_ctx"][:, meta["cols_ctx"].index(nombre)]
        else:
            col = d["X_rend"][:, meta["cols_rend"].index(nombre)]
        X[:, j] = (np.bincount(d["jug_idx"], weights=col) / n)[d["jug_idx"]]
    return {**d, "X_mun": X}


def filtrar_temporadas(d, meta, excluir):
    """Saca las filas de las temporadas indicadas (robustez B3/B4). Devuelve (d, meta, mascara)."""
    temporada_fila = np.asarray(meta["temporadas"])[d["temp_idx"]]
    mascara = ~np.isin(temporada_fila, list(excluir))
    sub, meta_sub = subconjunto(d, meta, mascara)
    sub = recalcular_mundlak(sub, meta_sub)  # los promedios por jugador no deben incluir las temporadas sacadas
    if "df" in d:
        sub["df"] = d["df"].iloc[np.flatnonzero(mascara)].reset_index(drop=True)  # para --mas reputacion_vendedor
    return sub, meta_sub, mascara


def filtrar_minutos_solidos(d, meta, umbral):
    """
    Se queda solo con las filas con `minutos_totales` >= umbral (por defecto 450), que es donde las
    estadisticas por 90 minutos son confiables. Las filas con menos minutos (o sin dato de minutos)
    salen del modelo. Recalcula Mundlak y saca las columnas de rendimiento que quedan constantes
    (ej. el indicador pocos_minutos, que pasa a ser 0 en todas las filas). Devuelve (d, meta, mascara).
    """
    minutos = d["df"]["minutos_totales"].to_numpy(dtype=float)
    mascara = np.nan_to_num(minutos, nan=-1.0) >= umbral
    sub, meta_sub = subconjunto(d, meta, mascara)
    sub = recalcular_mundlak(sub, meta_sub)
    sub["df"] = d["df"].iloc[np.flatnonzero(mascara)].reset_index(drop=True)  # m02 usa df para residuos
    constante = np.ptp(sub["X_rend"], axis=0) == 0
    if constante.any():
        meta_sub = {**meta_sub, "cols_rend": [c for c, k in zip(meta_sub["cols_rend"], constante) if not k]}
        sub["X_rend"] = sub["X_rend"][:, ~constante]
        print(f"Columnas de rendimiento constantes tras el filtro (se sacan): "
              f"{[c for c, k in zip(meta['cols_rend'], constante) if k]}")
    return sub, meta_sub, mascara


def filtrar_datos_completos(d, meta):
    """
    Se queda solo con las filas donde `z_edad_debut` y `z_goles_recibidos_ajustados_90` tienen dato confiable
    (los indicadores falta_* valen 0). Mismo criterio que los minutos solidos: las filas sin informacion
    confiable salen del modelo, en lugar de rellenarlas con cero y marcarlas. Recalcula Mundlak y saca las
    columnas de rendimiento que quedan constantes (los indicadores falta_*). Devuelve (d, meta, mascara).
    """
    faltas = [c for c in meta["cols_rend"] if c.startswith("falta_")]
    if not faltas:
        raise SystemExit("--solo-datos-completos: el modelo no tiene indicadores falta_* (nada que filtrar).")
    X = d["X_rend"][:, [meta["cols_rend"].index(c) for c in faltas]]
    mascara = ~(X == 1).any(axis=1)
    sub, meta_sub = subconjunto(d, meta, mascara)
    sub = recalcular_mundlak(sub, meta_sub)
    sub["df"] = d["df"].iloc[np.flatnonzero(mascara)].reset_index(drop=True)
    constante = np.ptp(sub["X_rend"], axis=0) == 0
    if constante.any():
        meta_sub = {**meta_sub, "cols_rend": [c for c, k in zip(meta_sub["cols_rend"], constante) if not k]}
        sub["X_rend"] = sub["X_rend"][:, ~constante]
        print(f"Columnas de rendimiento constantes tras el filtro (se sacan): "
              f"{[c for c, k in zip(meta['cols_rend'], constante) if k]}")
    return sub, meta_sub, mascara


def marcar_descubrimiento(df, factor):
    """
    Marca los casos de DESCUBRIMIENTO (T51): filas donde el valor de mercado se multiplica por `factor` o mas respecto
    de la temporada anterior (log_valor_mercado - log_valor_previo >= ln(factor)). Las filas sin valor previo no se
    marcan (no se puede saber el salto). Devuelve un array booleano por fila de `df`.
    """
    salto = (df["log_valor_mercado"] - df["log_valor_previo"]).to_numpy(dtype=float)
    return np.nan_to_num(salto, nan=-np.inf) >= np.log(factor)


def filtrar_descubrimiento(d, meta, factor, modo="fila"):
    """
    T52: saca de la muestra los casos de descubrimiento. modo='fila' saca solo la fila del salto (el jugador sigue con
    sus otras temporadas); modo='jugador' saca todas las filas de esos jugadores. Recalcula Mundlak.
    Devuelve (d, meta, mascara) con mascara = filas que se quedan.
    """
    marca = marcar_descubrimiento(d["df"], factor)
    if modo == "jugador":
        marca = np.isin(d["df"]["player_id"].to_numpy(), d["df"]["player_id"].to_numpy()[marca])
    mascara = ~marca
    sub, meta_sub = subconjunto(d, meta, mascara)
    sub = recalcular_mundlak(sub, meta_sub)
    sub["df"] = d["df"].iloc[np.flatnonzero(mascara)].reset_index(drop=True)
    constante = np.ptp(sub["X_rend"], axis=0) == 0
    if constante.any():
        meta_sub = {**meta_sub, "cols_rend": [c for c, k in zip(meta_sub["cols_rend"], constante) if not k]}
        sub["X_rend"] = sub["X_rend"][:, ~constante]
        print(f"Columnas de rendimiento constantes tras el filtro (se sacan): "
              f"{[c for c, k in zip(meta['cols_rend'], constante) if k]}")
    return sub, meta_sub, mascara


def filtrar_con_reputacion(d, meta):
    """
    Se queda solo con las filas donde `reputacion_vendedor` tiene valor (clubes con >= 3 ventas sub-23 con score
    en los 5 anos previos). Las filas sin valor no son azar, asi que no se imputan: el modelo base (R0) y el
    modelo con la variable (R2) se comparan en esta misma submuestra. Recalcula Mundlak. Devuelve (d, meta, mascara).
    """
    if "reputacion_vendedor" not in d["df"].columns:
        raise SystemExit("--solo-con-reputacion: el dataset no trae reputacion_vendedor.")
    mascara = d["df"]["reputacion_vendedor"].notna().to_numpy()
    sub, meta_sub = subconjunto(d, meta, mascara)
    sub = recalcular_mundlak(sub, meta_sub)
    sub["df"] = d["df"].iloc[np.flatnonzero(mascara)].reset_index(drop=True)
    constante = np.ptp(sub["X_rend"], axis=0) == 0
    if constante.any():
        meta_sub = {**meta_sub, "cols_rend": [c for c, k in zip(meta_sub["cols_rend"], constante) if not k]}
        sub["X_rend"] = sub["X_rend"][:, ~constante]
        print(f"Columnas de rendimiento constantes tras el filtro (se sacan): "
              f"{[c for c, k in zip(meta['cols_rend'], constante) if k]}")
    return sub, meta_sub, mascara


def quitar_variable(d, meta, nombre):
    """Pone en cero UNA columna del bloque de contexto (la deja sin efecto), conservando las demas."""
    if nombre not in meta["cols_ctx"]:
        raise ValueError(f"{nombre} no es una variable de contexto: {meta['cols_ctx']}")
    out = dict(d)
    X = d["X_ctx"].copy()
    X[:, meta["cols_ctx"].index(nombre)] = 0.0
    out["X_ctx"] = X
    _poner_cero_mundlak(out, d, meta, [nombre])
    return out


def logp_jugadores(y, mu_fija, jug_idx, sigma_alfa, sigma_eps):
    """
    Log-densidad de cada jugador (vector de sus filas) bajo normal multivariada de
    simetria compuesta: media mu_fija, Cov = s_e^2 I + s_a^2 11'.
    `y`, `mu_fija`: (filas,). `jug_idx`: 0..J-1. Devuelve (J,).
    """
    J = int(jug_idx.max()) + 1
    n = np.bincount(jug_idx, minlength=J).astype(float)
    r = y - mu_fija
    sr = np.bincount(jug_idx, weights=r, minlength=J)
    sr2 = np.bincount(jug_idx, weights=r * r, minlength=J)
    se2, sa2 = sigma_eps ** 2, sigma_alfa ** 2
    denom = se2 + n * sa2
    logdet = (n - 1) * np.log(se2) + np.log(denom)
    cuad = (sr2 - sa2 / denom * sr ** 2) / se2
    return -0.5 * (n * np.log(2 * np.pi) + logdet + cuad)


def elpd_jugadores(y, mu_por_draw, jug_idx, sigma_alfa, sigma_eps):
    """
    ELPD por jugador. `mu_por_draw`: (S, filas); `sigma_*`: (S,).
    Promedia la densidad sobre los draws (log-media-exp).
    """
    S = mu_por_draw.shape[0]
    L = np.vstack([logp_jugadores(y, mu_por_draw[s], jug_idx, sigma_alfa[s], sigma_eps[s]) for s in range(S)])
    return logsumexp(L, axis=0) - np.log(S)


def logp_jugadores_ar1(y, mu_fija, jug_idx, temp_idx, temporadas, sigma_alfa, sigma_ar, rho, sigma_eps):
    """
    Log-densidad de cada jugador bajo la covarianza del modelo con --ar1:
    sigma_alfa^2 11' + sigma_ar^2 rho^|brecha| + sigma_eps^2 I (ver m02.covarianza_ar1).
    Agrupa a los jugadores por cantidad de filas y resuelve cada lote con Cholesky. Devuelve (J,).
    """
    import m02_modelo_base as m02

    J = int(jug_idx.max()) + 1
    salida = np.empty(J)
    r = y - mu_fija
    for n, idx, anios in m02.grupos_por_jugador(jug_idx, temp_idx, temporadas):
        K = m02.covarianza_ar1(anios, sigma_alfa, sigma_ar, rho, sigma_eps)
        L = np.linalg.cholesky(K)
        z = np.linalg.solve(L, r[idx][:, :, None])[:, :, 0]
        logdet = 2.0 * np.log(np.diagonal(L, axis1=1, axis2=2)).sum(axis=1)
        salida[jug_idx[idx[:, 0]]] = -0.5 * (n * np.log(2 * np.pi) + logdet + (z ** 2).sum(axis=1))
    return salida


def elpd_jugadores_ar1(y, mu_por_draw, jug_idx, temp_idx, temporadas, dr):
    """ELPD por jugador con --ar1: promedia la densidad conjunta de cada jugador sobre los draws."""
    S = mu_por_draw.shape[0]
    L = np.vstack([logp_jugadores_ar1(y, mu_por_draw[s], jug_idx, temp_idx, temporadas,
                                      dr["sigma_alfa"][s], dr["sigma_ar"][s], dr["rho"][s], dr["sigma_eps"][s])
                   for s in range(S)])
    return logsumexp(L, axis=0) - np.log(S)


def comparar(elpd_a, elpd_b):
    """delta = a - b por jugador; devuelve total, SE y la regla de 2 SE."""
    dif = np.asarray(elpd_a) - np.asarray(elpd_b)
    J = len(dif)
    total = float(dif.sum())
    se = float(np.sqrt(J) * dif.std(ddof=1))
    return {"delta_elpd": total, "se": se, "delta_sobre_se": total / se if se > 0 else np.nan,
            "jugadores": J, "diferencia_clara": bool(abs(total) > 2 * se)}


# ---------------------------------------------------------------------------
# Ajuste por pliegue
# ---------------------------------------------------------------------------

def extraer_draws(idata, usar_temporada, n_max, ar1=False):
    """Draws posteriores (submuestreados) con el draw en el primer eje."""
    post = idata.posterior
    nombres = ["intercepto", "nivel_pos", "b_edad", "dev_edad", "b_ctx", "b_rend", "b_atr", "sigma_alfa", "sigma_eps"]
    if usar_temporada:
        nombres.append("gamma")
    if "b_mun" in post:
        nombres.append("b_mun")
    if ar1:
        nombres += ["sigma_ar", "rho"]
    salida = {}
    for nombre in nombres:
        salida[nombre] = post[nombre].stack(s=("chain", "draw")).transpose("s", ...).to_numpy()
    S = salida["intercepto"].shape[0]
    idx = np.linspace(0, S - 1, min(n_max, S)).astype(int)
    return {k: v[idx] for k, v in salida.items()}


def mu_fijo_por_draw(draws, d_te, grado_edad, usar_temporada):
    """Predictor sin alfa_i para cada draw: (S, filas del pliegue)."""
    import m02_modelo_base as m02

    P_edad = m02.potencias_edad(d_te["edad"], grado_edad)
    d_sin_jug = {**d_te, "jug_idx": np.zeros(len(d_te["y"]), dtype=int)}
    S = draws["intercepto"].shape[0]
    mu = np.empty((S, len(d_te["y"])))
    for s in range(S):
        p = {k: draws[k][s] for k in ("intercepto", "nivel_pos", "b_edad", "dev_edad", "b_ctx", "b_rend", "b_atr")}
        p["alfa"] = np.zeros(1)
        if "b_mun" in draws:
            p["b_mun"] = draws["b_mun"][s]
        if usar_temporada:
            p["gamma"] = draws["gamma"][s]
        mu[s] = m02.predictor_lineal(p, d_sin_jug, P_edad, usar_temporada)
    return mu


def ajustar_y_evaluar(d_tr, meta_tr, d_te, args, etiqueta_modelo, pliegue):
    import arviz as az
    import pymc as pm
    import m02_modelo_base as m02

    modelo, _, usar_temporada = m02.construir_modelo(d_tr, meta_tr, args.grado_edad, args.temporada, "normal",
                                                     mundlak=args.mundlak, ar1=args.ar1)
    tune, draws, chains = (500, 500, 2) if args.rapido else (1000, 1000, 4)
    tune, draws, chains = args.tune or tune, args.draws or draws, args.cadenas or chains
    kw = {"nuts_sampler": "nutpie"} if args.muestreador == "nutpie" else {}
    with modelo:
        idata = pm.sample(draws=draws, tune=tune, chains=chains, target_accept=args.objetivo_aceptacion,
                          random_seed=m02.SEMILLA + pliegue, progressbar=False, **kw)
    sin_alfa = [v for v in idata.posterior.data_vars if not v.startswith("alfa") and not v.endswith("_raw")]
    resumen = m02.resumen_compatible(az, idata, sin_alfa)
    c_rhat = m02.columna(resumen, "r_hat", "rhat")
    c_ess = m02.columna(resumen, "ess_bulk")
    conv = {"pliegue": pliegue, "modelo": etiqueta_modelo,
            "rhat_max": float(resumen[c_rhat].max()) if c_rhat else np.nan,
            "ess_bulk_min": float(resumen[c_ess].min()) if c_ess else np.nan,
            "divergencias": int(idata.sample_stats["diverging"].sum())}
    dr = extraer_draws(idata, usar_temporada, args.draws_evaluacion, ar1=args.ar1)
    mu = mu_fijo_por_draw(dr, d_te, args.grado_edad, usar_temporada)
    if args.ar1:
        elpd = elpd_jugadores_ar1(d_te["y"], mu, d_te["jug_idx"], d_te["temp_idx"], meta_tr["temporadas"], dr)
    else:
        elpd = elpd_jugadores(d_te["y"], mu, d_te["jug_idx"], dr["sigma_alfa"], dr["sigma_eps"])
    return elpd, conv


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def diagnosticar_pliegue(dm, meta, pliegue_fila, f, args, ruta_reports, etiqueta, nombre_modelo="completo"):
    """
    Ajusta SOLO el modelo completo en el pliegue `f` (con los mismos flags que una corrida normal) y
    muestra donde estan los problemas de convergencia: peores parametros por R-hat y ESS, divergencias
    por cadena y valor medio de las escalas en los pasos divergentes frente a los no divergentes
    (si una escala cae a ~0 en las divergencias, es un embudo de esa escala).
    """
    import arviz as az
    import pymc as pm
    import m02_modelo_base as m02

    te = pliegue_fila == f
    d_tr, meta_tr = subconjunto(dm, meta, ~te)
    modelo, _, _ = m02.construir_modelo(d_tr, meta_tr, args.grado_edad, args.temporada, "normal", mundlak=args.mundlak, ar1=args.ar1)
    tune, draws, chains = (500, 500, 2) if args.rapido else (1000, 1000, 4)
    tune, draws, chains = args.tune or tune, args.draws or draws, args.cadenas or chains
    kw = {"nuts_sampler": "nutpie"} if args.muestreador == "nutpie" else {}
    print(f"\nDiagnostico: pliegue {f + 1}, modelo {nombre_modelo}, tune={tune}, draws={draws}, cadenas={chains}, "
          f"target_accept={args.objetivo_aceptacion}")
    t0 = time.time()
    with modelo:
        idata = pm.sample(draws=draws, tune=tune, chains=chains, target_accept=args.objetivo_aceptacion,
                          random_seed=m02.SEMILLA + f, progressbar=False, **kw)
    print(f"Muestreo: {time.time() - t0:.0f}s")
    sin_alfa = [v for v in idata.posterior.data_vars if not v.startswith("alfa") and not v.endswith("_raw")]
    resumen = m02.resumen_compatible(az, idata, sin_alfa)
    c_rhat = m02.columna(resumen, "r_hat", "rhat")
    c_ess = m02.columna(resumen, "ess_bulk")
    c_tail = m02.columna(resumen, "ess_tail")
    sufijo = "" if nombre_modelo == "completo" else f"_{nombre_modelo}"
    resumen.to_csv(ruta_reports / f"{etiqueta}_diagnostico_pliegue{f + 1}{sufijo}_parametros.csv")
    cols = [c for c in ("mean", "sd", c_rhat, c_ess, c_tail) if c]
    print("\nPeores 10 parametros por R-hat:")
    print(resumen.sort_values(c_rhat, ascending=False)[cols].head(10).round(3).to_string())
    print("\nPeores 10 parametros por ESS bulk:")
    print(resumen.sort_values(c_ess)[cols].head(10).round(3).to_string())
    div = idata.sample_stats["diverging"].values  # (cadenas, draws)
    print(f"\nDivergencias por cadena: {div.sum(axis=1).tolist()} (total {int(div.sum())} de {div.size} pasos)")
    mask = div.reshape(-1)
    if mask.any() and (~mask).any():
        print("Escalas: media en pasos divergentes / no divergentes")
        for v in ("sigma_rw", "sigma_alfa", "sigma_eps", "sigma_nivel_pos", "sigma_dev_edad"):
            if v in idata.posterior:
                x = idata.posterior[v].values
                x = x.reshape(x.shape[0] * x.shape[1], -1)
                for j in range(x.shape[1]):
                    nombre = v if x.shape[1] == 1 else f"{v}[{j}]"
                    print(f"  {nombre:<20s} {x[mask, j].mean():8.4f} / {x[~mask, j].mean():8.4f}")


def main(argv=None):
    parser = argparse.ArgumentParser(description="m03: contraste de H1 con validacion cruzada agrupada por jugador.")
    parser.add_argument("--rapido", action="store_true", help="500/500, 2 cadenas, K=3 (prueba de humo).")
    parser.add_argument("--k", type=int, default=None, help="Pliegues (por defecto 5; 3 con --rapido).")
    parser.add_argument("--quitar", nargs="+", choices=list(BLOQUES), default=["ctx"],
                        help="Bloques a sacar, uno por modelo de comparacion (por defecto: ctx = contexto, el de H1).")
    parser.add_argument("--quitar-variable", nargs="+", default=[], dest="quitar_variable",
                        help="Variables de contexto a sacar de a una (ej. companieros_valor_promedio).")
    parser.add_argument("--base-sin-variables", nargs="+", default=[], dest="base_sin_variables",
                        help="Variables de contexto que se sacan de TODOS los modelos (tambien del completo).")
    parser.add_argument("--extension", nargs="+", default=[], dest="extension",
                        help="Paquetes de extension de nl04 que se agregan a TODOS los modelos (ej. min_x_rend).")
    parser.add_argument("--mas", nargs="+", default=[], dest="mas",
                        help="Paquetes de nl04 que se prueban COMO MEJORA: se agrega un modelo 'mas_<paquete>' = completo + paquete, y "
                             "delta = mas_<paquete> - completo (> 0 favorece al paquete). Ej. punto 3 (P3, H2): --mas pos_x_rend pos_x_ctx.")
    parser.add_argument("--companieros-previo", action="store_true", dest="companieros_previo",
                        help="Reemplaza companieros_valor_promedio por la version sin fuga (plantel de la temporada anterior, "
                             "d10_construir_companieros_previo.py). La muestra pierde las filas sin esa variable.")
    parser.add_argument("--solo-minutos-solidos", action="store_true", dest="solo_minutos_solidos",
                        help="Modelo solo con filas de >= --umbral-minutos minutos (por defecto 450). Guarda en reports/ "
                             "una tabla con la marca de cada fila (solida o no) y cuenta cuantas quedan.")
    parser.add_argument("--umbral-minutos", type=float, default=450.0, dest="umbral_minutos")
    parser.add_argument("--solo-datos-completos", action="store_true", dest="solo_datos_completos",
                        help="Saca las filas sin edad de debut o sin goles recibidos confiables (mismo criterio que los minutos "
                             "solidos). Guarda en reports/ una tabla con la marca de cada fila y cuenta cuantas quedan.")
    parser.add_argument("--diagnostico-pliegue", type=int, default=None, dest="diagnostico_pliegue",
                        help="Solo diagnostico de convergencia: ajusta el modelo completo en ese pliegue (1..K) y sale. "
                             "Usar con los mismos flags de la corrida, y variar --objetivo-aceptacion, --tune, --draws.")
    parser.add_argument("--diagnostico-modelo", default="completo", dest="diagnostico_modelo",
                        help="Con --diagnostico-pliegue: que modelo ajustar (completo, sin_ctx, sin_ctx_dentro, ...). Por defecto completo.")
    parser.add_argument("--ar1", action="store_true",
                        help="Todos los modelos llevan error AR(1) por jugador (verosimilitud marginal por jugador, ver m02 --ar1). "
                             "El ELPD de cada jugador nuevo es la densidad conjunta de todas sus filas. Muy lento: ~1 h por ajuste.")
    parser.add_argument("--temporada", choices=["ninguno", "rw"], default="ninguno")
    parser.add_argument("--grado-edad", type=int, default=2)
    parser.add_argument("--mundlak", action="store_true",
                        help="Agrega el promedio por jugador de contexto y rendimiento a todos los modelos.")
    parser.add_argument("--solo-con-reputacion", action="store_true", dest="solo_con_reputacion",
                        help="Punto 1 / m06: se queda solo con las filas con reputacion_vendedor (no se imputa). Combinar con "
                             "--excluir-temporadas 2013 2014 2015 2016 (cobertura >= 62 %% desde 2017) y --mas reputacion_vendedor.")
    parser.add_argument("--excluir-temporadas", type=int, nargs="+", default=[], dest="excluir_temporadas",
                        help="Temporadas a sacar de la muestra (ej. 2019 2020). Los delta solo se comparan dentro de una misma muestra.")
    parser.add_argument("--excluir-descubrimiento", nargs="?", const="fila", choices=["fila", "jugador"], default=None,
                        dest="excluir_descubrimiento",
                        help="T52: saca los casos de descubrimiento (valor x --factor-descubrimiento o mas en una temporada). "
                             "'fila' (por defecto) saca solo esa fila; 'jugador' saca todas las filas de esos jugadores.")
    parser.add_argument("--factor-descubrimiento", type=float, default=20.0, dest="factor_descubrimiento",
                        help="Salto minimo (veces el valor de la temporada anterior) para marcar un caso de descubrimiento (por defecto 20).")
    parser.add_argument("--companieros-log", action="store_true", dest="companieros_log",
                        help="Usa log(euros) de companieros_valor_promedio (antes de estandarizar) en vez de la variable cruda (ver m02.COMPANIEROS_LOG).")
    parser.add_argument("--todas-las-edades", action="store_true", dest="todas_las_edades",
                        help="Robustez: el mismo contraste con jugadores de todas las edades. Recentra la curva de edad (25, escala 5); usar con --grado-edad 2 (con 4 la convergencia es mala).")
    parser.add_argument("--etiqueta", default=None)
    parser.add_argument("--objetivo-aceptacion", type=float, default=0.95)
    parser.add_argument("--draws", type=int, default=None)
    parser.add_argument("--tune", type=int, default=None)
    parser.add_argument("--cadenas", type=int, default=None)
    parser.add_argument("--draws-evaluacion", type=int, default=400, help="Draws usados para evaluar cada pliegue.")
    parser.add_argument("--muestreador", choices=["pymc", "nutpie"], default="nutpie")
    args, desconocidos = parser.parse_known_args(argv)
    if desconocidos:
        raise SystemExit(f"Opciones no reconocidas: {desconocidos}. Revisar que el script este actualizado (ver --help).")

    import config
    import e08_poblacion_por_capa as e08
    import m02_modelo_base as m02

    m02.COMPANIEROS_LOG = bool(args.companieros_log)
    if "ctx_dentro" in args.quitar and not args.mundlak:
        raise SystemExit("--quitar ctx_dentro requiere --mundlak (sin promedios, equivale a --quitar ctx).")
    k = args.k or (3 if args.rapido else 5)
    etiqueta = args.etiqueta or f"h1_{args.temporada}_k{k}" + ("_mun" if args.mundlak else "") \
        + ("_conrep" if args.solo_con_reputacion else "") \
        + ("_sin" + "_".join(map(str, args.excluir_temporadas)) if args.excluir_temporadas else "") \
        + ("_base_sin_" + "_".join(args.base_sin_variables) if args.base_sin_variables else "") \
        + ("_ext_" + "_".join(args.extension) if args.extension else "") \
        + ("_comp_prev" if args.companieros_previo else "") \
        + ("_comp_log" if args.companieros_log else "") \
        + (f"_min{int(args.umbral_minutos)}" if args.solo_minutos_solidos else "") \
        + ("_completos" if args.solo_datos_completos else "") \
        + (f"_sindesc{args.excluir_descubrimiento}{int(args.factor_descubrimiento)}" if args.excluir_descubrimiento else "") \
        + ("_mas_" + "_".join(args.mas) if args.mas else "") \
        + ("_ar1" if args.ar1 else "") \
        + ("_todas_edades" if args.todas_las_edades else "")
    ruta_reports = config.ruta_reports_script(Path(__file__).stem)

    dataset = e08.cargar_dataset_modelado()
    if args.todas_las_edades:
        dataset["es_poblacion_h1"] = dataset["edad"].notna()
        m02.EDAD_CENTRO, m02.EDAD_ESCALA = 25.0, 5.0
        print("Poblacion: todas las edades (el rotulo 'capa 3 (sub-23...)' de la cascada no aplica).")
    if args.companieros_previo:
        candidatos = sorted(config.RUTA_DATOS_PROCESSED.glob("companieros_previo_*.csv"))
        if not candidatos:
            raise SystemExit("No hay data/processed/companieros_previo_*.csv: correr scripts/dataset/d10_construir_companieros_previo.py.")
        previo = pd.read_csv(candidatos[-1])
        print(f"Companieros sin fuga: {candidatos[-1].name}")
        dataset = dataset.rename(columns={"companieros_valor_promedio": "companieros_valor_promedio_misma_temp"})
        dataset = dataset.merge(previo[["player_id", "season", "companieros_valor_previo"]],
                                on=["player_id", "season"], how="left")
        dataset["companieros_valor_promedio"] = dataset["companieros_valor_previo"]
    d, meta = m02.preparar_datos(dataset)
    if meta.get("cols_mun_excluidas"):
        print(f"Mundlak: columnas excluidas del Mundlak: {meta['cols_mun_excluidas']}")
    ids_fila = d["df"]["player_id"].to_numpy()
    if args.solo_minutos_solidos:
        df_m = d["df"]
        minutos = df_m["minutos_totales"].to_numpy(dtype=float)
        marca = pd.DataFrame({"player_id": df_m["player_id"].to_numpy(), "season": df_m["season"].to_numpy(),
                              "posicion": df_m["posicion_amplia_predominante"].to_numpy(), "minutos_totales": minutos})
        marca["minutos_solidos"] = np.nan_to_num(minutos, nan=-1.0) >= args.umbral_minutos
        marca.to_csv(ruta_reports / f"{etiqueta}_marca_minutos.csv", index=False)
        n0, j0 = len(marca), marca["player_id"].nunique()
        print(f"\nMinutos solidos (>= {args.umbral_minutos:.0f}): {int(marca['minutos_solidos'].sum())} de {n0} filas "
              f"({marca['minutos_solidos'].mean():.1%}); sin dato de minutos: {int(np.isnan(minutos).sum())}.")
        print("  Por posicion (% de filas solidas):")
        print((marca.groupby("posicion")["minutos_solidos"].mean() * 100).round(1).to_string())
        print("  Por temporada (% de filas solidas):")
        print((marca.groupby("season")["minutos_solidos"].mean() * 100).round(1).to_string())
        rend3 = [c for c in ("z_goles_90", "z_asistencias_90", "z_participacion_produccion") if c in df_m.columns]
        if rend3:
            todo_cero = (df_m[rend3].fillna(0.0) == 0.0).all(axis=1).to_numpy()
            print(f"  Filas con las tres estadisticas en cero/faltantes: solidas {todo_cero[marca['minutos_solidos'].to_numpy()].mean():.1%}, "
                  f"no solidas {todo_cero[~marca['minutos_solidos'].to_numpy()].mean():.1%}")
        d, meta, mascara_min = filtrar_minutos_solidos(d, meta, args.umbral_minutos)
        ids_fila = ids_fila[mascara_min]
        print(f"Quedan {int(mascara_min.sum())} filas y {meta['n_jugadores']} jugadores (de {n0} filas y {j0} jugadores).")
    if args.solo_datos_completos:
        df_c = d["df"]
        faltas = [c for c in meta["cols_rend"] if c.startswith("falta_")]
        Xf = d["X_rend"][:, [meta["cols_rend"].index(c) for c in faltas]]
        marca_c = pd.DataFrame({"player_id": df_c["player_id"].to_numpy(), "season": df_c["season"].to_numpy(),
                                "posicion": df_c["posicion_amplia_predominante"].to_numpy()})
        for j, c in enumerate(faltas):
            marca_c[c] = Xf[:, j] == 1
        marca_c["dato_completo"] = ~(Xf == 1).any(axis=1)
        marca_c.to_csv(ruta_reports / f"{etiqueta}_marca_datos_completos.csv", index=False)
        n1, j1 = len(marca_c), marca_c["player_id"].nunique()
        print(f"\nDatos completos: {int(marca_c['dato_completo'].sum())} de {n1} filas ({marca_c['dato_completo'].mean():.1%}).")
        print("  Filas con faltante por variable:", {c: int(marca_c[c].sum()) for c in faltas})
        print("  Por temporada (% de filas con dato completo):")
        print((marca_c.groupby("season")["dato_completo"].mean() * 100).round(1).to_string())
        d, meta, mascara_c = filtrar_datos_completos(d, meta)
        ids_fila = ids_fila[mascara_c]
        print(f"Quedan {int(mascara_c.sum())} filas y {meta['n_jugadores']} jugadores (de {n1} filas y {j1} jugadores).")
    if args.excluir_descubrimiento:
        df_x = d["df"]
        marca_x = marcar_descubrimiento(df_x, args.factor_descubrimiento)
        pd.DataFrame({"player_id": df_x["player_id"].to_numpy(), "season": df_x["season"].to_numpy(),
                      "descubrimiento": marca_x}).to_csv(ruta_reports / f"{etiqueta}_marca_descubrimiento.csv", index=False)
        n3, j3 = len(d["y"]), meta["n_jugadores"]
        d, meta, mascara_x = filtrar_descubrimiento(d, meta, args.factor_descubrimiento, args.excluir_descubrimiento)
        ids_fila = ids_fila[mascara_x]
        print(f"\nCasos de descubrimiento (x{args.factor_descubrimiento:g} o mas, modo {args.excluir_descubrimiento}): "
              f"{int(marca_x.sum())} filas marcadas; quedan {int(mascara_x.sum())} de {n3} filas y {meta['n_jugadores']} de {j3} jugadores.")
    if args.solo_con_reputacion:
        n2, j2 = len(d["y"]), meta["n_jugadores"]
        d, meta, mascara_r = filtrar_con_reputacion(d, meta)
        ids_fila = ids_fila[mascara_r]
        print(f"Solo con reputacion del vendedor: quedan {int(mascara_r.sum())} de {n2} filas y {meta['n_jugadores']} de {j2} jugadores.")
    if args.excluir_temporadas:
        d, meta, mascara = filtrar_temporadas(d, meta, args.excluir_temporadas)
        ids_fila = ids_fila[mascara]
        print(f"Sin las temporadas {args.excluir_temporadas}: quedan {int(mascara.sum())} filas y {meta['n_jugadores']} jugadores.")
    for v in args.base_sin_variables:
        d = quitar_variable(d, meta, v)
        print(f"Base sin {v}: la variable (y su promedio de Mundlak) queda en cero en todos los modelos.")
    if args.extension:
        sys.path.insert(0, str(_RAIZ_SCRIPTS / "modelo_no_lineal"))
        import nl04_extensiones_bayesianas as nl04
        invalidos = [p for p in args.extension if p not in nl04.PAQUETES_TODOS]
        if invalidos:
            raise SystemExit(f"Paquetes de extension no validos: {invalidos}. Opciones: {list(nl04.PAQUETES_TODOS)}")
        X_ext, nombres_ext = nl04.construir_extensiones(d, meta, args.extension)
        d = nl04.con_extension(d, X_ext)
        print(f"Extension en todos los modelos: {len(nombres_ext)} columnas ({', '.join(args.extension)}).")
    ids_jugadores = np.unique(ids_fila)  # mismo orden que el indice de jugadores (np.unique en preparar_datos/subconjunto)
    pliegue_fila = asignar_pliegues(d["jug_idx"], k)
    modelos = {"completo": d, **{f"sin_{b}": quitar_bloque(d, b, meta) for b in args.quitar},
               **{f"sin_{v}": quitar_variable(d, meta, v) for v in args.quitar_variable}}
    if args.mas:
        sys.path.insert(0, str(_RAIZ_SCRIPTS / "modelo_no_lineal"))
        import nl04_extensiones_bayesianas as nl04
        invalidos = [p for p in args.mas if p not in nl04.PAQUETES_TODOS]
        if invalidos:
            raise SystemExit(f"Paquetes de --mas no validos: {invalidos}. Opciones: {list(nl04.PAQUETES_TODOS)}")
        for p in args.mas:
            X_ext, nombres_ext = nl04.construir_extensiones(d, meta, [p])
            modelos[f"mas_{p}"] = nl04.con_extension(d, X_ext)
            print(f"Modelo mas_{p}: {len(nombres_ext)} columnas nuevas ({', '.join(n.split(':')[-1] for n in nombres_ext[:6])}{', ...' if len(nombres_ext) > 6 else ''}).")
    print(f"\nContraste H1: {k} pliegues por jugador, modelos = {list(modelos)}, temporada = {args.temporada}")

    if args.diagnostico_pliegue is not None:
        if not 1 <= args.diagnostico_pliegue <= k:
            raise SystemExit(f"--diagnostico-pliegue debe estar entre 1 y {k}.")
        if args.diagnostico_modelo not in modelos:
            raise SystemExit(f"--diagnostico-modelo debe ser uno de {list(modelos)}.")
        diagnosticar_pliegue(modelos[args.diagnostico_modelo], meta, pliegue_fila, args.diagnostico_pliegue - 1, args,
                             ruta_reports, etiqueta, args.diagnostico_modelo)
        return

    elpd = {nombre: np.full(meta["n_jugadores"], np.nan) for nombre in modelos}
    convergencia = []
    for f in range(k):
        te = pliegue_fila == f
        jugadores_te = np.unique(d["jug_idx"][te])
        print(f"\nPliegue {f + 1}/{k}: {te.sum()} filas / {len(jugadores_te)} jugadores de prueba")
        for nombre, dm in modelos.items():
            t0 = time.time()
            d_tr, meta_tr = subconjunto(dm, meta, ~te)
            d_te, _ = subconjunto(dm, meta, te)
            e, conv = ajustar_y_evaluar(d_tr, meta_tr, d_te, args, nombre, f)
            elpd[nombre][jugadores_te] = e  # subconjunto reindexa con np.unique: mismo orden que jugadores_te
            convergencia.append(conv)
            aviso = "" if conv["rhat_max"] <= 1.01 and conv["divergencias"] == 0 else "  <-- revisar convergencia"
            print(f"  {nombre:<12s} {time.time() - t0:5.0f}s  R-hat {conv['rhat_max']:.3f}  "
                  f"ESS min {conv['ess_bulk_min']:.0f}  div {conv['divergencias']}{aviso}")

    por_jugador = pd.DataFrame({"jug_idx": np.arange(meta["n_jugadores"]), **elpd})
    por_jugador["player_id"] = ids_jugadores
    por_jugador.to_csv(ruta_reports / f"{etiqueta}_elpd_por_jugador.csv", index=False)
    pd.DataFrame(convergencia).to_csv(ruta_reports / f"{etiqueta}_convergencia_pliegues.csv", index=False)

    filas = []
    filas_mas = []
    for nombre in modelos:
        if nombre == "completo":
            continue
        if nombre.startswith("mas_"):
            r = comparar(elpd[nombre], elpd["completo"])  # extension - completo: > 0 favorece a la extension
            filas_mas.append({"extension": nombre[4:], **r,
                              "elpd_extension": float(np.nansum(elpd[nombre])), "elpd_completo": float(np.nansum(elpd["completo"]))})
            continue
        r = comparar(elpd["completo"], elpd[nombre])
        filas.append({"completo_menos": nombre, **r,
                      "elpd_completo": float(np.nansum(elpd["completo"])), "elpd_otro": float(np.nansum(elpd[nombre]))})
    comp = pd.DataFrame(filas)
    comp.to_csv(ruta_reports / f"{etiqueta}_comparacion.csv", index=False)
    if filas_mas:
        comp_mas = pd.DataFrame(filas_mas)
        comp_mas.to_csv(ruta_reports / f"{etiqueta}_extension_comparacion.csv", index=False)

    if len(comp):
        print("\nResultado (delta_ELPD = completo - sin el bloque; > 0 favorece al bloque):")
        with pd.option_context("display.width", 200, "display.float_format", "{:,.2f}".format):
            print(comp.to_string(index=False))
    if filas_mas:
        print("\nExtensiones (delta_ELPD = completo + paquete - completo; > 0 favorece al paquete):")
        with pd.option_context("display.width", 200, "display.float_format", "{:,.2f}".format):
            print(comp_mas.to_string(index=False))
        for _, r in comp_mas.iterrows():
            if r["diferencia_clara"] and r["delta_elpd"] > 0:
                v = "MEJORA la prediccion de jugadores nuevos"
            elif r["diferencia_clara"]:
                v = "EMPEORA la prediccion (|delta| > 2 SE)"
            else:
                v = "sin diferencia clara (el modelo sin el paquete alcanza)"
            print(f"  {r['extension']:<14s} {r['delta_elpd']:>9,.1f} ({r['delta_sobre_se']:>5.1f} SE): {v}")
    if "ctx" not in args.quitar and not args.mas:
        print("\nNota: no se incluyo sin_ctx; no se evalua la regla de H1 (solo la tabla).")
    h1 = comp[comp["completo_menos"] == "sin_ctx"]
    if len(h1):
        r = h1.iloc[0]
        if r["diferencia_clara"] and r["delta_elpd"] > 0:
            print("\nH1: el contexto mejora la prediccion de jugadores nuevos (|delta| > 2 SE).")
        elif r["diferencia_clara"]:
            print("\nH1: el modelo SIN contexto predice mejor (|delta| > 2 SE): revisar.")
        else:
            print("\nH1: sin diferencia clara (|delta| <= 2 SE) entre con y sin contexto.")
    print(f"\nListo. Tablas en {ruta_reports}.")


if __name__ == "__main__":
    main()
