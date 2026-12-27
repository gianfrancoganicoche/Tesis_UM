"""
Modelo base (m02, 10/10/2026): primer ajuste de la Alternativa 3 en PyMC, ANTES
de cualquier chequeo de Alan. Es la referencia contra la que se comparan los
puntos 8 (efecto temporal), 3 (porteros), 9 (autorregresivo) y 1 (vendedor).

    log_valor_it = intercepto + nivel_posicion[pos_i]
                 + curva_edad(edad_it; pos_i)            (polinomio, ver abajo)
                 + contexto_it + rendimiento_it + atributos_i
                 + alfa_i                                 (efecto de jugador)
                 + [gamma_t]                              (efecto temporada, opcional)
                 + eps_it

POBLACION: capa 3 (es_poblacion_h1: sub-23 en primera division europea), sin las
filas sin posicion (la interaccion edad x posicion las necesita; 6.9% de la capa).
Decisiones tomadas con Gianfranco el 10/10 (ver plan del proyecto):

  * FALTANTES DE RENDIMIENTO: se mantienen todas las filas. Las 6 variables z se
    rellenan con 0 (el promedio del z-score) donde faltan, y se agrega el
    indicador `pocos_minutos` (minutos_totales < 450), porque el faltante es una
    funcion de los minutos (que si se observan). Ademas, `z_edad_debut` y
    `z_goles_recibidos_ajustados_90` tienen otro mecanismo de faltante (no es
    solo el piso de minutos), asi que cada una lleva su propio indicador
    `falta_<variable>`.
  * Faltantes en contexto, altura, pie_habil y es_comunitario (<= ~7% cada uno):
    se descartan esas filas y se informa cuantas (la cascada de filas se imprime).
  * Efecto temporada: por defecto NINGUNO (B0 del plan). `--temporada rw` lo
    agrega como random walk con prior suave (B1), para reusar este script en m03.
  * Verosimilitud normal por defecto; `--verosimilitud t` usa Student-t (A4).

CURVA DE EDAD: polinomio de grado `--grado-edad` (por defecto 2) en
x = (edad - 20) / 2, con coeficientes comunes + desvios por posicion (jerarquicos,
encogidos hacia 0). Los desvios por posicion son la parte de H2. La edad de la
capa 3 va de ~15 a 23 anios, un rango corto donde un polinomio de grado 2 alcanza;
si los residuos por edad piden mas flexibilidad se sube el grado o se pasa a splines.

PRIORS (todas las covariables estandarizadas con la muestra del modelo; y en
log-euros, centrado en su media):
    intercepto ~ Normal(media_y, 2)      coeficientes ~ Normal(0, 0.5)
    sigma_alfa, sigma_eps ~ HalfNormal(1)    desvios por posicion ~ HalfNormal(0.5)

SALIDAS:
    outputs/modelado/m02_modelo_base/<etiqueta>.nc            traza (con log-verosimilitud para LOO)
    outputs/modelado/m02_modelo_base/<etiqueta>_escalas.json  medias y desvios para des-estandarizar
    reports/m02_modelo_base/<etiqueta>_resumen_parametros.csv, _residuos_por_temporada.csv,
        _residuos_por_posicion.csv, _autocorrelacion_residual.csv, _diagnosticos.csv
    reports/figuras/m02_modelo_base/<etiqueta>_curva_edad.png, _residuos_temporada.png, _ppc.png

USO:
    uv run scripts/modelado/m02_modelo_base.py --rapido          # 500/500, 2 cadenas: prueba de humo
    uv run scripts/modelado/m02_modelo_base.py                   # 1000/1000, 4 cadenas
    uv run scripts/modelado/m02_modelo_base.py --temporada rw --etiqueta b1_rw

MODELO FINAL (27/11/2026): --temporada rw --mundlak --companieros-previo --solo-minutos-solidos
--solo-datos-completos --muestreador nutpie. Opciones de muestra: --solo-minutos-solidos (>= 450 minutos),
--solo-datos-completos (saca filas sin edad de debut o goles recibidos confiables, en vez de imputar con 0),
--excluir-temporadas 2013 2014 2015 (sensibilidad desde 2016). Observaciones: los flags desconocidos se ignoran
en silencio (parse_known_args), asi que hay que mirar las lineas de filas que se imprimen.

--extension pos_x_rend (28/11/2026): agrega pendientes de rendimiento por posicion (paquete de nl04) al bloque de atributos,
para leer los coeficientes por posicion (punto 3, P3). Tambien pos_x_ctx, min_x_rend, spline_debut, spline_goles_rec, edad_cola.

--solo-con-reputacion (28/11/2026, punto 1 / m06): se queda con las filas con reputacion_vendedor; con --extension reputacion_vendedor
y --excluir-temporadas 2013 2014 2015 2016 da el coeficiente de la reputacion del club vendedor en 2017-2025.

--ar1 (27/11/2026): error AR(1) por jugador con memoria rho^|brecha en temporadas|. El efecto de jugador y el
proceso AR se integran por jugador (MvNormal por grupos de jugadores con igual numero de filas, variables y_<n>);
no se muestrea alfa. Solo verosimilitud normal. Sin LOO (varias log-verosimilitudes), sin PPC y con residuos que
no sirven de diagnostico (sigma_eps ~ 0); el Wooldridge se compara contra la pendiente implicada por 30 simulaciones.

Requiere: uv add pymc arviz nutpie
"""

import argparse
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

_RAIZ_SCRIPTS = Path(__file__).resolve().parents[1]  # scripts/
for _carpeta in ("config", "dataset", "eda", "diagnosticos"):
    sys.path.insert(0, str(_RAIZ_SCRIPTS / _carpeta))

import config
import estilo_graficos as estilo

COL_JUGADOR = "player_id"
COL_TEMPORADA = "season"
COL_EDAD = "edad"
COL_POSICION = "posicion_amplia_predominante"
COL_DV = "log_valor_mercado"
COL_MINUTOS = "minutos_totales"
FLAG_POBLACION = "es_poblacion_h1"

UMBRAL_POCOS_MINUTOS = 450
EDAD_CENTRO, EDAD_ESCALA = 20.0, 2.0

# Transformacion de companieros_valor_promedio (26/12/2026). La variable esta en euros, con asimetria ~3 y un maximo a ~9
# desvios; en forma lineal y cruda el modelo queda mal especificado (efecto parcial claramente curvo, residuos
# ordenados por decil). Con True se usa log(euros) y DESPUES se estandariza. Por defecto False para que las corridas
# anteriores sigan siendo reproducibles; se activa con --companieros-log (m02, m03, nl00/m07/f01).
COMPANIEROS_LOG = False

CONTEXTO = ["pca_exito_deportivo", "companieros_valor_promedio", "formaciones_distintas", "fase_maxima_alcanzada"]
RENDIMIENTO_Z = [
    "z_goles_90", "z_asistencias_90", "z_participacion_produccion",
    "z_goles_recibidos_ajustados_90", "z_edad_debut", "z_amarillas_90",
]
# Tarjeta roja (31/10/2026): dummy 0/1 (>=1 roja en la temporada), entra sin estandarizar.
REND_BINARIAS = ["tuvo_roja"]
CON_INDICADOR_PROPIO = ["z_edad_debut", "z_goles_recibidos_ajustados_90"]
ATRIBUTOS_NUM = ["z_altura_cm", "es_comunitario"]
PIE = "pie_habil"

# Variables que se tratan como atributo del jugador y no entran al Mundlak: `z_edad_debut` es la
# edad de debut (fija por jugador); solo varia entre temporadas por la estandarizacion por
# posicion y temporada, asi que su promedio es casi igual a la variable y no se separa del efecto.
MUNDLAK_EXCLUIR = ["z_edad_debut"]

SEMILLA = 2026


# ---------------------------------------------------------------------------
# Preparacion de datos (pura: se prueba con datos sinteticos)
# ---------------------------------------------------------------------------

def a_binaria(serie):
    """es_comunitario llega con tipos mezclados (bool / texto / numero): se pasa a 0/1/NaN."""
    mapa = {"true": 1.0, "false": 0.0, "1": 1.0, "0": 0.0, "1.0": 1.0, "0.0": 0.0}
    return serie.astype(str).str.strip().str.lower().map(mapa)


def estandarizar(serie, media=None, desvio=None):
    media = serie.mean() if media is None else media
    desvio = serie.std(ddof=0) if desvio is None else desvio
    desvio = desvio if desvio and desvio > 0 else 1.0
    return (serie - media) / desvio, float(media), float(desvio)


def preparar_datos(dataset, verbose=True):
    """
    Devuelve (d, meta): `d` es un diccionario de arrays listos para el modelo y
    `meta` los nombres/escalas. Imprime la cascada de filas.
    """
    cascada = []

    def paso(nombre, df):
        cascada.append((nombre, len(df), df[COL_JUGADOR].nunique()))

    df = dataset.copy()
    paso("dataset completo", df)
    df = df[df[FLAG_POBLACION].fillna(False).astype(bool)]
    paso("capa 3 (sub-23, primera division europea)", df)
    df = df[df[COL_POSICION].notna()]
    paso("sin las filas sin posicion", df)
    df = df[df[COL_DV].notna() & df[COL_EDAD].notna()]
    paso("con DV y edad", df)

    df = df.copy()
    df["es_comunitario"] = a_binaria(df["es_comunitario"])
    obligatorias = CONTEXTO + ["z_altura_cm", "es_comunitario", PIE]
    df = df.dropna(subset=obligatorias)
    paso("sin faltantes en contexto/altura/pie/comunitario", df)
    df = df.reset_index(drop=True)

    # --- Rendimiento: indicadores ANTES de rellenar -----------------------
    if COL_MINUTOS in df.columns:
        sin_minutos = df[COL_MINUTOS].isna().sum()
        if sin_minutos:
            print(f"AVISO: {sin_minutos} filas sin {COL_MINUTOS}: se tratan como NO pocos_minutos.")
        pocos = (df[COL_MINUTOS] < UMBRAL_POCOS_MINUTOS).astype(float)
    else:
        raise KeyError(f"Falta {COL_MINUTOS}: e08.cargar_dataset_modelado() lo trae de dataset_modelable.")
    indicadores = {"pocos_minutos": pocos}
    for v in CON_INDICADOR_PROPIO:
        indicadores[f"falta_{v}"] = df[v].isna().astype(float)
    rend = pd.concat([df[RENDIMIENTO_Z].fillna(0.0), df[REND_BINARIAS].astype(float).fillna(0.0)], axis=1)

    # --- Estandarizacion (contexto, altura) -------------------------------
    escalas = {}
    ctx = {}
    for c in CONTEXTO:
        serie = df[c]
        en_log = COMPANIEROS_LOG and c == "companieros_valor_promedio"
        if en_log:
            serie = np.log(serie.clip(lower=1.0))  # euros -> log(euros); luego se estandariza
        ctx[c], m, s = estandarizar(serie)
        escalas[c] = {"media": m, "desvio": s, "transformacion": "log" if en_log else "ninguna"}
    atr = {}
    atr["z_altura_cm"], m, s = estandarizar(df["z_altura_cm"])
    escalas["z_altura_cm"] = {"media": m, "desvio": s}
    atr["es_comunitario"] = df["es_comunitario"].astype(float)

    pie_dummies = pd.get_dummies(df[PIE].astype(str), prefix="pie").astype(float)
    referencia = pie_dummies.sum().idxmax()
    pie_dummies = pie_dummies.drop(columns=[referencia])
    for c in pie_dummies.columns:
        atr[c] = pie_dummies[c]

    X_ctx = pd.DataFrame(ctx)
    X_rend = pd.concat([rend.reset_index(drop=True), pd.DataFrame(indicadores)], axis=1)
    X_atr = pd.DataFrame(atr)

    # --- Mundlak: promedio por jugador de las covariables que varian en el tiempo ---
    # (contexto + rendimiento continuo + roja). Con `--mundlak` el coeficiente de cada una
    # pasa a ser el efecto DENTRO del jugador, y el de su promedio es la diferencia
    # entre-dentro. Si esa diferencia es ~0, la hipotesis de efecto aleatorio no distorsiona.
    base_mun = pd.concat([X_ctx.reset_index(drop=True), rend.reset_index(drop=True)], axis=1)
    # Se excluyen las columnas que no varian dentro de ningun jugador (ej. z_edad_debut):
    # su promedio es la propia variable y el efecto dentro/entre no se separa (colinealidad exacta).
    grupos_mun = df[COL_JUGADOR].to_numpy()
    desvio_dentro = (base_mun - base_mun.groupby(grupos_mun).transform("mean")).abs().max()
    razon_dentro = ((base_mun - base_mun.groupby(grupos_mun).transform("mean")).std() / base_mun.std()).to_dict()
    cols_mun_excluidas = [c for c in base_mun.columns if desvio_dentro[c] < 1e-9 or c in MUNDLAK_EXCLUIR]
    base_mun = base_mun.drop(columns=cols_mun_excluidas)
    X_mun = base_mun.groupby(grupos_mun).transform("mean")
    X_mun.columns = [f"mun_{c}" for c in base_mun.columns]

    # --- Indices -----------------------------------------------------------
    posiciones = sorted(df[COL_POSICION].unique())
    jugadores, jug_idx = np.unique(df[COL_JUGADOR].to_numpy(), return_inverse=True)
    temporadas = np.sort(df[COL_TEMPORADA].unique())
    temp_idx = np.searchsorted(temporadas, df[COL_TEMPORADA].to_numpy())
    pos_idx = np.searchsorted(posiciones, df[COL_POSICION].to_numpy())

    y = df[COL_DV].to_numpy(dtype=float)
    media_y = float(y.mean())

    d = {
        "df": df,
        "y": y - media_y,
        "edad": df[COL_EDAD].to_numpy(dtype=float),
        "X_ctx": X_ctx.to_numpy(dtype=float),
        "X_rend": X_rend.to_numpy(dtype=float),
        "X_atr": X_atr.to_numpy(dtype=float),
        "X_mun": X_mun.to_numpy(dtype=float),
        "pos_idx": pos_idx,
        "jug_idx": jug_idx,
        "temp_idx": temp_idx,
    }
    meta = {
        "media_y": media_y,
        "posiciones": [str(p) for p in posiciones],
        "temporadas": [int(t) for t in temporadas],
        "n_jugadores": int(len(jugadores)),
        "cols_ctx": list(X_ctx.columns),
        "cols_rend": list(X_rend.columns),
        "cols_atr": list(X_atr.columns),
        "cols_mun": list(X_mun.columns),
        "cols_mun_excluidas": cols_mun_excluidas,
        "razon_dentro_total": razon_dentro,
        "pie_referencia": str(referencia),
        "escalas": escalas,
        "companieros_log": bool(COMPANIEROS_LOG),
        "cascada": [{"paso": n, "filas": f, "jugadores": j} for n, f, j in cascada],
    }
    if verbose:
        print("\nMundlak: desvio dentro del jugador / desvio total, por variable (cerca de 0 = casi fija en el jugador):")
        for c, r in razon_dentro.items():
            print(f"  {c:<40s} {r:.2f}" + ("   <-- excluida del Mundlak" if c in cols_mun_excluidas else ""))
        print("\nCascada de filas:")
        for n, f, j in cascada:
            print(f"  {n:<55s} {f:>7d} filas  {j:>6d} jugadores")
        print(f"  pocos_minutos (<{UMBRAL_POCOS_MINUTOS}): {pocos.mean():.1%} de las filas del modelo")
        print(f"  pie_habil: referencia = {referencia}")
    return d, meta


# ---------------------------------------------------------------------------
# Modelo
# ---------------------------------------------------------------------------

def potencias_edad(edad, grado):
    x = (np.asarray(edad, dtype=float) - EDAD_CENTRO) / EDAD_ESCALA
    return np.column_stack([x ** k for k in range(1, grado + 1)])


def grupos_por_jugador(jug_idx, temp_idx, temporadas):
    """
    Agrupa a los jugadores por cantidad de filas (n). Devuelve una lista de (n, idx, anios) con
    `idx` de forma (G, n): las filas de cada jugador del grupo ordenadas por temporada, y `anios`
    (G, n) con la temporada de cada una. Permite escribir la verosimilitud marginal como un
    MvNormal por lote (un lote por cada n), sin una variable latente por fila.
    """
    jug_idx = np.asarray(jug_idx)
    anio = np.asarray(temporadas)[np.asarray(temp_idx)].astype(float)
    orden = np.lexsort((anio, jug_idx))
    j_ord = jug_idx[orden]
    inicio = np.flatnonzero(np.r_[True, j_ord[1:] != j_ord[:-1]])
    largos = np.diff(np.r_[inicio, len(orden)])
    grupos = []
    for n in np.unique(largos):
        ini = inicio[largos == n]
        idx = orden[ini[:, None] + np.arange(n)[None, :]]
        grupos.append((int(n), idx, anio[idx]))
    return grupos


def covarianza_ar1(anios, sigma_alfa, sigma_ar, rho, sigma_eps, con_ruido=True):
    """
    Covarianza de las filas de un jugador: efecto fijo del jugador (sigma_alfa^2 en todas las
    entradas) + AR(1) estacionario (sigma_ar^2 * rho^|brecha en temporadas|) + ruido blanco.
    `anios` (G, n). Sirve con numpy o con tensores de PyMC (los parametros pueden ser tensores).
    """
    dif = np.abs(anios[:, :, None] - anios[:, None, :])
    cov = sigma_alfa ** 2 + sigma_ar ** 2 * rho ** dif
    if con_ruido:
        cov = cov + sigma_eps ** 2 * np.eye(anios.shape[1])[None, :, :]
    return cov


def efectos_aleatorios_ar1(p_ar, grupos, residuo_fijo, n_filas, rng=None, n_sim=0):
    """
    Con parametros fijos (medias posteriores): (a) mejor predictor lineal de la parte aleatoria de
    cada fila, E[alfa_i + e_it | y]; (b) si n_sim > 0, simulaciones de la parte aleatoria + ruido
    (u = y - media fija) con la misma estructura de panel, para comparar el Wooldridge observado
    con el que el modelo implica.
    """
    blup = np.zeros(n_filas)
    sims = np.zeros((n_sim, n_filas))
    for n, idx, anios in grupos:
        K = covarianza_ar1(anios, p_ar["sigma_alfa"], p_ar["sigma_ar"], p_ar["rho"], p_ar["sigma_eps"])
        S = covarianza_ar1(anios, p_ar["sigma_alfa"], p_ar["sigma_ar"], p_ar["rho"], p_ar["sigma_eps"], con_ruido=False)
        r = residuo_fijo[idx]
        blup[idx] = np.einsum("gij,gj->gi", S, np.linalg.solve(K, r[:, :, None])[:, :, 0])
        if n_sim:
            L = np.linalg.cholesky(K)
            z = rng.standard_normal((n_sim, len(idx), n))
            sims[:, idx] = np.einsum("gij,sgj->sgi", L, z)
    return blup, sims


def predictor_lineal(p, d, P_edad, usar_temporada):
    """
    Media del modelo. Escrita una sola vez para que sirva tanto con tensores de
    PyMC (construccion del modelo) como con arrays de numpy (residuos con las
    medias posteriores; el modelo es lineal en los parametros, asi que la media
    posterior del predictor es el predictor evaluado en las medias).
    """
    mu = p["intercepto"] + p["nivel_pos"][d["pos_idx"]]
    curva = (P_edad * (p["b_edad"][None, :] + p["dev_edad"][d["pos_idx"], :])).sum(axis=1)
    mu = mu + curva
    mu = mu + d["X_ctx"] @ p["b_ctx"] + d["X_rend"] @ p["b_rend"] + d["X_atr"] @ p["b_atr"]
    if "b_mun" in p:
        mu = mu + d["X_mun"] @ p["b_mun"]
    mu = mu + p["alfa"][d["jug_idx"]]
    if usar_temporada:
        mu = mu + p["gamma"][d["temp_idx"]]
    return mu


def pt_zeros(n):
    import pytensor.tensor as pt
    return pt.zeros(n)


def construir_modelo(d, meta, grado_edad, temporada, verosimilitud, mundlak=False, ar1=False):
    import pymc as pm

    n_pos = len(meta["posiciones"])
    n_jug = meta["n_jugadores"]
    n_temp = len(meta["temporadas"])
    P_edad = potencias_edad(d["edad"], grado_edad)
    usar_temporada = temporada == "rw"

    with pm.Model() as modelo:
        intercepto = pm.Normal("intercepto", 0.0, 2.0)
        sigma_nivel = pm.HalfNormal("sigma_nivel_pos", 0.5)
        nivel_raw = pm.Normal("nivel_pos_raw", 0.0, 1.0, shape=n_pos)
        # Suma cero entre posiciones: sin esto `intercepto` y `nivel_pos` se pueden
        # desplazar en sentido contrario sin cambiar la verosimilitud (no identificables).
        # `intercepto` pasa a ser el nivel medio entre posiciones; las predicciones no cambian.
        nivel_pos = pm.Deterministic("nivel_pos", sigma_nivel * (nivel_raw - nivel_raw.mean()))

        b_edad = pm.Normal("b_edad", 0.0, 0.5, shape=grado_edad)
        sigma_dev = pm.HalfNormal("sigma_dev_edad", 0.5, shape=grado_edad)
        dev_raw = pm.Normal("dev_edad_raw", 0.0, 1.0, shape=(n_pos, grado_edad))
        dev_edad = pm.Deterministic("dev_edad", dev_raw * sigma_dev[None, :])

        b_ctx = pm.Normal("b_ctx", 0.0, 0.5, shape=d["X_ctx"].shape[1])
        b_rend = pm.Normal("b_rend", 0.0, 0.5, shape=d["X_rend"].shape[1])
        b_atr = pm.Normal("b_atr", 0.0, 0.5, shape=d["X_atr"].shape[1])

        sigma_alfa = pm.HalfNormal("sigma_alfa", 1.0)
        if ar1:
            if verosimilitud != "normal":
                raise SystemExit("--ar1 solo esta implementado con verosimilitud normal.")
            alfa = pt_zeros(n_jug)  # el efecto de jugador se integra en la covarianza (mas abajo)
        else:
            alfa_raw = pm.Normal("alfa_raw", 0.0, 1.0, shape=n_jug)
            alfa = pm.Deterministic("alfa", sigma_alfa * alfa_raw)

        params = {
            "intercepto": intercepto, "nivel_pos": nivel_pos, "b_edad": b_edad, "dev_edad": dev_edad,
            "b_ctx": b_ctx, "b_rend": b_rend, "b_atr": b_atr, "alfa": alfa,
        }
        if mundlak:
            params["b_mun"] = pm.Normal("b_mun", 0.0, 0.5, shape=d["X_mun"].shape[1])
        if usar_temporada:
            sigma_rw = pm.HalfNormal("sigma_rw", 0.1)
            pasos = pm.Normal("pasos_rw", 0.0, 1.0, shape=n_temp - 1)
            camino = pm.math.concatenate([pm.math.zeros(1), pm.math.cumsum(sigma_rw * pasos)])
            gamma = pm.Deterministic("gamma", camino - camino.mean())
            params["gamma"] = gamma

        mu = predictor_lineal(params, d, P_edad, usar_temporada)
        sigma_eps = pm.HalfNormal("sigma_eps", 1.0)
        if ar1:
            # Verosimilitud marginal por jugador: y_i ~ N(mu_i, sigma_alfa^2 11' + sigma_ar^2 R(rho) + sigma_eps^2 I),
            # con R(rho)[s,t] = rho^|s-t| (brecha en temporadas; admite huecos). Sin variables latentes por fila.
            sigma_ar = pm.HalfNormal("sigma_ar", 0.5)
            rho = pm.Beta("rho", 2.0, 2.0)
            for n, idx, anios in grupos_por_jugador(d["jug_idx"], d["temp_idx"], meta["temporadas"]):
                cov = covarianza_ar1(anios, sigma_alfa, sigma_ar, rho, sigma_eps)
                pm.MvNormal(f"y_{n}", mu=mu[idx], cov=cov, observed=d["y"][idx])
        elif verosimilitud == "t":
            nu = pm.Gamma("nu", alpha=2.0, beta=0.1)
            pm.StudentT("y", nu=nu, mu=mu, sigma=sigma_eps, observed=d["y"])
        else:
            pm.Normal("y", mu=mu, sigma=sigma_eps, observed=d["y"])
    return modelo, P_edad, usar_temporada


def medias_posteriores(idata, usar_temporada, n_jugadores=None):
    post = idata.posterior
    def m(nombre):
        return post[nombre].mean(dim=("chain", "draw")).to_numpy()
    p = {k: m(k) for k in ("intercepto", "nivel_pos", "b_edad", "dev_edad", "b_ctx", "b_rend", "b_atr")}
    # con --ar1 el efecto de jugador se integra (verosimilitud marginal) y no hay `alfa` muestreado
    p["alfa"] = m("alfa") if "alfa" in post else np.zeros(n_jugadores)
    if "b_mun" in post:
        p["b_mun"] = m("b_mun")
    if usar_temporada:
        p["gamma"] = m("gamma")
    return p


# ---------------------------------------------------------------------------
# Diagnosticos
# ---------------------------------------------------------------------------

def prueba_wooldridge(df_u, col_u="u"):
    """
    Prueba de correlacion serial para paneles con efecto de jugador (Wooldridge, 2002).
    `col_u` es el residuo SIN restar alfa_i (u = alfa_i + eps_it). Se regresa
    (u_t - u_{t-1}) sobre (u_{t-1} - u_{t-2}) sin constante, con temporadas
    consecutivas: alfa_i se cancela en las diferencias. Si eps es i.i.d. la
    pendiente es -0.5; mas cerca de 0 o positiva indica autocorrelacion positiva
    (rho implicado ~ 1 + 2*pendiente, en un AR(1) estacionario). Error estandar
    agrupado por jugador.

    NO se usa la correlacion simple del residuo con alfa_i restado: con pocas
    filas por jugador ese residuo queda negativamente correlacionado por
    construccion (alfa_i absorbe el promedio del jugador), aunque no haya
    dependencia temporal.
    """
    d = df_u[[COL_JUGADOR, COL_TEMPORADA, col_u]]
    clave = [COL_JUGADOR, COL_TEMPORADA]
    u1 = d.assign(**{COL_TEMPORADA: d[COL_TEMPORADA] + 1}).rename(columns={col_u: "u1"})
    u2 = d.assign(**{COL_TEMPORADA: d[COL_TEMPORADA] + 2}).rename(columns={col_u: "u2"})
    t = d.merge(u1, on=clave).merge(u2, on=clave)
    vacio = {"tripletas": int(len(t)), "jugadores": int(t[COL_JUGADOR].nunique()),
             "pendiente": np.nan, "se_agrupado": np.nan, "z_contra_menos_0.5": np.nan, "rho_implicado": np.nan}
    if len(t) < 30:
        return vacio
    dy = (t[col_u] - t["u1"]).to_numpy()
    dx = (t["u1"] - t["u2"]).to_numpy()
    beta = float((dx * dy).sum() / (dx ** 2).sum())
    e = dy - beta * dx
    por_jugador = pd.Series(dx * e).groupby(t[COL_JUGADOR].to_numpy()).sum()
    se = float(np.sqrt((por_jugador ** 2).sum()) / (dx ** 2).sum())
    return {**vacio, "pendiente": beta, "se_agrupado": se,
            "z_contra_menos_0.5": (beta + 0.5) / se, "rho_implicado": 1 + 2 * beta}


def resumen_residuos(df_res, por):
    g = df_res.groupby(por)["residuo"]
    return pd.DataFrame({
        "filas": g.size(), "residuo_medio": g.mean(), "residuo_sd": g.std(),
        "residuo_p05": g.quantile(0.05), "residuo_p95": g.quantile(0.95),
    }).reset_index()


def resumen_compatible(az, idata, var_names):
    """az.summary con intervalo de 94% en arviz 0.x (hdi_prob) y 1.x (ci_prob)."""
    for kw in ("hdi_prob", "ci_prob"):
        try:
            return az.summary(idata, var_names=var_names, **{kw: 0.94})
        except TypeError:
            continue
    return az.summary(idata, var_names=var_names)


def columna(resumen, *candidatas):
    """Primera columna existente (los nombres cambian entre versiones de arviz)."""
    for c in candidatas:
        if c in resumen.columns:
            return c
    return None


def curva_edad_posterior(idata, meta, grado_edad, grilla):
    """Curva de edad (sin intercepto de nivel) por posicion: media y HDI 94% sobre la grilla."""
    post = idata.posterior
    b = post["b_edad"].stack(s=("chain", "draw")).transpose("s", "b_edad_dim_0").to_numpy()
    dev = post["dev_edad"].stack(s=("chain", "draw")).transpose("s", "dev_edad_dim_0", "dev_edad_dim_1").to_numpy()
    niv = post["nivel_pos"].stack(s=("chain", "draw")).transpose("s", "nivel_pos_dim_0").to_numpy()
    P = potencias_edad(grilla, grado_edad)
    salida = {}
    for k, pos in enumerate(meta["posiciones"]):
        coef = b + dev[:, k, :]                  # (s, grado)
        curva = coef @ P.T + niv[:, [k]]         # (s, grilla)
        salida[pos] = (curva.mean(axis=0), np.percentile(curva, 3, axis=0), np.percentile(curva, 97, axis=0))
    return salida


def graficar_curva_edad(curvas, grilla, ruta):
    fig, ax = plt.subplots(figsize=(8, 5))
    colores = [estilo.COLOR_PRINCIPAL, estilo.COLOR_SECUNDARIO, "#0b0b0b", estilo.COLOR_NEUTRO]
    for (pos, (m, lo, hi)), c in zip(curvas.items(), colores * 2):
        ax.plot(grilla, m, label=pos, color=c)
        ax.fill_between(grilla, lo, hi, color=c, alpha=0.15)
    ax.set_xlabel("Edad")
    ax.set_ylabel("Efecto en log(valor) (nivel + curva)")
    ax.set_title("Curva de edad por posicion (media y HDI 94%)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(ruta, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main(argv=None):
    parser = argparse.ArgumentParser(description="m02: modelo base jerarquico (PyMC).")
    parser.add_argument("--rapido", action="store_true", help="500 tune / 500 draws / 2 cadenas (prueba de humo).")
    parser.add_argument("--temporada", choices=["ninguno", "rw"], default="ninguno")
    parser.add_argument("--verosimilitud", choices=["normal", "t"], default="normal")
    parser.add_argument("--grado-edad", type=int, default=2)
    parser.add_argument("--mundlak", action="store_true",
                        help="Agrega el promedio por jugador de contexto y rendimiento (efecto dentro vs. entre).")
    parser.add_argument("--ar1", action="store_true",
                        help="Agrega un error AR(1) por jugador (autocorrelacion serial; Wooldridge dio rho ~0.94).")
    parser.add_argument("--etiqueta", default=None, help="Nombre de la corrida (por defecto segun las opciones).")
    parser.add_argument("--companieros-previo", action="store_true", dest="companieros_previo",
                        help="Reemplaza companieros_valor_promedio por la version sin fuga (plantel de la temporada anterior; "
                             "requiere d10_construir_companieros_previo.py).")
    parser.add_argument("--companieros-log", action="store_true", dest="companieros_log",
                        help="Usa log(euros) de companieros_valor_promedio (antes de estandarizar) en vez de la variable cruda.")
    parser.add_argument("--solo-minutos-solidos", action="store_true", dest="solo_minutos_solidos",
                        help="Solo filas con >= --umbral-minutos minutos (igual que m03).")
    parser.add_argument("--umbral-minutos", type=float, default=450.0, dest="umbral_minutos")
    parser.add_argument("--solo-datos-completos", action="store_true", dest="solo_datos_completos",
                        help="Saca las filas sin edad de debut o sin goles recibidos confiables (igual que m03).")
    parser.add_argument("--solo-con-reputacion", action="store_true", dest="solo_con_reputacion",
                        help="Se queda solo con las filas con reputacion_vendedor (punto 1 / m06), igual que m03. Usar con "
                             "--extension reputacion_vendedor para ver el coeficiente.")
    parser.add_argument("--excluir-temporadas", type=int, nargs="+", default=[], dest="excluir_temporadas",
                        help="Saca las filas de esas temporadas (igual que m03), ej. --excluir-temporadas 2013 2014 2015.")
    parser.add_argument("--sin-porteros", action="store_true", dest="sin_porteros",
                        help="P1 del punto 3: saca a los arqueros antes de armar el modelo (se recalculan estandarizaciones, Mundlak y posiciones).")
    parser.add_argument("--solo-porteros", action="store_true", dest="solo_porteros",
                        help="P2 del punto 3: se queda solo con los arqueros (muestra chica; con grupos de posicion de un solo nivel).")
    parser.add_argument("--extension", nargs="+", default=[], dest="extension",
                        help="Paquetes de nl04 que se agregan al bloque de atributos (28/11/2026), p. ej. pos_x_rend para ver los "
                             "coeficientes de rendimiento por posicion (punto 3, P3 / H2). Aparecen en el bloque 'atributos' de la tabla.")
    parser.add_argument("--objetivo-aceptacion", type=float, default=0.9)
    parser.add_argument("--draws", type=int, default=None, help="Draws por cadena (por defecto 1000; 500 con --rapido).")
    parser.add_argument("--tune", type=int, default=None, help="Iteraciones de adaptacion (por defecto 1000; 500 con --rapido).")
    parser.add_argument("--cadenas", type=int, default=None, help="Cadenas (por defecto 4; 2 con --rapido).")
    parser.add_argument("--muestreador", choices=["pymc", "nutpie"], default="pymc",
                        help="nutpie no necesita compilador C++ (usa numba) y suele ser mucho mas rapido.")
    args, _ = parser.parse_known_args(argv)

    import arviz as az
    import pymc as pm
    import e08_poblacion_por_capa as e08

    global COMPANIEROS_LOG
    COMPANIEROS_LOG = bool(args.companieros_log)

    estilo.aplicar_estilo()
    etiqueta = args.etiqueta or f"base_{args.temporada}_{args.verosimilitud}_g{args.grado_edad}" + ("_mun" if args.mundlak else "") \
        + ("_comp_prev" if args.companieros_previo else "") + ("_comp_log" if args.companieros_log else "") + (f"_min{int(args.umbral_minutos)}" if args.solo_minutos_solidos else "") + ("_sinporteros" if args.sin_porteros else "") + ("_soloporteros" if args.solo_porteros else "") + ("_completos" if args.solo_datos_completos else "") + ("_conrep" if args.solo_con_reputacion else "") + ("_sin" + "_".join(map(str, args.excluir_temporadas)) if args.excluir_temporadas else "") + ("_ext_" + "_".join(args.extension) if args.extension else "") + ("_ar1" if args.ar1 else "")
    ruta_reports = config.ruta_reports_script(Path(__file__).stem)
    ruta_figuras = config.ruta_figuras_script(Path(__file__).stem)
    ruta_traza = config.REPO_ROOT / "outputs" / "modelado" / Path(__file__).stem
    ruta_traza.mkdir(parents=True, exist_ok=True)

    dataset = e08.cargar_dataset_modelado()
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
    if args.sin_porteros and args.solo_porteros:
        raise SystemExit("--sin-porteros y --solo-porteros son excluyentes.")
    if args.sin_porteros or args.solo_porteros:
        n_antes, j_antes = len(dataset), dataset[COL_JUGADOR].nunique()
        es_arquero = dataset[COL_POSICION].astype(str).str.lower().eq("arquero")
        dataset = dataset[es_arquero] if args.solo_porteros else dataset[~es_arquero]
        print(f"{'Solo porteros' if args.solo_porteros else 'Sin porteros'}: {len(dataset)} de {n_antes} filas del dataset "
              f"({dataset[COL_JUGADOR].nunique()} de {j_antes} jugadores), antes de los demas filtros.")
    d, meta = preparar_datos(dataset)
    if args.solo_minutos_solidos:
        import m03_contraste_h1 as m03
        n0 = len(d["y"])
        d, meta, _ = m03.filtrar_minutos_solidos(d, meta, args.umbral_minutos)
        print(f"Minutos solidos (>= {args.umbral_minutos:.0f}): quedan {len(d['y'])} de {n0} filas y {meta['n_jugadores']} jugadores.")
    if args.solo_datos_completos:
        import m03_contraste_h1 as m03
        n0 = len(d["y"])
        d, meta, _ = m03.filtrar_datos_completos(d, meta)
        print(f"Datos completos (edad de debut y goles recibidos confiables): quedan {len(d['y'])} de {n0} filas y {meta['n_jugadores']} jugadores.")
    if args.solo_con_reputacion:
        import m03_contraste_h1 as m03
        n0 = len(d["y"])
        d, meta, _ = m03.filtrar_con_reputacion(d, meta)
        print(f"Solo con reputacion del vendedor: quedan {len(d['y'])} de {n0} filas y {meta['n_jugadores']} jugadores.")
    if args.excluir_temporadas:
        import m03_contraste_h1 as m03
        n0 = len(d["y"])
        df_previo = d["df"]
        d, meta, mascara_t = m03.filtrar_temporadas(d, meta, args.excluir_temporadas)
        d["df"] = df_previo.iloc[np.flatnonzero(mascara_t)].reset_index(drop=True)  # para los residuos
        print(f"Sin las temporadas {args.excluir_temporadas}: quedan {len(d['y'])} de {n0} filas y {meta['n_jugadores']} jugadores.")
    if args.extension:
        sys.path.insert(0, str(_RAIZ_SCRIPTS / "modelo_no_lineal"))
        import nl04_extensiones_bayesianas as nl04
        invalidos = [q for q in args.extension if q not in nl04.PAQUETES_TODOS]
        if invalidos:
            raise SystemExit(f"Paquetes de --extension no validos: {invalidos}. Opciones: {list(nl04.PAQUETES_TODOS)}")
        X_ext, nombres_ext = nl04.construir_extensiones(d, meta, args.extension)
        d = nl04.con_extension(d, X_ext)
        meta = dict(meta)
        meta["cols_atr"] = list(meta["cols_atr"]) + nombres_ext
        print(f"Extension {args.extension}: {len(nombres_ext)} columnas nuevas en el bloque de atributos.")
    modelo, P_edad, usar_temporada = construir_modelo(d, meta, args.grado_edad, args.temporada, args.verosimilitud, mundlak=args.mundlak, ar1=args.ar1)

    tune, draws, chains = (500, 500, 2) if args.rapido else (1000, 1000, 4)
    tune = args.tune or tune
    draws = args.draws or draws
    chains = args.cadenas or chains
    print(f"\nMuestreo ({etiqueta}, {args.muestreador}): {chains} cadenas x ({tune} tune + {draws} draws)...")
    with modelo:
        kw_muestreo = {"nuts_sampler": "nutpie"} if args.muestreador == "nutpie" else {}
        idata = pm.sample(
            draws=draws, tune=tune, chains=chains, target_accept=args.objetivo_aceptacion,
            random_seed=SEMILLA, **kw_muestreo,
        )
        try:
            idata = pm.compute_log_likelihood(idata, model=modelo, progressbar=False)
        except Exception as exc:  # sin log-verosimilitud no hay LOO, pero el resto sigue
            print(f"AVISO: no se pudo calcular la log-verosimilitud ({type(exc).__name__}: {exc}).")

    # --- Convergencia -------------------------------------------------------
    sin_alfa = [v for v in idata.posterior.data_vars if not v.startswith("alfa") and not v.endswith("_raw")]
    resumen = resumen_compatible(az, idata, sin_alfa)
    resumen.to_csv(ruta_reports / f"{etiqueta}_resumen_parametros.csv")
    divergencias = int(idata.sample_stats["diverging"].sum())
    c_rhat = columna(resumen, "r_hat", "rhat")
    c_ess = columna(resumen, "ess_bulk")
    rhat_max = float(resumen[c_rhat].max()) if c_rhat else float("nan")
    ess_min = float(resumen[c_ess].min()) if c_ess else float("nan")
    print(f"\nConvergencia: R-hat max = {rhat_max:.3f}, ESS bulk min = {ess_min:.0f}, divergencias = {divergencias}")
    if rhat_max > 1.01 or divergencias > 0 or ess_min < 400:
        print("  ATENCION: la corrida no cumple los umbrales (R-hat <= 1.01, ESS >= 400, 0 divergencias). "
              "No interpretar los coeficientes sin revisar.")
    with pd.option_context("display.width", 200, "display.float_format", "{:,.3f}".format):
        print(resumen.to_string())

    # --- Coeficientes con nombre (escala: log del valor por 1 desvio de la variable) ------
    post_c = idata.posterior
    filas_c = []
    for bloque, var_post, nombres in (("contexto", "b_ctx", meta["cols_ctx"]), ("rendimiento", "b_rend", meta["cols_rend"]),
                                      ("atributos", "b_atr", meta["cols_atr"]), ("mundlak_dif_entre_dentro", "b_mun", meta["cols_mun"])):
        if var_post not in post_c:
            continue
        x = post_c[var_post].stack(s=("chain", "draw")).transpose("s", ...).to_numpy()
        for j, nombre in enumerate(nombres):
            lo, hi = np.percentile(x[:, j], [3, 97])
            filas_c.append({"bloque": bloque, "variable": nombre, "media": x[:, j].mean(), "desvio": x[:, j].std(ddof=1),
                            "p3": lo, "p97": hi, "excluye_cero": bool(lo > 0 or hi < 0)})
    tabla_c = pd.DataFrame(filas_c)
    tabla_c.to_csv(ruta_reports / f"{etiqueta}_coeficientes_nombrados.csv", index=False)
    print("\nCoeficientes (bloque, variable, media, desvio, intervalo 94 %); 'dentro' = efecto dentro del jugador si hay Mundlak:")
    with pd.option_context("display.width", 200, "display.float_format", "{:,.3f}".format):
        print(tabla_c.to_string(index=False))

    # --- Mundlak: efecto dentro vs. entre jugadores (solo con --mundlak) ---------------
    if args.mundlak:
        post = idata.posterior
        b_c = post["b_ctx"].stack(s=("chain", "draw")).transpose("s", ...).to_numpy()
        b_m = post["b_mun"].stack(s=("chain", "draw")).transpose("s", ...).to_numpy()
        filas_mun = []
        for k, nombre in enumerate(meta["cols_ctx"]):  # las primeras columnas de b_mun son las de contexto
            dentro, dif = b_c[:, k], b_m[:, k]
            lo, hi = np.percentile(dif, [3, 97])
            filas_mun.append({
                "variable": nombre,
                "efecto_dentro": dentro.mean(), "dentro_lo": np.percentile(dentro, 3), "dentro_hi": np.percentile(dentro, 97),
                "dif_entre_menos_dentro": dif.mean(), "dif_lo": lo, "dif_hi": hi,
                "efecto_entre": (dentro + dif).mean(), "dif_excluye_cero": bool(lo > 0 or hi < 0),
            })
        tabla_mun = pd.DataFrame(filas_mun)
        tabla_mun.to_csv(ruta_reports / f"{etiqueta}_mundlak_contexto.csv", index=False)
        print("\nMundlak (contexto): efecto DENTRO del jugador vs. diferencia con el efecto ENTRE jugadores:")
        with pd.option_context("display.width", 200, "display.float_format", "{:,.3f}".format):
            print(tabla_mun.to_string(index=False))

    # --- Ajuste: LOO ----------------------------------------------------------
    diag = {"etiqueta": etiqueta, "filas": len(d["y"]), "jugadores": meta["n_jugadores"],
            "rhat_max": rhat_max, "ess_bulk_min": ess_min, "divergencias": divergencias}
    try:
        loo = az.loo(idata)
        diag["elpd_loo"] = float(loo.elpd)
        diag["se_elpd_loo"] = float(loo.se)
        diag["p_loo"] = float(loo.p)
        pareto = np.asarray(loo.pareto_k)
        diag["pareto_k_gt_0.7"] = int((pareto > 0.7).sum())
        print(f"\nLOO: elpd = {diag['elpd_loo']:.1f} (SE {diag['se_elpd_loo']:.1f}), p_loo = {diag['p_loo']:.0f}, "
              f"Pareto-k > 0.7 en {diag['pareto_k_gt_0.7']} filas ({diag['pareto_k_gt_0.7'] / len(pareto):.1%})")
        if diag["pareto_k_gt_0.7"] / len(pareto) > 0.05:
            print("  NOTA: muchas filas con Pareto-k alto. Es esperable con muchos jugadores de una sola fila "
                  "(sacar la fila cambia mucho alfa_i): el LOO por fila no es confiable para comparar modelos. "
                  "Usar validacion cruzada agrupada por jugador (K-fold por player_id).")
    except Exception as exc:  # LOO depende de la version de arviz: no debe tirar abajo la corrida
        print(f"\nAVISO: no se pudo calcular LOO ({type(exc).__name__}: {exc}).")

    # --- Residuos ---------------------------------------------------------------
    p_medias = medias_posteriores(idata, usar_temporada, meta["n_jugadores"])
    mu_hat = predictor_lineal(p_medias, d, P_edad, usar_temporada)
    df_res = d["df"][[COL_JUGADOR, COL_TEMPORADA, COL_POSICION, COL_EDAD]].copy()
    df_res["residuo"] = d["y"] - mu_hat
    sim_wool = None
    if args.ar1:
        # Con --ar1 no hay alfa muestreado: mu_hat es solo la parte fija. El residuo se calcula restando
        # tambien el mejor predictor de la parte aleatoria (efecto de jugador + AR), y u = y - parte fija.
        p_ar = {k: float(idata.posterior[k].mean()) for k in ("rho", "sigma_ar", "sigma_alfa", "sigma_eps")}
        print(f"\nParametros del error (medias): rho = {p_ar['rho']:.3f}, sigma_ar = {p_ar['sigma_ar']:.3f}, "
              f"sigma_alfa = {p_ar['sigma_alfa']:.3f}, sigma_eps = {p_ar['sigma_eps']:.3f}")
        grupos = grupos_por_jugador(d["jug_idx"], d["temp_idx"], meta["temporadas"])
        blup, sims = efectos_aleatorios_ar1(p_ar, grupos, d["y"] - mu_hat, len(d["y"]), np.random.default_rng(SEMILLA), 30)
        df_res["residuo"] = d["y"] - mu_hat - blup
        pend_sim = []
        for k in range(sims.shape[0]):
            tmp = df_res[[COL_JUGADOR, COL_TEMPORADA]].copy()
            tmp["u"] = sims[k]
            pend_sim.append(prueba_wooldridge(tmp)["pendiente"])
        sim_wool = (float(np.nanmean(pend_sim)), float(np.nanstd(pend_sim)))
    por_temp = resumen_residuos(df_res, COL_TEMPORADA)
    por_pos = resumen_residuos(df_res, COL_POSICION)
    por_temp.to_csv(ruta_reports / f"{etiqueta}_residuos_por_temporada.csv", index=False)
    por_pos.to_csv(ruta_reports / f"{etiqueta}_residuos_por_posicion.csv", index=False)
    df_res["u"] = d["y"] - (mu_hat - p_medias["alfa"][d["jug_idx"]])  # residuo + alfa_i
    ac = prueba_wooldridge(df_res)
    pd.DataFrame([ac]).to_csv(ruta_reports / f"{etiqueta}_autocorrelacion_residual.csv", index=False)
    diag["residuo_sd"] = float(df_res["residuo"].std())
    diag.update({f"wooldridge_{k}": v for k, v in ac.items()})
    if sim_wool is not None:
        diag["wooldridge_pendiente_simulada"] = sim_wool[0]
        print(f"\nWooldridge con --ar1: pendiente observada de y - parte fija = {ac['pendiente']:.3f}; la que implica el modelo "
              f"ajustado (30 simulaciones) = {sim_wool[0]:.3f} (sd {sim_wool[1]:.3f}). Si coinciden, el modelo reproduce la autocorrelacion.")
    pd.DataFrame([diag]).to_csv(ruta_reports / f"{etiqueta}_diagnosticos.csv", index=False)

    print("\nResiduos por temporada (media, sd):")
    with pd.option_context("display.width", 200, "display.float_format", "{:,.3f}".format):
        print(por_temp[[COL_TEMPORADA, "filas", "residuo_medio", "residuo_sd"]].to_string(index=False))
        print("\nResiduos por posicion:")
        print(por_pos[[COL_POSICION, "filas", "residuo_medio", "residuo_sd"]].to_string(index=False))
    print(f"\nPrueba de correlacion serial de Wooldridge (punto 9, paso 1): {ac['tripletas']} tripletas de "
          f"temporadas consecutivas, {ac['jugadores']} jugadores.")
    if not np.isnan(ac["pendiente"]):
        print(f"  pendiente = {ac['pendiente']:.3f} (SE {ac['se_agrupado']:.3f}); sin autocorrelacion deberia ser -0.5 "
              f"(z contra -0.5 = {ac['z_contra_menos_0.5']:.1f}); rho implicado ~ {ac['rho_implicado']:.2f}.")
    else:
        print("  muy pocas tripletas para estimarla en esta capa: correrla sobre la capa 1 (m05).")

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.axhline(0, color=estilo.COLOR_NEUTRO)
    ax.errorbar(por_temp[COL_TEMPORADA], por_temp["residuo_medio"],
                yerr=por_temp["residuo_sd"] / np.sqrt(por_temp["filas"]) * 1.96,
                fmt="o-", color=estilo.COLOR_PRINCIPAL)
    ax.set_xlabel("Temporada")
    ax.set_ylabel("Residuo medio (IC 95% aprox.)")
    ax.set_title("Residuo medio por temporada")
    fig.tight_layout()
    fig.savefig(ruta_figuras / f"{etiqueta}_residuos_temporada.png", dpi=150)
    plt.close(fig)

    # --- Curva de edad -------------------------------------------------------------
    grilla = np.linspace(max(15.0, np.floor(d["edad"].min())), min(23.0, np.ceil(d["edad"].max())), 60)
    curvas = curva_edad_posterior(idata, meta, args.grado_edad, grilla)
    graficar_curva_edad(curvas, grilla, ruta_figuras / f"{etiqueta}_curva_edad.png")

    # --- Posterior predictive (submuestreado para no llenar la memoria) -------------
    if args.ar1:
        print("\n(--ar1: se omite el posterior predictive check; la verosimilitud es por jugador y no hay variable `y`.)")
    else:
        sub = idata.posterior.isel(draw=slice(0, None, max(1, draws // 100)))
        with modelo:
            ppc = pm.sample_posterior_predictive(sub, var_names=["y"], random_seed=SEMILLA, progressbar=False)
        sim = ppc.posterior_predictive["y"].stack(s=("chain", "draw")).to_numpy()  # (filas, s)
        fig, ax = plt.subplots(figsize=(8, 4.5))
        bins = np.linspace(d["y"].min() - 1, d["y"].max() + 1, 60)
        for j in range(min(sim.shape[1], 40)):
            ax.hist(sim[:, j], bins=bins, histtype="step", color=estilo.COLOR_NEUTRO, alpha=0.6)
        ax.hist(d["y"], bins=bins, histtype="step", color=estilo.COLOR_SECUNDARIO, linewidth=2, label="observado")
        ax.set_xlabel("log(valor) centrado")
        ax.set_title("Posterior predictive check (gris = simulaciones)")
        ax.legend()
        fig.tight_layout()
        fig.savefig(ruta_figuras / f"{etiqueta}_ppc.png", dpi=150)
        plt.close(fig)

    # --- Guardado --------------------------------------------------------------------
    try:
        idata.to_netcdf(ruta_traza / f"{etiqueta}.nc")
    except Exception as exc:
        import pickle
        print(f"AVISO: no se pudo guardar .nc ({type(exc).__name__}); falta quiza `uv add h5netcdf`. Se guarda en pickle.")
        with open(ruta_traza / f"{etiqueta}.pkl", "wb") as f:
            pickle.dump(idata, f)
    with open(ruta_traza / f"{etiqueta}_escalas.json", "w", encoding="utf-8") as f:
        json.dump({k: v for k, v in meta.items()}, f, ensure_ascii=False, indent=2)

    print(f"\nListo. Tablas en {ruta_reports}, figuras en {ruta_figuras}, traza en {ruta_traza}.")
    return idata


if __name__ == "__main__":
    main()
