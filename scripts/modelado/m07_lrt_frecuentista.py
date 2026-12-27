"""
m07 (15/12/2026): LRT clasico de H1, como referencia frecuentista del contraste por DeltaELPD (m03).

QUE HACE: ajusta por maxima verosimilitud (ML, no REML, porque se comparan modelos con distintos efectos
fijos) una version frecuentista del modelo final, sobre la MISMA muestra (se carga con nl00):

    log_valor_it = posicion + curva_edad x posicion + temporada (dummies) + contexto_it + rendimiento_it
                 + atributos_i + promedios de Mundlak + alfa_i + eps_it,   alfa_i ~ N(0, sigma_alfa^2)

y corre dos contrastes:
  1. H1 total:  sin contexto NI sus promedios por jugador  (analogo a `sin_ctx` en m03).
  2. H1 dentro: sin contexto, CON sus promedios por jugador (analogo a `sin_ctx_dentro` en m03).

DIFERENCIAS CON EL MODELO BAYESIANO: dummies de temporada en lugar del camino aleatorio, desvios de la curva
por posicion como efectos fijos (sin encogimiento) y sin priors. Es una corroboracion, no el mismo modelo.

SUPUESTOS: el LRT supone bien especificada la covarianza de los errores. Con el AR(1) encontrado (rho ~ 0,83)
ese supuesto no se cumple, asi que se reporta al lado un test de Wald con errores estandar agrupados por
jugador (robusto a correlacion serial y heterocedasticidad dentro del jugador).

Sin dependencias nuevas (numpy + scipy). Tarda segundos.

USO:
    uv run scripts/modelado/m07_lrt_frecuentista.py

SALIDAS: reports/m07_lrt_frecuentista/lrt_h1.csv
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.special import gammaln, logsumexp
from scipy.stats import chi2

_RAIZ_SCRIPTS = Path(__file__).resolve().parents[1]
for _c in ("config", "dataset", "eda", "diagnosticos", "modelado", "modelo_no_lineal"):
    sys.path.insert(0, str(_RAIZ_SCRIPTS / _c))


def matriz_disenio(d, meta, grado_edad=2):
    import m02_modelo_base as m02

    n_pos, n_temp = len(meta["posiciones"]), len(meta["temporadas"])
    pos = np.eye(n_pos)[d["pos_idx"]]
    P = m02.potencias_edad(d["edad"], grado_edad)
    bloques = [pos] + [pos * P[:, [g]] for g in range(grado_edad)] + [np.eye(n_temp)[d["temp_idx"]][:, 1:]]
    nombres = [f"pos_{p}" for p in meta["posiciones"]]
    nombres += [f"edad{g + 1}_{p}" for g in range(grado_edad) for p in meta["posiciones"]]
    nombres += [f"temp_{t}" for t in meta["temporadas"][1:]]
    for clave, cols in (("X_ctx", "cols_ctx"), ("X_rend", "cols_rend"), ("X_atr", "cols_atr"), ("X_mun", "cols_mun")):
        bloques.append(d[clave])
        nombres += list(meta[cols])
    X = np.column_stack(bloques)
    rango = np.linalg.matrix_rank(X)
    if rango != X.shape[1]:
        raise SystemExit(f"La matriz de disenio no es de rango completo ({rango} de {X.shape[1]}).")
    return X, nombres


def ajustar_ml(y, X, jug):
    """ML de un modelo lineal con intercepto aleatorio por jugador, perfilando en lambda = s_alfa^2 / s_eps^2."""
    N = len(y)
    n = np.bincount(jug).astype(float)
    mX = np.column_stack([np.bincount(jug, weights=X[:, k]) / n for k in range(X.shape[1])])
    my = np.bincount(jug, weights=y) / n

    def resolver(lam):
        theta = 1 - 1 / np.sqrt(1 + n * lam)  # cuasi-diferencia: deja errores esfericos
        Xs = X - (theta[:, None] * mX)[jug]
        ys = y - (theta * my)[jug]
        beta = np.linalg.lstsq(Xs, ys, rcond=None)[0]
        e = ys - Xs @ beta
        s2 = e @ e / N
        ll = -0.5 * (N * np.log(2 * np.pi * s2) + np.log1p(n * lam).sum() + N)
        return ll, beta, s2, Xs, e

    opt = minimize_scalar(lambda t: -resolver(np.exp(t))[0], bounds=(-12, 8), method="bounded",
                          options={"xatol": 1e-9})
    lam = float(np.exp(opt.x))
    ll, beta, s2, Xs, e = resolver(lam)
    A = np.linalg.inv(Xs.T @ Xs)
    scores = np.column_stack([np.bincount(jug, weights=Xs[:, k] * e) for k in range(X.shape[1])])
    J = len(n)
    V = J / (J - 1) * A @ (scores.T @ scores) @ A
    return {"ll": ll, "beta": beta, "V": V, "sigma_alfa": np.sqrt(lam * s2), "sigma_eps": np.sqrt(s2)}


def log10_p_chi2(x, gl):
    """log10 del p-valor. Con gl par usa la forma cerrada, que no se va a -inf con estadisticos muy grandes."""
    if gl % 2 == 0 and x > 0:
        k = np.arange(gl // 2)
        return float((-x / 2 + logsumexp(k * np.log(x / 2) - gammaln(k + 1))) / np.log(10))
    return float(chi2.logsf(x, gl) / np.log(10))


def contrastar(nombre, y, X, nombres, jug, completo, sacar):
    idx = [nombres.index(c) for c in sacar]
    restringido = ajustar_ml(y, np.delete(X, idx, axis=1), jug)
    gl = len(idx)
    lr = 2 * (completo["ll"] - restringido["ll"])
    b = completo["beta"][idx]
    wald = float(b @ np.linalg.solve(completo["V"][np.ix_(idx, idx)], b))
    return {"contraste": nombre, "gl": gl,
            "loglik_restringido": restringido["ll"], "loglik_completo": completo["ll"],
            "LR": lr, "log10_p_LR": log10_p_chi2(lr, gl),
            "Wald_agrupado": wald, "log10_p_Wald": log10_p_chi2(wald, gl)}


def fmt_p(log10_p):
    return f"p = {10 ** log10_p:.3g}" if log10_p > -4 else f"p < 10^{int(np.ceil(log10_p))}"


def main():
    import config
    import nl00_muestra as nl00

    parser = argparse.ArgumentParser(description="m07: LRT frecuentista de H1 sobre la muestra final.")
    nl00.agregar_argumentos(parser)
    parser.set_defaults(companieros_previo=True, solo_minutos_solidos=True, solo_datos_completos=True)
    args = parser.parse_args()

    d, meta = nl00.cargar_muestra(args, verbose=False)
    X, nombres = matriz_disenio(d, meta)
    y, jug = d["y"], d["jug_idx"]
    completo = ajustar_ml(y, X, jug)

    ctx = list(meta["cols_ctx"])
    mun = [f"mun_{c}" for c in ctx if f"mun_{c}" in nombres]
    filas = [contrastar("H1 total (contexto + sus promedios)", y, X, nombres, jug, completo, ctx + mun),
             contrastar("H1 dentro del jugador (solo contexto)", y, X, nombres, jug, completo, ctx)]

    print(f"\nModelo completo: {len(y)} filas, {meta['n_jugadores']} jugadores, {X.shape[1]} efectos fijos, "
          f"sigma_alfa = {completo['sigma_alfa']:.3f}, sigma_eps = {completo['sigma_eps']:.3f}")
    se = np.sqrt(np.diag(completo["V"]))
    print("\nCoeficientes de contexto, efecto dentro del jugador (EE agrupado por jugador):")
    for c in ctx:
        k = nombres.index(c)
        print(f"  {c:<30s} {completo['beta'][k]:+.3f}  (EE {se[k]:.3f})")
    for f in filas:
        print(f"\n{f['contraste']}  [{f['gl']} gl]")
        print(f"  LRT:             {f['LR']:8.1f}   {fmt_p(f['log10_p_LR'])}")
        print(f"  Wald (agrupado): {f['Wald_agrupado']:8.1f}   {fmt_p(f['log10_p_Wald'])}")

    ruta = config.ruta_reports_script(Path(__file__).stem) / ("lrt_h1_comp_log.csv" if getattr(args, "companieros_log", False) else "lrt_h1.csv")
    pd.DataFrame(filas).to_csv(ruta, index=False)
    print(f"\nListo. Tabla en {ruta}")


if __name__ == "__main__":
    main()
