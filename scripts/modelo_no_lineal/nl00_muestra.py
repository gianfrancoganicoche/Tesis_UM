"""
nl00 (28/11/2026): carga de la MUESTRA FINAL para los scripts no lineales (nl01, nl02, nl02b).

POR QUE EXISTE: nl01 y nl02 se escribieron antes de fijar el modelo final y leian el dataset sin filtros. La
comparacion con el boosting y el random forest tiene que hacerse sobre las mismas filas del modelo final:
solo 450 minutos o mas, compañeros sin fuga (plantel de la temporada anterior) y sin filas de datos
incompletos. Este modulo aplica EXACTAMENTE los mismos pasos y en el mismo orden que m03_contraste_h1.py
(reutiliza sus funciones), de modo que las filas coinciden con las del contraste de H1.

Sin ninguna de las opciones, devuelve lo mismo que antes: m02.preparar_datos(e08.cargar_dataset_modelado()).

USO (en el parser del script):
    import nl00_muestra as nl00
    nl00.agregar_argumentos(parser)
    ...
    d, meta = nl00.cargar_muestra(args)
"""

import sys
from pathlib import Path

import pandas as pd

_RAIZ_SCRIPTS = Path(__file__).resolve().parents[1]  # scripts/
for _carpeta in ("config", "dataset", "eda", "diagnosticos", "modelado", "modelo_no_lineal"):
    sys.path.insert(0, str(_RAIZ_SCRIPTS / _carpeta))


def agregar_argumentos(parser):
    """Mismas opciones (y mismos nombres) que m03_contraste_h1.py para definir la muestra."""
    parser.add_argument("--companieros-previo", action="store_true", dest="companieros_previo",
                        help="Compañeros sin fuga: valor del plantel de la temporada anterior (d10).")
    parser.add_argument("--companieros-log", action="store_true", dest="companieros_log",
                        help="log(euros) de companieros_valor_promedio antes de estandarizar (ver m02.COMPANIEROS_LOG).")
    parser.add_argument("--solo-minutos-solidos", action="store_true", dest="solo_minutos_solidos",
                        help="Solo filas con minutos >= --umbral-minutos (450).")
    parser.add_argument("--umbral-minutos", type=float, default=450.0, dest="umbral_minutos")
    parser.add_argument("--solo-datos-completos", action="store_true", dest="solo_datos_completos",
                        help="Saca las filas sin edad de debut o goles recibidos confiables.")
    parser.add_argument("--excluir-descubrimiento", nargs="?", const="fila", choices=["fila", "jugador"], default=None,
                        dest="excluir_descubrimiento", help="T52: saca los casos de descubrimiento (ver m03).")
    parser.add_argument("--factor-descubrimiento", type=float, default=20.0, dest="factor_descubrimiento")
    parser.add_argument("--excluir-temporadas", type=int, nargs="+", default=[], dest="excluir_temporadas",
                        help="Temporadas a sacar (robustez).")


def cargar_muestra(args, verbose=True):
    """Devuelve (d, meta) con la muestra definida por las opciones de `agregar_argumentos`."""
    import config
    import e08_poblacion_por_capa as e08
    import m02_modelo_base as m02
    import m03_contraste_h1 as m03

    dataset = e08.cargar_dataset_modelado()
    if getattr(args, "companieros_previo", False):
        candidatos = sorted(config.RUTA_DATOS_PROCESSED.glob("companieros_previo_*.csv"))
        if not candidatos:
            raise SystemExit("No hay data/processed/companieros_previo_*.csv: correr scripts/dataset/d10_construir_companieros_previo.py.")
        previo = pd.read_csv(candidatos[-1])
        print(f"Companieros sin fuga: {candidatos[-1].name}")
        dataset = dataset.rename(columns={"companieros_valor_promedio": "companieros_valor_promedio_misma_temp"})
        dataset = dataset.merge(previo[["player_id", "season", "companieros_valor_previo"]],
                                on=["player_id", "season"], how="left")
        dataset["companieros_valor_promedio"] = dataset["companieros_valor_previo"]
    m02.COMPANIEROS_LOG = bool(getattr(args, "companieros_log", False))
    d, meta = m02.preparar_datos(dataset, verbose=verbose)
    if getattr(args, "solo_minutos_solidos", False):
        n0 = len(d["y"])
        d, meta, mascara = m03.filtrar_minutos_solidos(d, meta, args.umbral_minutos)
        print(f"Minutos solidos (>= {args.umbral_minutos:.0f}): quedan {int(mascara.sum())} de {n0} filas.")
    if getattr(args, "solo_datos_completos", False):
        n1 = len(d["y"])
        d, meta, mascara = m03.filtrar_datos_completos(d, meta)
        print(f"Datos completos: quedan {int(mascara.sum())} de {n1} filas.")
    if getattr(args, "excluir_descubrimiento", None):
        n2 = len(d["y"])
        d, meta, mascara = m03.filtrar_descubrimiento(d, meta, args.factor_descubrimiento, args.excluir_descubrimiento)
        print(f"Sin casos de descubrimiento (x{args.factor_descubrimiento:g}, {args.excluir_descubrimiento}): quedan {int(mascara.sum())} de {n2} filas.")
    if getattr(args, "excluir_temporadas", []):
        d, meta, mascara = m03.filtrar_temporadas(d, meta, args.excluir_temporadas)
        print(f"Sin las temporadas {args.excluir_temporadas}: quedan {int(mascara.sum())} filas y {meta['n_jugadores']} jugadores.")
    print(f"Muestra: {len(d['y'])} filas y {meta['n_jugadores']} jugadores.")
    return d, meta
