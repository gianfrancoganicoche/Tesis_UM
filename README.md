# Tesis — Trayectoria de valor de mercado de futbolistas jóvenes

Tesis de la Maestría en Data Science (Universidad de Montevideo). Autor: Gianfranco Ganicoche. Tutor: Alan Silberman.

## Descripción

El proyecto busca separar la **calidad individual** de un jugador joven del **efecto de su contexto** (club y liga) al explicar la evolución de su valor de mercado en Transfermarkt.

- **Variable dependiente:** `log_valor_mercado` (valor de mercado en euros, en logaritmo), a nivel jugador-temporada.
- **Metodología:** modelo bayesiano jerárquico, inspirado en Dinsdale & Gallagher (2022) y Säfvenberg et al. (2024). El valor se descompone en:
  - nivel por posición + curva de edad (polinomio de grado 2, con desvíos por posición),
  - variables de contexto de club/liga,
  - variables de rendimiento individual y atributos del jugador,
  - un efecto aleatorio por jugador (α_i) con contracción (*shrinkage*).
  - Efecto temporal γ_t como paseo aleatorio (`--temporada rw`).
  - Error con memoria (`--ar1`): error AR(1) por jugador, integrado jugador por jugador (verosimilitud marginal), porque la prueba de Wooldridge da ρ ≈ 0,94.
  - Chequeo de Mundlak (`--mundlak`): promedios por jugador de las covariables que varían en el tiempo, para separar el efecto dentro del efecto entre jugadores.
- **Hipótesis central (H1):** el contexto de equipo y liga explica varianza significativa del valor de los sub-23 más allá de la curva de edad. Se contrasta comparando modelos con y sin contexto (LOO / ΔELPD, agrupado por jugador).
- **Variante con valor previo:** agrega `log_valor_previo` (último valor registrado antes de la temporada) y `rezago_previo` (antigüedad de esa valuación). No forma parte del modelo base: se priorizaron los errores con memoria (`--ar1`) sobre el rezago, por el sesgo de Nickell.
- **Modelo final (decisiones del 25/11 y 27/11):** solo filas con 450 minutos o más (`--solo-minutos-solidos`), compañeros sin fuga (`--companieros-previo`), sin las filas sin edad de debut o goles recibidos confiables (`--solo-datos-completos`), Mundlak y camino aleatorio de temporada. Quedan 9.182 filas y 5.341 jugadores.

**Datos:** dataset público de Kaggle `davidcariboo/player-scores` (Transfermarkt). El snapshot se congela localmente con `d01`; el resto del pipeline lee solo de esa copia.

## Estado del proyecto

Última actualización: 2026-11-28.

| Bloque | Estado |
|---|---|
| Pipeline de datos (`d01`–`d10`) | Terminado (`d10`: compañeros sin fuga, valor del plantel de la temporada anterior) |
| Análisis exploratorio (`e01`–`e08`) | Terminado |
| Dataset de modelado (`m01`) | Terminado |
| Modelo base (`m02`) | Terminado: efecto de temporada (`--temporada rw`), Mundlak (`--mundlak`), error AR(1) (`--ar1`), filtros de minutos sólidos, datos completos y temporadas (`--solo-minutos-solidos`, `--solo-datos-completos`, `--excluir-temporadas`). El ESS mínimo (~230) corresponde al desvío entre posiciones y no afecta a los coeficientes interpretados. Con `--ar1` no hay LOO ni ΔELPD (hay varias log-verosimilitudes) y los residuos no sirven de diagnóstico |
| Contraste de H1 (`m03`) | Hecho y robusto. Modelo final (450 minutos o más, compañeros sin fuga): +1.783 (56 SE) en total y +254 (26 SE) dentro del jugador. Con datos completos: +1.529 (52) y +227 (24). Desde 2016: +1.350 (48) y +195 (23). Sin 2021: +1.458 (49) y +193 (22). Sin 2019–2021: +1.180 (43) y +129 (18), todo claro. También se repitió sin compañeros, sin fuga, sin 2019–2020 y 2024. `--ar1` también existe en `m03` (validación cruzada con AR(1), más de 10 horas), todavía sin correr |
| Chequeo de Mundlak | Hecho: el efecto de los compañeros entre jugadores (0,8) es mucho mayor que dentro (0,16): los jugadores caros están en clubes ricos. El éxito deportivo tiene el mismo efecto dentro y entre (0,19 y 0,16) |
| Error AR(1) | Hecho en `m02`: ρ = 0,82, casi toda la varianza no explicada es un proceso persistente; los efectos de contexto casi no cambian (compañeros baja ~23 %) |
| Persistencia de los errores (`m05`) | Hecho: el semivariograma de los residuos de efectos fijos ajusta casi perfecto con un AR(1) (ρ = 0,84, pendiente implicada −0,080). El Wooldridge no cierra (observado −0,03) por la asimetría de las tripletas (Sx/Sy = 1,87) y porque los errores son más variables a los 19 años que a los 22. Se mantiene el AR(1); queda opcional que el desvío del AR dependa de la edad |
| Porteros y H2 | Hecho: los porteros se mantienen en el modelo. H2 tiene apoyo en las pendientes de rendimiento por posición (`--mas pos_x_rend`, +49, 3,4 SE) y no en el contexto por posición (−13) |
| Reputación del club vendedor (`m06`) | Hecho (`--mas reputacion_vendedor`, `reputacion_vendedor_wb`, `--solo-con-reputacion`): aporta, sobre todo entre jugadores; se recomienda como extensión y no como parte del modelo base |
| Modelos no lineales (`nl01`–`nl04b`) | Hecho, con corridas completas sobre el modelo final (`nl01`, `nl02`, `nl02b`; ver `scripts/modelo_no_lineal`): sin contexto, el boosting mejora el error de predicción en jugadores nuevos 4,3 % y el random forest 3,0 %. Con contexto la mejora es de ~30 %, pero es el club-temporada que los modelos flexibles reconocen (el lineal no puede), así que no sirve para comparar. Los porcentajes de 7 a 13 % eran de pruebas de humo (ver `entregables/modelo_no_lineal`) |
| Perfiles de jugador e interacción contexto × producción (`clusters_perfiles_jugador`, `nl04c`; exploratorio) | Hecho. K-means sobre rendimiento, edad y posición no encuentra grupos naturales (silueta ≤ 0,16; sin codo; el 71 % de los jugadores con varias filas cambia de perfil), pero el efecto del éxito del club crece con la producción. Contraste formal en el modelo bayesiano (`m03 --mas ctx_x_prod`): ΔELPD +38 a +40 en jugadores nuevos (3,7 SE; 0 divergencias con target_accept 0.99); coeficiente de la interacción +0,076 (94 %: 0,060 a 0,091). El éxito del club pesa +14 % del valor con producción baja (p10) y +34 % con alta (p90). Valor de compañeros × producción: sin diferencia clara. Hipótesis surgida de los mismos datos: se presenta como hallazgo exploratorio |
| Redacción | Pendiente |

**Próximos pasos:** reunión con Alan (07/12), validación cruzada con AR(1) y desvío del AR por edad (opcionales), boosting con efecto por jugador como comparación más justa (opcional) y, según lo que diga Alan, confirmar la interacción éxito del club × producción con otra especificación (por ejemplo, por posición). El cronograma se reestima para la entrega de marzo de 2027.

## Estructura del repositorio

```
scripts/
  config/        rutas, constantes y estilo de gráficos
  dataset/       d01–d10: pipeline de construcción de datos
  eda/           e01–e08: análisis exploratorio (no modifica datos)
  modelado/      m01–m0X: dataset de modelado y modelos
  modelo_no_lineal/  nl01–nl04c: revisión de no linealidad (referente de boosting, splines); ver su README
  diagnosticos/  consultas puntuales de auditoría
  entorno/       scripts de setup (PowerShell)
entregables/     documentos para el tutor, por etapa (dataset, eda, diagnosticos, modelado, modelo_no_lineal)
reports/         tablas y figuras generadas
outputs/         resultados de modelos
assets/          fuentes tipográficas
data/            local, no se versiona (ver abajo)
```

### Convención de nombres

| Prefijo | Rol |
|---|---|
| `d0X` | Datos: construcción del dataset, se ejecutan en orden |
| `e0X` | Exploratorio: diagnóstico sobre datos ya construidos |
| `m0X` | Modelos |
| `nl0X` | Modelos no lineales (módulo aparte, `scripts/modelo_no_lineal/`) |

Los scripts de `diagnosticos/` son consultas ad hoc y no forman parte del flujo regular.

## Documentos

En `entregables/` están los informes de cada etapa, ordenados en subcarpetas como `scripts/`:

- EDA 1–6 (univariado y bivariado, reducción de variables, PCA de éxito deportivo, exclusión de `pct_victorias`, variables de rendimiento, auditoría de variables clave).
- Inventario de variables (`.docx` y `.xlsx`).
- Nota técnica del modelo base (`entregables/modelado/latex/nota_tecnica_modelo_base.tex` y `.pdf`): supuestos, coeficientes, AR(1), muestras de minutos sólidos y datos completos, y resultados de H1.

## Cómo reproducir el modelo final

```
uv run scripts/modelado/m02_modelo_base.py --temporada rw --mundlak --companieros-previo --solo-minutos-solidos --solo-datos-completos --muestreador nutpie --objetivo-aceptacion 0.95 --tune 2000 --draws 1500 --etiqueta final_solidos_completos
uv run scripts/modelado/m03_contraste_h1.py --temporada rw --mundlak --companieros-previo --solo-minutos-solidos --solo-datos-completos --objetivo-aceptacion 0.99 --tune 2000 --draws 1500 --etiqueta h1_final_completos
```

Agregar `--ar1` a `m02` para el error AR(1) (más de 1 hora) y `--quitar ctx ctx_dentro` a `m03` para el efecto dentro del jugador. Extensiones: `--mas <paquete>` en `m03` (compara contra el modelo completo; delta > 0 favorece la extensión), `--extension <paquete>` en `m02` (coeficientes con el paquete) y `--solo-con-reputacion` para la submuestra con reputación del vendedor. La persistencia de errores se revisa con `uv run scripts/modelado/m05_persistencia_errores.py --companieros-previo --solo-minutos-solidos --solo-datos-completos` (segundos, sin PyMC). Los flags desconocidos se ignoran en silencio en `m02`: conviene mirar en la salida las líneas de filas (`Datos completos...`, `Sin las temporadas...`) y la lista `NUTS[nutpie]`. Correr un solo ajuste de PyMC a la vez. Si falla guardar la traza `.nc`, correr `uv sync` (`h5netcdf` está en `pyproject.toml`).
