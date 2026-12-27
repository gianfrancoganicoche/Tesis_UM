@echo off
rem Robustez de H1 con companieros en log, con aporte total Y dentro del jugador (--quitar ctx ctx_dentro).
rem Cada salida queda en reports\m03_contraste_h1\log_<etiqueta>.txt
cd /d "%~dp0..\.."
set BASE=--temporada rw --mundlak --companieros-previo --solo-minutos-solidos --solo-datos-completos --muestreador nutpie --companieros-log --quitar ctx ctx_dentro

echo [%time%] 1/6 base
uv run scripts/modelado/m03_contraste_h1.py %BASE% --etiqueta h1_final_dentro_comp_log > reports\m03_contraste_h1\log_h1_final_dentro_comp_log.txt 2>&1

echo [%time%] 2/6 sin anios de Mundial y Eurocopa
uv run scripts/modelado/m03_contraste_h1.py %BASE% --excluir-temporadas 2014 2016 2018 2021 2022 2024 --etiqueta h1_sin_torneos_dentro_comp_log > reports\m03_contraste_h1\log_h1_sin_torneos_dentro_comp_log.txt 2>&1

echo [%time%] 3/6 desde 2016
uv run scripts/modelado/m03_contraste_h1.py %BASE% --excluir-temporadas 2013 2014 2015 --etiqueta h1_desde2016_dentro_comp_log > reports\m03_contraste_h1\log_h1_desde2016_dentro_comp_log.txt 2>&1

echo [%time%] 4/6 sin 2021
uv run scripts/modelado/m03_contraste_h1.py %BASE% --excluir-temporadas 2021 --etiqueta h1_sin2021_dentro_comp_log > reports\m03_contraste_h1\log_h1_sin2021_dentro_comp_log.txt 2>&1

echo [%time%] 5/6 sin 2019 a 2021
uv run scripts/modelado/m03_contraste_h1.py %BASE% --excluir-temporadas 2019 2020 2021 --etiqueta h1_sin2019_2021_dentro_comp_log > reports\m03_contraste_h1\log_h1_sin2019_2021_dentro_comp_log.txt 2>&1

echo [%time%] 6/6 sin casos de descubrimiento
uv run scripts/modelado/m03_contraste_h1.py %BASE% --excluir-descubrimiento --etiqueta h1_sindesc_dentro_comp_log > reports\m03_contraste_h1\log_h1_sindesc_dentro_comp_log.txt 2>&1

echo [%time%] Listo.
