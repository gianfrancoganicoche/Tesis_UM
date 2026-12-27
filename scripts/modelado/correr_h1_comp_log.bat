@echo off
rem Corre los 5 contrastes de H1 con companieros en log, uno atras del otro.
rem Cada salida queda en reports\m03_contraste_h1\log_<etiqueta>.txt
cd /d "%~dp0..\.."
set BASE=--temporada rw --mundlak --companieros-previo --solo-minutos-solidos --solo-datos-completos --muestreador nutpie --companieros-log
if not exist reports\m03_contraste_h1 mkdir reports\m03_contraste_h1

echo [%time%] 1/5 base
uv run scripts/modelado/m03_contraste_h1.py %BASE% --etiqueta h1_final_comp_log > reports\m03_contraste_h1\log_h1_final_comp_log.txt 2>&1

echo [%time%] 2/5 desde 2016
uv run scripts/modelado/m03_contraste_h1.py %BASE% --excluir-temporadas 2013 2014 2015 --etiqueta h1_final_desde2016_comp_log > reports\m03_contraste_h1\log_h1_final_desde2016_comp_log.txt 2>&1

echo [%time%] 3/5 sin 2021
uv run scripts/modelado/m03_contraste_h1.py %BASE% --excluir-temporadas 2021 --etiqueta h1_final_sin2021_comp_log > reports\m03_contraste_h1\log_h1_final_sin2021_comp_log.txt 2>&1

echo [%time%] 4/5 sin 2019-2021
uv run scripts/modelado/m03_contraste_h1.py %BASE% --excluir-temporadas 2019 2020 2021 --etiqueta h1_final_sin2019_2021_comp_log > reports\m03_contraste_h1\log_h1_final_sin2019_2021_comp_log.txt 2>&1

echo [%time%] 5/5 todas las edades
uv run scripts/modelado/m03_contraste_h1.py %BASE% --todas-las-edades --grado-edad 4 --etiqueta h1_todas_edades_comp_log > reports\m03_contraste_h1\log_h1_todas_edades_comp_log.txt 2>&1

echo [%time%] Listo.
