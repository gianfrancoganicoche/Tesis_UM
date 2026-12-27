@echo off
rem Completa la robustez de H1 con companieros en log: todas las edades (curva de edad grado 2, como en la corrida original) y sin casos de descubrimiento.
rem Cada salida queda en reports\m03_contraste_h1\log_<etiqueta>.txt
cd /d "%~dp0..\.."
set BASE=--temporada rw --mundlak --companieros-previo --solo-minutos-solidos --solo-datos-completos --muestreador nutpie --companieros-log

echo [%time%] 1/2 sin casos de descubrimiento
uv run scripts/modelado/m03_contraste_h1.py %BASE% --excluir-descubrimiento --etiqueta h1_final_sindesc_comp_log > reports\m03_contraste_h1\log_h1_final_sindesc_comp_log.txt 2>&1

echo [%time%] 2/2 todas las edades, grado 2
uv run scripts/modelado/m03_contraste_h1.py %BASE% --todas-las-edades --grado-edad 2 --etiqueta h1_todas_edades_g2_comp_log > reports\m03_contraste_h1\log_h1_todas_edades_g2_comp_log.txt 2>&1

echo [%time%] Listo.
