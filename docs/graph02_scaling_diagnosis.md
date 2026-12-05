# Graph02 · Escalamiento observado v2.1

La corrección usa el release Screen congelado `16f1031bef75281d6bed7e20` y
el experimento `2dcf315208c09f3d19f858ed` (R0/I0/NATIVE). Ejecute en el entorno autorizado
desde la raíz del checkout, con el entorno Anaconda original activado y
los dos archivos originales de Fase A extraídos del ZIP.

```bash
umask 077
export PYTHONNOUSERSITE=1
export PYTHONPATH="$HOME/.graph02_deps"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

python src/studies/graph/02_graph_scaling_diagnosis.py \
  --release-dir /ruta/NIH/16f1031bef75281d6bed7e20/release \
  --original-dir /ruta/NIH/phase_a \
  --output-dir outputs/graph02_observed_scaling/phase_a_v2_1

python src/studies/graph/02_graph_observed_scaling.py \
  --release-dir /ruta/NIH/16f1031bef75281d6bed7e20/release \
  --original-dir /ruta/NIH/phase_a \
  --review src/studies/graph/configs/observed_scaling_review.json
```

## Revisión del diagnóstico

La revisión v2.1 comprueba versiones, hashes, llaves de paciente y episodio,
máscaras de observación e imputación y la reproducción histórica de I0 y
las dos coordenadas congeladas del PCA. Verifica los recuentos 92/77/41 y
el Spearman de la fracción observada con la razón entre los IQR completado
y observado (aprox. +0.83). Un IQR completado de 1 sigue siendo compresión
parcial cuando el observado es mayor. La comparación usa tolerancia
relativa de 1e-9, sin tolerancia absoluta.

Los factores de distorsión comparan la varianza de la misma columna
completada antes del log y de los pesos. Las filas de constructos con
varias fuentes conservan recuentos paciente–fuente y remiten a las filas
por fuente para las distribuciones. El resumen registra los hashes de
los agregados originales. `BLOCKED` y código de salida 1 indican un fallo
de verificación.

## Referencia corregida hasta PCA

El segundo comando conserva los 159 pacientes y excluye demografía
y sus codificaciones mediante el registro y la auditoría de linaje.
`observed_scaling_v1` estima mediana y dispersión en los datos originalmente
observados. El log usa `log1p(x/u)` para continuas y cuantizadas elegibles
con asimetría ajustada de Fisher–Pearson estrictamente mayor que 2. Conserva
ceros válidos. I0 e I3 trabajan en las unidades originales y comparten el
escalador cuando usan la misma cohorte. El remuestreo puede usar
`ObservedR0.training_subset` para ajustar un nuevo escalador sólo en
entrenamiento y registrar cambios de elegibilidad. La proyección usa el
imputador, escalador, pesos de bloque y PCA de entrenamiento.

El IQR usa una tolerancia relativa de 32 veces la precisión de máquina
respecto al rango observado. Las continuas, cuantizadas y puntuaciones
discretas recurren a la SD muestral. Las ordinales recurren al rango clínico
documentado. Las binarias y los indicadores usan rango 0/1. Las columnas
sin escala estimable aportan cero. Un faltante sin resolver en una
columna activa bloquea la geometría. S3 conserva la ponderación por
constructo y la normalización por sigma1. Un bloque sin variación aporta
cero. La política histórica sigue disponible para reproducir el release
congelado.

El registro versionado incluye los 19 candidatos y los metadatos de fuente
disponibles. Para una corrida clínica utilice una copia del JSON revisada
en el entorno autorizado. Cada aprobación de log requiere `decision: LOG_APPROVED`, unidad
canónica `unit`, referencia positiva `u`, evidencia de procedencia,
semántica de ceros en `zeros` y tratamiento de censura en `censoring`.
Si el snapshot no identifica la unidad, `snapshot_unit_evidence` debe
documentar la unidad efectiva de esos valores. Para el mínimo de 1% por
dominio, `domain_gate.approved` y `domain_gate.evidence` deben registrar
la decisión explícita del investigador. Con el JSON del repositorio, el
comando emite el registro y el estado `QC_BLOCKED` con cero ajustes del PCA
corregido.

El QC se guarda en `outputs/graph02_observed_scaling/pre_mapper/<run_id>/`.
Si procede el ajuste, emite escalas y fracción imputada, varianza
ponderada por columna, fuente, constructo, dominio y familia técnica,
comparación con el PCA histórico en el panel común, balance S3, cargas
cuadráticas de todas las PCs retenidas y participación de cada dominio
en el lens y en la geometría retenida. El máximo permitido por constructo
es 10%. Un dominio ausente o sin señal figura como fallo del QC. El
manifiesto registra dependencias, revisión, código e identidad de
ejecución. Esta ruta no utiliza el caché de Screen.

El comando se detiene antes de Mapper, incluso con `PASS`. Los 25
remuestreos y los 3 draws clínicos corresponden a la Fase D, después de
la revisión del QC. Graph03 requiere también la aprobación de la regla
estructural para identificar regiones. Mantenga los agregados en el
entorno autorizado y sométalos a revisión institucional antes de
compartirlos. El comando no exporta datos por paciente.
