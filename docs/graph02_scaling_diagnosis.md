# Graph02 · Diagnóstico de escalamiento histórico

La Fase A del plan v2 audita el release Screen congelado
`16f1031bef75281d6bed7e20` y el experimento R0/I0/NATIVE
`2dcf315208c09f3d19f858ed`. Ejecutar en NIH, desde la raíz del checkout y con el
entorno Anaconda original activado.

```bash
umask 077
export PYTHONNOUSERSITE=1
export PYTHONPATH="$HOME/.graph02_deps"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python src/studies/graph/02_graph_scaling_diagnosis.py \
  --release-dir /ruta/NIH/16f1031bef75281d6bed7e20/release \
  --output-dir outputs/graph02_observed_scaling/phase_a
```

El comando coteja las versiones con el manifiesto, valida las sumas SHA-256
de los insumos y alinea la selección de episodios, las máscaras y la cohorte.
Reproduce la preparación histórica I0/S3 y comprueba las dos coordenadas
congeladas de PCA con tolerancia relativa `1e-5` y absoluta `1e-7`, permitiendo
el cambio de signo de cada componente. Lee la topología archivada para
validar el experimento. Se ajustan cero mapas y se consultan cero desenlaces.

- `scaling_diagnosis.csv` contiene agregados por columna codificada, fuente
  y constructo. Las distribuciones de una fuente nominal se resumen con
  cardinalidades y las distribuciones numéricas de sus columnas indicadoras.
  Para un constructo con varias fuentes, los recuentos usan pares
  paciente–fuente. Las distribuciones de sus fuentes se consultan en sus
  filas correspondientes, en las unidades originales.
- `scaling_diagnosis_summary.json` registra la reproducción del lens, los
  recuentos por estado y dominio y cada columna con escala histórica 1.
  `BLOCKED` indica que una verificación impidió el diagnóstico y el comando
  devuelve código 1. `PASS_AWAITING_INVESTIGATOR_REVIEW` indica que el
  diagnóstico está listo para revisión.

La asimetría es el coeficiente muestral ajustado de Fisher–Pearson, definido
para al menos tres valores y una distribución no constante. La MAD es la
mediana de las desviaciones absolutas respecto de la mediana, sin factor de
escala. La fracción observada usa el total de pacientes. Las razones usan el
IQR observado como denominador cuando es positivo. La varianza ponderada
por columna incluye el peso de constructo y la normalización por sigma1;
la participación se calcula dentro de la familia técnica. El estado de
colapso requiere IQR observado positivo e IQR completado exactamente cero
con escala histórica 1.

Las salidas son agregados internos restringidos, con permisos `0600`.
Conservarlas en el entorno autorizado y someterlas a la revisión
institucional de divulgación antes de compartirlas. Para el punto de
control, revisar el resumen JSON y las filas de RF, focus score, Theander
y el resto de LAB en el CSV. La Fase B requiere aprobación explícita del
investigador tras esa revisión.
