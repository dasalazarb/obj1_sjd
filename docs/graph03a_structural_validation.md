# Graph03A v2 · Validación estructural

Graph03A estudia la geometría clínica basal del panel COMMON corregido de Graph02. El análisis empieza con la disponibilidad y el diseño, compara los espectros y grafos con nulls que conservan los patrones de observación y evalúa la sensibilidad al remuestreo, la reconstrucción y el enmascaramiento. Empieza y termina como análisis interno exploratorio. Los manifiestos mantienen `outcome_access`, `clinical_release`, `graph03_defining` y `graph03b_authorized` en `false`.

## Entradas y referencia

| Argumento | Default relativo a la raíz |
| --- | --- |
| `--release-dir` | `outputs/graph02_reconstruction/clinical/screen/16f1031bef75281d6bed7e20/release/` |
| `--original-dir` | `outputs/graph02_observed_scaling/phase_a/` |
| `--prior-c` | `outputs/graph02_observed_scaling/pre_mapper/26f3764c7e787c0c338dfa0f/` |
| `--prior-d` | `outputs/graph02_observed_scaling/phase_d/02a461e0bb7b206147fedd4d/` |
| `--focused-dir` | `outputs/graph02_focused_structural_screen_v2_4/screen/ada49f8547f7a241ea640a5d/` |
| `--supplement-dir` | `outputs/graph02_supplementary_screen/screen/0aa49a813b80e1b803738dc8/` |
| `--scaling-review` | `src/studies/graph/configs/observed_scaling_review.json` |

El lector reutiliza los contratos de snapshot, selección basal, evidencia de observación y feature registry de Graph02. Lee valores mediante una proyección de columnas permitidas y verifica el orden de pacientes, identidades y hashes. La procedencia histórica recupera el panel antes de la ablación para verificar su fingerprint. El modelo empieza después de retirar demografía. El replay verifica 159 pacientes, 103 fuentes/constructos/columnas, 19 fuentes aprobadas para log y las estadísticas de R2/I0 y R3/I0 completado en el suplemento con las tolerancias preespecificadas. Reutiliza `TypedImputer`, `ObservedScaler`, los pesos jerárquicos y los rangos observados de Graph02. La nueva ruta no invoca Mapper, MDS ni lectores longitudinales o de membresías.

Los argumentos opcionales `--protocol-metadata CSV --protocol-sha256 SHA256` admiten un archivo basal autorizado con exactamente una fila por paciente y las columnas de lectura `patient_id,protocol`. El hash debe provenir de la fuente autorizada. El protocolo se usa en la auditoría, los comparadores CV y las permutaciones N1. Con metadatos ausentes o sin estratos utilizables, consulte la limitación de diseño en el manifiesto de decisión. El directorio de resultados y los archivos de revisión deben permanecer bajo control institucional.

## Parámetros y estimandos

- `R2_MFA` ajusta PCA de rango completo sobre la matriz MFA ponderada. El rango de varianza del 80% se conserva como descriptor histórico. El rango inferencial candidato es el prefijo que supera el max-statistic estandarizado simétrico con `alpha=.05`. El QC clínico del anchor requiere adjudicación. Los nulls técnicamente válidos con QC clínico adverso forman parte del null principal.
- `R3_OBS` evalúa distancias a partir de los valores compartidos. La aplicabilidad conjunta excluye N/A y ausencias documentadas de diseño o tipo de visita. UNKNOWN es elegible bajo la política congelada de Graph02. Los pisos provisionales son .40 respecto al soporte aplicable, .25 respecto al panel activo y dos dominios. Se auditan sensibilidades por separado. Los nodos con menos de k candidatos conservan las aristas disponibles. k principal es 10, con 5 y 15 en sensibilidad. La inferencia global requiere cobertura del 80%. `R3_IMPUTED` usa la completación tipada como comparador.
- La auditoría propuesta usa ridge con alpha 1 y cinco folds. Las permutaciones de asociación reetiquetan filas y columnas juntas y aplican Holm a las asociaciones principales. El masking mide el cambio al proyectar receptores de alto soporte con un ajuste congelado de otros pacientes.
- Screen usa 199 permutaciones por null y 25 submuestras de 80%. I0 es el control determinista. E3 usa 10 draws de I1 e I6 y 3 de I3 e I4. E4 usa 3 draws de I1/I6 por submuestra. Smoke usa cinco permutaciones, dos submuestras y dos draws por método estocástico con los hiperparámetros Screen. Los draws dentro de un ajuste comparten el imputador entrenado. E5 corresponde a los experimentos de masking iniciados en Gate 1.
- Gate 3 exige una tasa de éxito técnico de al menos 95% por conjunto y revisión de la evidencia por familia. Los ángulos principales usan scores centrados de los mismos pacientes. El informe trata cambios de la métrica de variables como una limitación de comparabilidad. La presentación de un eje firmado después de Gate 3 aplica una separación relativa operativa de 5% frente a eigenvalues adyacentes.
- Esta propuesta requiere revisión de los pisos Gower, cobertura, multiplicidad, tamaños de permutación y draws, criterios de Gate 1/Gate 3 y alcance de cualquier afirmación sobre diseño antes de una interpretación de Screen. Los tamaños y umbrales están congelados en `configs/dimensional_03a.yaml`. Una modificación metodológica requiere una revisión versionada del protocolo.

## Biowulf

```bash
cd /data/salazarda/data/obj1_sjd
git fetch origin
git switch --track origin/graph03a-structural-geometry  # primera vez tras publicarse la rama
PY=/usr/local/Anaconda/envs/py3.10/bin/python
unset PYTHONHOME
umask 077
export PYTHONNOUSERSITE=1
export PYTHONPATH="$HOME/.graph02_deps"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
"$PY" -m pytest tests/test_graph03a_*.py \
  tests/test_graph02_observed_scaling.py \
  tests/test_graph02_focused_structural_screen.py \
  tests/test_graph02_supplementary_screen.py -q
mkdir -p logs
sbatch src/studies/graph/run_graph03a.slurm smoke
sbatch src/studies/graph/run_graph03a.slurm screen --stop-after missingness
sacct --starttime 2026-12-03T00:00:00 --name=graph03a \
  --format=JobID,JobName%25,State,Elapsed,MaxRSS,ExitCode
```

El Smoke de Biowulf utiliza la referencia restringida y produce `SMOKE_ONLY`. Para un chequeo aislado de acceso y replay, agregue `--preflight-only`. Consulte `logs/graph03a_<jobid>.out` y `.err` para el estado y la ruta del run. El job solicita inicialmente una CPU, 32 GB y 48 h según el launcher suplementario. Mida RSS y tiempo efectivos del Smoke antes de ajustar los recursos.

## Handoff de fases

La carpeta es `outputs/graph03a_structural_geometry/<profile>/<run_id>/`. Cada fase hija se vincula al manifiesto padre y a sus hashes de evidencia. El manifiesto separa `execution_status` del estado científico. Una ejecución técnicamente correcta con resultado negativo o en revisión sale con código 0. Un preflight bloqueado o un fallo técnico sale con código distinto de cero.

1. Screen termina por defecto en `AWAITING_OBSERVATION_REVIEW`. Revise `missingness_audit.csv`, `geometry_mask_association.csv`, `mask_prediction_cv.csv`, `artificial_masking_results.csv`, los denominadores de soporte y las limitaciones de diseño.
2. Complete una copia del template de revisión fuera de la carpeta de evidencia. Use el SHA-256 del `run_manifest.json` padre como `parent_manifest_sha256` y copie `config_sha256` y `evidence_sha256` desde el manifiesto. Incluya ID de revisión, autor, fecha ISO, justificación, decisión y alcance por familia. El revisor autorizado debe firmar los bytes exactos en un archivo adyacente `<review>.sig`. Obtenga la clave pública confiable y su SHA-256 por el canal institucional de revisión.
3. Continúe el null únicamente con `CONTINUE_EXPLORATORY`. Las decisiones de suspender, restringir o solicitar evidencia cierran esa rama de ejecución. Una restricción metodológica exige repetir auditoría y null en el protocolo nuevo.

```bash
sbatch src/studies/graph/run_graph03a.slurm screen --resume-from null --stop-after null \
  --parent-run-dir "$GRAPH03A_MISSINGNESS_RUN" --review "$GRAPH03A_GATE1_REVIEW" \
  --review-key "$GRAPH03A_REVIEW_PUBLIC_KEY" --review-key-sha256 "$GRAPH03A_REVIEW_KEY_SHA256"
sbatch src/studies/graph/run_graph03a.slurm screen --resume-from stability \
  --parent-run-dir "$GRAPH03A_NULL_RUN"
sbatch src/studies/graph/run_graph03a.slurm screen --resume-from interpretation \
  --parent-run-dir "$GRAPH03A_STABILITY_RUN" --review "$GRAPH03A_GATE3_REVIEW" \
  --review-key "$GRAPH03A_REVIEW_PUBLIC_KEY" --review-key-sha256 "$GRAPH03A_REVIEW_KEY_SHA256"
```

En `graph03a_decision.json`, Gate 2 informa el estado de cada familia y los resultados separados de N0/N1. `NULL_COMPATIBLE` describe el resultado bajo el null preespecificado. `INCONCLUSIVE_NULL_INCOMPLETE` bloquea la confirmación en esa familia. `INSUFFICIENT_SUPPORT` refleja cobertura o disponibilidad insuficiente. `DESIGN_SENSITIVE` y el N1 no estimable limitan afirmaciones sobre independencia del protocolo.

Gate 3 incluye denominadores por conjunto de refits. En el documento firmado use `decisions` indexado por familia, con una decisión de estabilidad, sensibilidad o evidencia insuficiente. Incluya la familia en `clinical_qc_reviewed` solo si el QC clínico se adjudicó expresamente. Las contribuciones se activan por familia tras verificar las tres fases. El informe local usa agregados filtrados. Aplique revisión institucional de disclosure antes de compartir HTTP, HTML, CSV o figuras. Los resultados y checkpoints son internos y el launcher no exporta archivos ni abre conexiones externas.

## Verificación

Las pruebas sintéticas cubren el replay algebraico de Gower, el ajuste MFA y las proyecciones, máscaras y marginales de los nulls, p-values de permutación, kNN, ángulos principales, firma de revisión, checkpoints y Smoke con el flujo de análisis. El Smoke restringido y el Screen dependen de los artefactos congelados y del entorno BioWulf. No use el resultado sintético para inferir propiedades de la cohorte clínica.
