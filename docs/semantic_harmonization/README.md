# Armonización semántica clínica SjD

La V2 de `obj1_sjd` publica la tabla clínica Effective y sus sidecars tipados después de Step 10. Effective conserva el esquema Arrow, las claves, el orden y los nulos del original. Solo aplica correcciones completas, validadas y representables en el tipo de origen. En los demás casos conserva el valor literal y registra los hallazgos respaldados en las tablas tipadas.

## Entradas y productores

| Entrada | Productor y uso |
| --- | --- |
| `obj1_sjd/data/analytic/10_build_integrated_longitudinal_dataset/10_integrated_longitudinal_clinical_episode.parquet` | `obj1_sjd/src/block_A/10_build_integrated_longitudinal_dataset.py`. La unidad es paciente y episodio. |
| `10_integrated_longitudinal_context.parquet` en el mismo directorio | Lo escribe `_write_audits` en Step 10. Se valida un conjunto idéntico de claves y se usa la metadata disponible por analito. La fecha de medición y el estado de referencia tienen significados distintos del tiempo real de disponibilidad y de un resultado explícito. |
| `paths.source_events` (opcional) | Parquet autorizado disponible para `obj1_sjd` con contrato de observación BTRIS. Step 01 documenta el origen upstream en `src/block_A/01_serological_profile.py`. El módulo lee esta entrada y escribe un sidecar con una fila por observación, los campos originales y el mapeo. |
| `Consolidated_Codebook_all_columns.xlsx` | Hoja `Consolidated_Codebook`. Configura la ruta si el archivo queda fuera de `obj1_sjd` o si existe más de una copia. |
| `obj1_sjd/src/studies/pharma/expected_lab_concepts.yaml` | Metadatos del registro usados en la recuperación de conocimiento local. |

La armonización usa los archivos existentes de Step 10 y lee el Parquet opcional de mediciones. Los sidecars de disponibilidad temporal conservan la procedencia de la observación. Solo registran disponibilidad por episodio cuando la evidencia documenta una fecha compatible con el ancla.

## Entorno aislado y HPC

Usa Python 3.12 y un directorio autorizado de transferencia con los modelos y metadatos permitidos. `requirements.lock` se verificó con pruebas de CPU. `requirements-gpu.resolved.lock` fija la resolución Linux x86-64 de vLLM, Torch, Transformers y Harmony. La asignación Slurm y la compatibilidad CUDA/MXFP4 necesitan el smoke del job en el hardware destino. El modelo GPT-OSS se carga exclusivamente desde los pesos locales configurados.

```bash
python3.12 -m venv .venv-semantic
. .venv-semantic/bin/activate
python -m pip install -r src/semantic_harmonization/requirements-gpu.resolved.lock
bash src/semantic_harmonization/run_prepare.sh
sbatch src/semantic_harmonization/run_harmonization.sbatch
```

Los scripts se ejecutan sin argumentos. `run_prepare.sh` resuelve el root desde su ubicación. El trabajo Slurm usa `SLURM_SUBMIT_DIR` o un `OBJ1_ROOT` explícito y valida el root antes de iniciar Python. `SJD_SEMANTIC_VENV` permite usar un entorno existente. Configura rutas privadas en `src/semantic_harmonization/configs/local.yaml`. Las rutas relativas se resuelven desde `obj1_sjd`.

```yaml
paths:
  codebook: /ruta/autorizada/Consolidated_Codebook_all_columns.xlsx
  source_events: null
```

Los defaults en `configs/pipeline.yaml` incluyen GPT-OSS en `/data/salazarda/data/models/gpt-oss-21b`, SapBERT en el directorio hermano y la ruta privada de conocimiento. La preparación registra y verifica los hashes de los pesos y del vocabulario Harmony. Descarga SapBERT, IPD-IMGT/HLA y UCUM por revisión fijada. Si la transferencia del vocabulario Harmony no está permitida, se puede colocar el archivo oficial `o200k_base.tiktoken` en `<knowledge_dir>/harmony/`. La preparación verifica su SHA-256. Los releases autorizados de RxNorm, LOINC, SNOMED y protocolos pueden declararse en `resources.optional` con ruta, versión y administrador opcional. RxNorm se utiliza para coincidencias exactas sin ambigüedad. LOINC y SNOMED quedan registrados como fuentes disponibles y no generan códigos mediante similitud. Para un protocolo local de recuperación, el YAML debe declarar una lista `documents` con `rule_id`, `title`, `aliases`, `text`, `concept_id`, `assay_key` y, cuando correspondan, `method` y `units`.

Los protocolos que declaren un umbral o una escala ordinal necesitan coincidencia exacta de ensayo, método y `protocol_version`. Para un `positive_threshold` se declaran además `units`, el `operator` (`GT`, `GE`, `LT` o `LE`), el `value` decimal y, si el protocolo lo respalda, `otherwise: negative`. Una concentración censurada solo adquiere categoría si el intervalo completo satisface la regla. `ordinal_scale` contiene los grados documentados y sus valores enteros.

El job clínico trabaja con recursos locales verificados. Intenta inicializar GPT-OSS y ejecuta su smoke por perfil cuando hay texto residual elegible. Los perfiles que fallan recurren a los parsers y al original literal donde corresponda. Los textos que exceden la ventana permanecen íntegros en la procedencia con una abstención de inferencia. RAG recupera documentos del codebook, del registro y de los protocolos locales por coincidencias compatibles. Las representaciones SapBERT se calculan sobre conceptos y aliases. Las tablas de coincidencia UCUM, IPD y RxNorm respaldan solamente sus campos correspondientes.

## Fuente común de Pharma, Economic y Graph

Los consumidores operativos (Block A/B, Pharma, Economic y Graph) usan por defecto
`data/analytic/semantic_harmonization/10_integrated_longitudinal_clinical_episode_effective.parquet`.
No se selecciona por fecha de modificación ni por hash de corrida. El contexto y
los companions de Step 10 se resuelven en su ubicación original. La selección
local histórica no redirige los estudios operativos; sus manifiestos solo sirven
para auditoría explícita. Los estudios deben regenerar sus propios intermediarios
dependientes de Effective cuando cambia el parquet.

## Publicación operativa y migración

Para promover una corrida existente, una sola vez, desde la raíz y con el entorno
Python autorizado (no requiere GPU ni inferencia):

```bash
python -m src.semantic_harmonization.run_pipeline --promote-existing RUN_ID_COMPLETO
```

La promoción usa exactamente el ID suministrado, comprueba las claves y el orden
de los episodios contra Step 10, no sobrescribe un Effective canónico existente y
no elimina la corrida histórica. No certifica los hashes históricos de un parquet
que fue modificado in situ. Después, el launcher Slurm o el comando sin argumentos
actualizan exclusivamente el archivo canónico.

Archivos activos en `data/analytic/semantic_harmonization/`:

- `10_integrated_longitudinal_clinical_episode_effective.parquet`
- `10_integrated_longitudinal_clinical_episode_effective.csv` y su esquema JSON
- `to_share.csv`, creado directamente a partir del Effective final con
  `src._internal.block_A._10_build_integrated_longitudinal_dataset.step10_share.build_share_dataset`.

El export de intercambio conserva la estrategia de Step 10: identificadores ptN,
desplazamiento de fechas por paciente, exclusión de identificadores y campos
sensibles, top-coding de edad y enmascaramiento de texto. Es un candidato
seudonimizado **solo para revisión**, no una anonimización certificada. El audit
`10_to_share_privacy_audit.json` y los QC/HTML activos se guardan directamente
en `outputs/qc/semantic_harmonization/run_pipeline/`. No distribuir sin revisión
IRB/DUA y riesgo de reidentificación. No se publican crosswalks.

Los directorios antiguos con hash y sus sidecars se conservan como históricos,
no son fuentes de los estudios activos. El constructor sellado legado `run()`
se mantiene para pruebas de regresión y auditorías históricas; no es el
entrypoint operativo.

Ejecuta `python -m pytest tests/test_semantic_harmonization.py tests/test_semantic_active_publication.py`
para verificar los contratos históricos y la publicación plana.

## Armonización semántica V2

El directorio QC incluye `semantic_segments.parquet` con los offsets Unicode exactos por fuente, `deterministic_facts.parquet` (M1) y `semantic_facts.parquet` (M4). Cada hecho usa un struct tipado y se enlaza por mapping al linaje original. Los registros de referencia, método y proceso permanecen junto a su evidencia en QC. Los Parquet analíticos incluyen `patient_visit_semantic_observations.parquet` con un enlace a los hechos por observación y `analytical_representation_manifest.parquet` con los roles y reglas de uso. Los enlaces prospectivos requieren disponibilidad documentada antes o durante el episodio.

Desde la raíz del repositorio en un nodo CPU autorizado, verifica recursos, identidad y tests con el mismo contenedor, home y bind del launcher Slurm. El comando solo imprime el estado y la identidad.

```bash
module load apptainer
BASE=/data/salazarda
REPO="$BASE/data/obj1_sjd"
IMAGE="$BASE/containers/vllm-0.11.2.sif"
PYTHON="$BASE/sjd_container_env/bin/python"
umask 077
export APPTAINERENV_SJD_CANONICAL_REPO="$REPO"
read -r APPTAINERENV_SJD_CONTAINER_SHA256 _ < <(sha256sum -- "$IMAGE")
export APPTAINERENV_SJD_CONTAINER_SHA256 APPTAINERENV_PYTHONNOUSERSITE=1
export APPTAINERENV_HF_HUB_OFFLINE=1 APPTAINERENV_TRANSFORMERS_OFFLINE=1
export APPTAINERENV_HF_HUB_DISABLE_TELEMETRY=1 APPTAINERENV_VLLM_NO_USAGE_STATS=1
export APPTAINERENV_DO_NOT_TRACK=1 APPTAINERENV_WANDB_MODE=disabled
container=(apptainer exec --cleanenv --home "$BASE/cache/container-home:/home/salazarda"
           --bind "$BASE:$BASE" --pwd "$REPO" "$IMAGE" "$PYTHON")
"${container[@]}" -m src.semantic_harmonization.preflight
"${container[@]}" -m pytest tests/test_semantic_harmonization.py
"${container[@]}" -m src.semantic_harmonization.audit_cpu
```

El smoke de producción valida de forma independiente `finding`, ANA, ANA narrativa, HLA y morfología CBC. Cada caso que falla admite un reintento. Un perfil que falla una prueba requerida queda deshabilitado para nuevas propuestas. `finding` es compartido por inmunofijación y crioglobulinas. Los resultados de cada intento y los conteos por perfil quedan en las tablas de QC. La publicación comprueba la integridad técnica y registra la evaluación clínica como `not performed`.

### Reporte comparativo a partir de runs publicados

Desde la raíz del repositorio, en el entorno Python del módulo:

```bash
python -m src._internal.semantic_harmonization.report_existing
```

Este comando se ejecuta por separado del launcher y verifica los manifiestos de QC y de datos analíticos. Su alcance es regenerar el reporte y sus tablas a partir de un run sellado. Lee los artefactos publicados con dependencias de CPU y genera un HTML offline junto con tablas de progreso, comparación y pendientes. Guarda la salida en `outputs/tables/qc/semantic_harmonization_reports/<report_id>/`. El directorio y sus archivos son privados. Los runs fuente conservan sus hashes.

Si hay más de un V2 elegible, configura la selección en `src/semantic_harmonization/configs/report_selection.local.yaml`. El archivo es local y está excluido de Git.

```yaml
report_selection:
  target_run_id: null
  baseline_run_id: null
  previous_v2_run_id: null
  output_root: outputs/tables/qc/semantic_harmonization_reports
```

Usa el ID completo del V2 publicado en `target_run_id`. Con `baseline_run_id: null`, el comando usa `paths.baseline` o `comparison.baseline_run_id`. Un reporte sin V1 presenta Original y V2. Si difieren las huellas clínicas o la política de las variables compartidas, el explorador muestra escenarios separados. Los deltas pareados requieren además el mismo grano de ocurrencias. La proyección V1 se basa en su diccionario publicado cuando no existen hechos tipados.

El progreso usa unidades de trabajo reproducibles a partir de los segmentos originales, los contratos de campos y la evidencia determinística. El backlog coteja la cobertura con los hechos finales M4. La extracción semántica y los vínculos escritos en el candidato se pueden consultar en el detalle de cada variable. La sección Methods documenta los denominadores y los artefactos que faltan.


### Cierre operativo V2

Desde la raíz del repositorio autorizado en HPC, con recursos ya preparados, ejecuta:

```bash
sbatch src/semantic_harmonization/run_harmonization.sbatch
```

Con los recursos locales preparados, `python -m src.semantic_harmonization.run_pipeline` ejecuta la misma actualización de los casos 1–8. Usa el Effective canónico y reemplaza ese parquet y el CSV seudonimizado después de la extracción local y el recálculo de serología. El log muestra la ruta del parquet activo.

Los siguientes artefactos corresponden a publicaciones históricas selladas. Sus manifiestos y CSV describen el parquet previo a la actualización de los casos 1–8.

| Asset en el run analítico | Uso |
| --- | --- |
| `10_integrated_longitudinal_clinical_episode_effective.parquet` | Tabla clínica efectiva lista para consulta. Mantiene el esquema completo de Step 10 y una fila por episodio. |
| `effective_observations.parquet` | Una fila por celda elegible de episodio y una por observación BTRIS configurada. Incluye original, efectivo, decisión, hechos, evidencia y disponibilidad. |
| `effective_feature_manifest.parquet` | Campos originales, roles, tipos Arrow, cobertura y uso permitido. |

Los artefactos QC `effective_value_audit`, `effective_variable_summary` y `effective_family_summary` cuentan decisiones por grano y mantienen por separado conservación, transformación, hechos tipados y disponibilidad. La retención del original deja pendiente la interpretación del residuo. Los campos estructurados sin evidencia conservan sus nulos.

Cada tabla de armonización se publica en Parquet y CSV, con `*.csv.schema.json` para tipos, número de filas y SHA-256. El CSV UTF-8 representa los nulos y las cadenas vacías como celdas vacías. El Parquet canónico conserva la distinción entre ambos valores. El CSV agrega un apóstrofo a texto con prefijo activo en hojas de cálculo, apóstrofo inicial o barra invertida inicial. Quita ese primer apóstrofo para recuperar el texto original. Las celdas de otros tipos usan JSON canónico, con texto ISO para fechas y hexadecimal para bytes. El pipeline coteja las filas CSV con el Parquet antes de publicar. Los exports filtrados del HTML usan una presentación independiente para la hoja de cálculo.

Los hechos clínicos tipados van por identificador desde M4 hasta `patient_visit_semantic_observations`. Los enlaces `as_of_fact_ids` requieren disponibilidad asociada a la observación y anterior o igual al ancla. La cobertura por feature distingue representación descriptiva y evidencia temporal. `downstream_feature_readiness` conserva esa evidencia y registra los modelos como `not run`. Los CSV clínicos y las tablas de linaje permanecen en el entorno autorizado.

### Reporte activo: problema → acción → resultado

El HTML `outputs/reports/semantic_harmonization/run_pipeline/semantic_harmonization_final.html`
se genera automáticamente durante promoción o refresh. El mapa inicial enlaza
las secciones coloreadas en el orden del código: eliminación de texto
redundante, preservación de límites/nulos, no-resultados, HLA, narrativas,
resultados concisos y urinarios, historia serológica/HLA, baseline y
reconciliación. El diagrama de flujos usa conteos de celdas; los gráficos de
puntos pareados y matrices de calor muestran resultados por variable. Las
tablas incluyen todas las variables y todos los pares original/Effective,
búsqueda, filtro de cambios y exportación CSV/Parquet.

Para regenerar solo el reporte (CPU, sin inferencia, sin modificar Effective
ni regenerar `to_share.csv`):

```bash
python -m src.semantic_harmonization.run_pipeline --report-only
```

El reporte compara el Step 10 original y el Effective final. La agrupación
por reglas se reconstruye sin contexto de ensayo a partir de los valores
originales: no es una traza de inferencia ni una validación clínica. No se
atribuyen cambios al LLM o a un recálculo efectivamente ejecutado sin evidencia.
Cada celda elegible se asigna a un único grupo/resultado; una variable puede
participar en varios grupos. Los valores clínicos y los QC son internos y
restringidos. Los nuevos CSV `effective_stage_variable_summary.csv` y
`effective_stage_value_audit.csv` tienen sus equivalentes Parquet y esquemas.

Interacción del HTML activo: selecciona una variable en el gráfico de puntos, en
la matriz de calor o en la tabla de variables para abrir los pares original/Effective
modificados de esa sección. El selector de variables incluye también las que
no entran en el top 12 del gráfico. Puedes incluir resultados sin cambios, elegir
un resultado específico, seleccionar un flujo del Sankey y restablecer filtros.
Cada encabezado de tabla ordena ascendente/descendente; los conteos y valores
JSON numéricos se ordenan numéricamente, los faltantes quedan al final. Los filtros
se conservan durante el ordenamiento. Todo se ejecuta localmente en el HTML.

### Recuperación de referencias a notas de laboratorio

El refresh activo reevalúa los punteros `see note`, `see comment`, `see report`
y las frases de traslado de resultado que coincidan íntegramente con la regla.
Si Step 10 no contiene el comentario, consulta el Parquet longitudinal BTRIS
(`paths.source_events` si está configurado, o el Step 20 de eda_sjd).
La recuperación requiere coincidencia de paciente normalizado, episodio,
analito, fecha de medición seleccionada y texto literal original; las coincidencias
ambiguas se abstienen. No se buscan resultados de otras visitas ni analitos.
Una nota vinculada se entrega al extractor local con el contexto; no se acepta
una respuesta que solo devuelva el puntero. Una referencia sin resultado
recuperable queda como cadena vacía, nunca negativa ni normal. Un resultado
clínico previamente recuperado se conserva si la nota ya no está disponible.
El Step 10 original y BTRIS se mantienen intactos.

`effective_note_recovery_audit.csv` (y Parquet) registra conteos agregados por
variable, disponibilidad/vinculación de la fuente y resultado final vacío o no
vacío. No certifica la corrección clínica del texto extraído. Es QC privado.
Regenerar solo el reporte no ejecuta esta reparación: requiere el refresh Slurm.

Antes de publicar Effective, los resultados textuales `lab__*__text` se
normalizan a minúsculas, incluso los ya existentes. Se conservan los símbolos
científicos reconocidos sensibles a mayúsculas y las columnas HLA, así como las
unidades estructuradas, los identificadores y los nulos. Esta transformación se
aplica después del recálculo serológico y antes del export de intercambio y QC.
El original no se modifica. No se aplica durante `--report-only`.

### Derived feature recovery audit

El reporte distingue valores recuperados (null/empty → valor), invalidados,
cambios de valor y cambios entre estados faltantes. El deep dive contiene
conteos por variable y pacientes únicos (sin IDs), pares original/Effective y
evidencia agregada HLA. Para HLA, se comprueban conflictos reproducibles por
formato usando las observaciones elegibles actuales de BTRIS, la espina
autorizada y el formateador determinista; se respeta el alcance retrospectivo o
as-of. No se atribuye el resultado a una ejecución histórica ni se valida
extracción LLM a partir del endpoint. Si faltan fuentes, se informa como
no disponible. Las demás derivadas presentan únicamente comparaciones de
endpoints. Las tablas nuevas se guardan como CSV, Parquet y esquema JSON en QC.
Se puede regenerar con --report-only sin cambiar Effective ni to_share.csv.

### Identificador censurado en to_share.csv

El export operativo de semantic_harmonization toma `ids__subject_number`
exclusivamente de `data/intermediate/00_clinical_visit_spine.parquet`
(configurable con `paths.share_spine`). Se exige cobertura exacta de las
claves paciente/episodio del Effective. Por paciente se consideran todas
las visitas de la espina clínica: se conserva el identificador no vacío
más largo (p. ej. PATH2440 frente a 2440). En empate se elige por orden
lexicográfico insensible a mayúsculas, luego por texto exacto. Cuando no
existe un identificador, se asigna PROVISIONAL1, PROVISIONAL2, etc., por
orden de patient_id original, evitando códigos ya existentes. Los
provisionales son reproducibles para el mismo conjunto de pacientes y
fuentes; no constituyen un registro permanente entre cohortes. Un código
seleccionado compartido por pacientes distintos bloquea la publicación.
El campo de salida sigue siendo `patient_id`; no se agrega el subject
number ni se cambia el ID interno de Effective. Step 10 original conserva
su export ptN. El QC guarda conteos agregados, nunca el crosswalk.

Para regenerar solo el CSV y su auditoría de privacidad, sin inferencia:

```bash
python -m src.semantic_harmonization.run_pipeline --share-only
```

Ejecutar dentro del entorno Apptainer existente. El desplazamiento de fechas
sigue siendo aleatorio por paciente y se vuelve a generar en cada export.
Los códigos de estudio permiten vinculación entre publicaciones; el CSV
continúa siendo seudonimizado y requiere autorización IRB/DUA y revisión
de riesgo antes de compartir.


### Launcher CPU para exportaciones y reporte

Desde la raíz de obj1_sjd, usa el mismo contenedor y entorno Python que el
launcher Slurm sin solicitar GPU ni activar Python 3.9 del host:

```bash
bash src/semantic_harmonization/run_cpu.sh --share-only
bash src/semantic_harmonization/run_cpu.sh --report-only
```

Estos modos no ejecutan inferencia ni reescriben el Effective. Para cargas
grandes, ejecútalos dentro de una asignación CPU de Slurm.

Los números de sujeto concatenados en una celda (por ejemplo
`2440 | PATH2440`, separados por coma, punto y coma, salto de línea o barra
entre códigos con dígitos) se descomponen antes de elegir el más largo.
Se preservan los códigos válidos y los espacios internos de prefijo
alfabético + número. Celdas con formatos no reconocidos, fórmulas o prosa
no se exportan como identificadores: se usa otro código válido del mismo
paciente o un provisional si no hay ninguno. Los conteos de celdas
compuestas y no reconocidas, y de pacientes provisionales por formato
no reconocido, se guardan en la auditoría de privacidad. Revisar estos
conteos localmente antes de compartir; no se guardan los textos rechazados.


## Manual corrections (CPU only)

Copy `src/semantic_harmonization/configs/manual_corrections.example.json` to
`manual_corrections.local.json` in the same folder. The local JSON contains
restricted patient-level data and is ignored by Git. Use the internal Effective
patient_id, integer clinical_visit_number, and exact spine__interval_name
(string or null), never the exported pseudonym or a number of months.
Use exact existing column names (e.g. essdai__total, esspri__total,
pro__sf36_pcs); null explicitly clears a nullable cell. No new columns or
episodes are created. A correction to a score total recomputes pop__status
using the existing classification. Components are not inferred; other
dependent clinical variables require review. Age at diagnosis may be derived
in Step 11 and is not assumed to exist in Effective.

Run `src/semantic_harmonization/apply_manual_corrections.py` without
arguments from the editor, or execute it with the repository Python environment.
It reads the current canonical Effective, validates the complete batch, and
regenerates the existing parquet, CSV, share candidate, QC and HTML via the
normal publication path without inference. No-change runs leave outputs intact.
The private manual_corrections_audit.csv (and parquet) in active QC contains
the immediate before/after values of the last publication batch; the endpoint
HTML is not an inference or manual-edit trace. The full semantic refresh also
applies the local JSON after automatic transformations. Keep all active
corrections in that JSON; removing an entry does not undo an already-published
edit on a CPU-only run. To remove an edit, explicitly restore its verified
value or run a full refresh from Step 10 with the revised JSON. Regenerate
dependent Block A, Pharma, Economic and Graph artifacts as needed.
