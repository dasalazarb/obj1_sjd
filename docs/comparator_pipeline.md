# Pipeline de comparadores

Ejecuta el comando desde OBJ1 en un entorno autorizado de Biowulf. Los dos checkouts deben tener la versión de seis fases de `feat/comparator-pipeline`.

```bash
/usr/local/Anaconda/envs/py3.10/bin/python src/build_comparators.py
```

También puedes abrir `src/build_comparators.py` y usar Run con el mismo intérprete. OBJ1 resuelve `EDA_SJD_ROOT` mediante `common.py`. Cuando la ruta canónica no existe y el entorno carece de un override, busca el checkout `eda_sjd` junto a OBJ1. Ambos procesos usan el mismo intérprete.

## Entradas y salida de cada fase

| Fase | Entradas y validaciones | Publicación |
| --- | --- | --- |
| 1. Registro | Selección Step 12, decisiones de criterios documentadas y comparación con la cohorte SjD publicada. | EDA `data_intermediate/12_build_comparator_cohort_registry/` y QC de Step 12. |
| 2. EHR y laboratorio | Extractos originales autorizados de 11D y 15D, catálogos vigentes y mismo registro Step 12. | EDA `data_intermediate/BTRIS/comparators/`, `data_analytic/BTRIS/comparators/` y `outputs/qc/build_comparators/ehr_labs/`. |
| 3. Características clínicas | Spine y clasificación Step 12, Step 20/20b, CSV de medicamentos comparadores, visitas CTDB y mapa original de filas. | OBJ1 `data/intermediate/build_comparators/clinical_features/` y QC de modalidad. |
| 4. Integración | Step 10, adjudicación de medicamentos Step 08, comparación de esquema y auditoría de unidades de la publicación SjD. | OBJ1 `data/analytic/10_build_integrated_longitudinal_dataset/comparators/`. |
| 5. Armonización semántica | Configuración de armonización vigente, recursos autorizados preparados localmente, Step 10 comparador y números autorizados de compartición. | OBJ1 `data/analytic/semantic_harmonization/comparators/` con Effective y `to_share.csv`, más QC agregado. |
| 6. Validación | Claves, granularidad, dtypes, baselines, compartición y hashes de los productos SjD anteriores y posteriores. | OBJ1 `outputs/qc/build_comparators/downstream_validation/validation.json`. |

La integración contiene `10_integrated_longitudinal_clinical_episode.parquet`, `10_integrated_longitudinal_context.parquet`, el registro de variables, el mapa de nombres y `10_comparator_membership.parquet`. El registro incluye a todos los admitidos, incluso cuando carecen de EHR, laboratorios o episodios clínicos fechados. Los episodios fuera de la vista Step 10 siguen en la vista completa de fase 3.

El baseline de referencia conserva la definición de Step 12. Los campos `clinical_baseline_*` de la vista de compatibilidad representan esa referencia para los productores compartidos. El contexto guarda la procedencia y el baseline original del spine fuente. ESSDAI y ESSPRI requieren evidencia observada. POP permanece nulo y su aplicabilidad es falsa. El contrato vigente de Step 10 consume laboratorios, actividad observada, overlap, PRO, fenotipo extendido y medicamentos. Los análisis de comorbilidades de Step 07 tienen sus propios consumidores.

Step 20 informa los pares originales distintos observados y la auditoría de candidatos cuyo analito canónico está ausente o cuyo `semantic_mapping_status` es `unexpected_unmapped`. El orquestador cuenta por separado las filas con `mapping_status == "unexpected_unmapped"`. El denominador de ambos conteos de filas son todos los registros de Step 20. El denominador de pares son los pares originales observados. Un ID de episodio vinculado puede referirse a un episodio fuera de la vista clínica. La cobertura mide disponibilidad. Step 20b distingue selección, rescate, conflicto y discordancia.

El cálculo semántico requiere un manifiesto verificado de recursos, el codebook, el registro de conceptos y, cuando la evidencia activa inferencia, pesos y dependencias locales con CUDA compatible. El modo y las semillas se heredan de la configuración vigente. La caché se vincula a los insumos y al contexto comparadores. La exportación obtiene el número de estudio con la lógica canónica, comprueba colisiones con el spine y la exportación SjD y retiene fuera de la compartición a quienes carecen de número autorizado.

## Estado y consumo

Consulta `outputs/qc/build_comparators/validation.json`, `outputs/logs/build_comparators/execution.log` y el HTML offline `outputs/reports/build_comparators/comparator_inventory.html`. El reporte local contiene agregados y el historial de inventario con alias y fechas relativas. Las salidas con datos de participantes quedan fuera de Git.

El código devuelve 0 cuando las seis fases terminan con estado global `SUCCESS` o `WARNING`. Devuelve 2 si alguna fase queda bloqueada o falla. Cada publicación puede reutilizarse cuando coinciden los hashes de los insumos, código y salidas y las versiones relevantes. Si una fase se detiene, pueden quedar publicaciones previas en disco. El resumen vigente identifica el punto de detención y el estado de cada fase.

Lee el Effective de comparadores explícitamente cuando el resumen vigente confirma `semantic_harmonization` y `downstream_validation` como `EXECUTED` o `REUSED`.

```python
import pandas as pd

comparators = pd.read_parquet(
    "data/analytic/semantic_harmonization/comparators/"
    "10_integrated_longitudinal_clinical_episode_effective.parquet"
)
```

Las poblaciones se publican por separado. Graph, Pharma y Economic conservan sus entradas vigentes. La comparación de unidades de analitos compartidos queda en `outputs/qc/build_comparators/integration/10_shared_lab_units.csv`.
