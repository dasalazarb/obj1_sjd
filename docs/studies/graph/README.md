# Graph 01, 02 y 03

Graph02 descubre y evalúa topología basal. Graph03 caracteriza nodos, aristas, pacientes y comunidades históricas
publicados por Graph02 mediante perfiles descriptivos N1/N2 y controles de calidad.
Los resultados son **exploratorios**. Las fases 03c–03g están
[archivadas](../../../old/graph03_n3/README.md).

## Ejecución completa sin flags

Desde la raíz del repositorio, con el parquet Effective publicado:

```bash
python src/studies/graph/run_graph_study.py
```

También funcionan individualmente sin argumentos:

```bash
python src/studies/graph/01_run_topological_phenotyping.py
python src/studies/graph/02_graph_representation_sensitivity.py
python src/studies/graph/03_graph_community_characterization.py
```

La configuración principal es [configs/pipeline.yaml](../../../src/studies/graph/configs/pipeline.yaml).
Incluye por referencia las configuraciones canónica e histórica, el protocolo de
experimentos, el mapa clínico y la validación de 03. Todos los análisis aplicables,
tablas y figuras PNG/PDF se generan en la misma llamada. No requiere generar
figuras o activar comparadores en un segundo comando.

Graph02 y Graph03 publican las figuras y sus CSV asociados en
`outputs/figures/studies/graph/<etapa>/`. Las tablas y los manifiestos se
publican en `outputs/tables/studies/graph/<etapa>/`. Los inventarios de 02 y 03
registran las rutas de las figuras relativas al directorio de tablas.

El insumo clínico es
`data/analytic/semantic_harmonization/10_integrated_longitudinal_clinical_episode_effective.parquet`.
Graph01 y Graph02 comparten el catálogo tipado de ocho dominios. Para pacientes
con menos de 5% de soporte clínico basal, se evalúa únicamente la siguiente
visita clínica. La preparación guarda la cohorte completa en la auditoría y
entrega a los modelos las filas elegibles sin imputar.

Graph01 usa I0 (mediana o moda). Graph02 usa el presupuesto Full por defecto
y conserva el panel común y el nativo para R0–R4. I1, I3, I4 e I5 envían los residuos
imputables al bootstrap bayesiano aproximado marginal (ABB) tras una ejecución
válida. I6 aplica ABB directamente. I5 requiere R y missMDA para R0, R1 y R4.
Graph03 lee todos los escenarios Mapper válidos del release congelado y usa la fecha del episodio seleccionado
para medir el seguimiento.

```bash
python src/studies/graph/02_graph_representation_sensitivity.py --preflight-only
python src/studies/graph/02_graph_representation_sensitivity.py --profile screen
python src/studies/graph/02_graph_representation_sensitivity.py --profile smoke --synthetic
```

Revisa `02_baseline_selection.csv`, `02_graph_baseline_raw.csv`,
`02_feature_manifest.csv`, `02_missingness_profile.csv`,
`02_imputation_diagnostics.csv`, `02_imputation_benchmark.csv` y
`02_graph_release_manifest.json` en el directorio de Graph02. Los artefactos con
identificadores o mediciones clínicas se conservan en el entorno autorizado.

## Paralelismo local en HPC

Screen y Full con `--profile` usan automáticamente los CPU asignados por SLURM,
limitados por la afinidad. Sin asignación usan un proceso salvo `--workers N`.
Los folds de validación y los refits independientes de subsampling/bootstrap
usan procesos, un hilo numérico por worker y agregación ordenada en el padre.
Las fusiones conservan la caché serial de ajustes compartidos. Las semillas,
presupuestos científicos y el contrato de publicación son los mismos.
El ejecutor Full sin argumentos conserva su comportamiento; puede usar
`GRAPH02_WORKERS` para activar los procesos con el mismo límite de asignación.
El resumen registra CPU del padre y CPU medida de las tareas en workers por
separado; la RAM máxima de un worker no representa la RAM total del job.
Usar `--resume` en Screen permite recuperar los ajustes cacheados compatibles.

## Estabilidad de nodos y soporte de aristas

El contrato adicional `node_release` del manifiesto identifica cada escenario
por su `experiment_id` y conserva `primary_reference_id=R0` para comunidades.
La comparación metodológica usa el primer draw del panel común, con los mismos
IDs y semillas de remuestreo en todos los métodos. Full exige el presupuesto
final de ambas modalidades. El panel nativo, las perturbaciones de Mapper,
las máscaras, las fusiones y los draws adicionales conservan su papel descriptivo.
Los enlaces a experimentos idénticos no generan escenarios duplicados. Los
controles permutados y los grafos kNN quedan fuera de la caracterización.
Los escenarios sin refits publican denominador cero y soporte insuficiente.

I2 usa NMF regularizada en fuentes continuas. El mínimo y rango de cada columna
se aprenden en entrenamiento. La pérdida cuadrática en celdas observadas usa
pesos fijos por constructo, subdominio y dominio, y penaliza ambos factores.
Se elige el rango dentro del entrenamiento. De las inicializaciones convergentes
se conserva la de menor pérdida penalizada. La proyección NNLS fija H y se
abstiene ante evidencia insuficiente o valores por debajo del mínimo aprendido.
Los límites del catálogo se aplican solo a reconstrucciones y se auditan.
Las variables discretas mantienen donantes tipados. `SVD_BENCHMARK` y
`low_rank_regularized` identifican los contrastes históricos. Los errores
y coberturas por máscara y tipo están en `02_imputation_benchmark.csv`.
Las máscaras simuladas no identifican el mecanismo clínico de ausencia.

Cada nodo se compara con el mejor candidato por Jaccard sobre pacientes únicos
muestreados, con desempate por nombre local y asignación húngara secundaria.
Se guardan los fallos evaluables con Jaccard cero. Cada arista requiere un par
distinto de extremos recuperados, elegido antes de consultar el nerve. La tasa
conjunta usa ambos extremos evaluables. La conectividad usa ambos recuperados
y distintos. La fidelidad del soporte requiere un soporte original muestreado.
Wilson describe la frecuencia de remuestreo. El umbral técnico de estabilidad
se aplica por modalidad. La robustez exige ambas. Los valores de tres inicios
NMF en Full y veinte réplicas evaluables son parámetros técnicos propuestos
para revisión antes del Full clínico. Ningún escenario se aprueba automáticamente.

Las tablas privadas `02_node_membership.parquet` (incluye el indicador
`retained`), `02_node_stability.csv`, `02_edge_stability.csv`,
`02_edge_support.parquet`, `02_patient_topology.parquet`,
`02_node_resampling_audit.parquet` y `02_method_comparison.csv` comparten
`scenario_id`. El diagnóstico del vecino sin edge usa el mínimo de las
distancias reales entre miembros. El archivo `02_graph_frozen_geometry.parquet`
guarda lente, distancia, orden de pacientes, enlaces emitidos y parámetros de
Mapper. Para S3 se comprueba la proyección de la matriz codificada completa
en todas las componentes con tolerancias absoluta 1e-8 y relativa 1e-7.
Las otras rutas declaran sus límites de proyección. Graph04 queda deshabilitado.

Graph03 valida el inventario y los conjuntos de pacientes antes de describir
todos los escenarios congelados. `NO_STABLE_REFERENCE` y `PENDING_REVIEW`
permiten descripción. Los CSV `03_node_clinical_profiles`,
`03_patient_topology_profiles`, `03_edge_clinical_profiles` y
`03_edge_clinical_contrasts` distinguen episodio seleccionado y ventana
verificada. Solo se usan valores observados. La comparación local usa
A exclusivo, intersección y B exclusivo. Los grupos son disjuntos dentro de
cada arista. N1 incluye el linaje compartido y N2 es descriptivo.
La comparación entre escenarios alinea con I0 de la misma representación
y panel cuando existe, y con R0 histórico en los demás casos.

El atlas `02_graph_mapper_atlas.pdf` muestra todos los escenarios en el espacio
de la lente y su primera página está disponible también en PNG.
Los informes `02_graph_node_stability.html` y `03_graph_node_edge_characterization.html`
en `outputs/reports/studies/graph/<etapa>/` usan Plotly local, alias de paciente
y episodio, y una vista abreviada de los perfiles con supresión de celdas.
Las tablas individuales y los HTML son exclusivamente de uso local autorizado.
Los directorios personalizados conservan la publicación plana de los tests.
Para las verificaciones focalizadas se puede ejecutar
`python -m pytest -q tests/test_graph_node_edge_stability.py tests/test_graph02_reconstruction_v2.py tests/test_graph_pipeline.py`.

## Graph03 sobre el release congelado en HPC

```bash
python src/studies/graph/03_graph_community_characterization.py --preflight-only
python src/studies/graph/03_graph_community_characterization.py
```

Graph03 conserva los perfiles N1/N2 del snapshot de Graph02 y publica aparte
la caracterización de día 0 a seis meses calendario, ambos inclusive. Para
cada paciente y definición comparable se elige la primera colección válida.
Las mediciones pueden no estar disponibles el día 0. La trayectoria posterior
al índice mantiene su definición y tiene una sensibilidad después de la
ventana.

La ventana conserva controles de selección y procedencia de mediciones. Las
auditorías documentales N3 registran los requisitos de revisión y soporte.
Graph03 mantiene las tablas de compatibilidad con estado no estimable y el
resumen JSON declara `n3_inference_status: ARCHIVED`.
La ventana y su huella se definen en [baseline_window_03.yaml](../../../src/studies/graph/configs/baseline_window_03.yaml).
El [diseño y las limitaciones](graph03_baseline_6_months_design.md)
y la [migración de rutas](graph03_script_inventory_and_migration.md)
describen los artefactos y las puertas de revisión.

## Qué ejecuta Graph02

* S0–S4 conservan las funciones históricas de selección, escalado y PCA. S3 y S4
  mantienen idénticas columnas; S4 balancea grupos LAB. R0 es un alias exacto de S3
  y la referencia fija; R1 corresponde a S4. No se elige referencia por outcomes.
* R2 realiza MFA jerárquico por subdominio y dominio clínico transversal. D01–D07
  son candidatos; D08/D09 son contexto. El YAML contiene **candidatos pendientes**,
  con nombres exactos y sin inferencia clínica por coincidencias de texto. Sin
  aprobación clínica, R2 puede ejecutar como `EXPLORATORY_PROVISIONAL` si pasa
  elegibilidad técnica, temporalidad basal y al menos dos dominios activos.
  `clinical_release` exige aprobación humana y unidades/temporalidad verificadas;
  una fuente técnicamente insegura se excluye con razón. Las 16 fuentes salivales,
  oculares y SF-36 están mapeadas exactamente; el join usa la fuente original,
  incluso en codificaciones `__binary`/one-hot. El linaje conocido y los pesos por
  constructo evitan contar derivados como ensayos independientes.
* R3 calcula Gower por variable fuente mixta y usa MDS métrico sólo como lente.
  DBSCAN recibe la distancia Gower precomputada. R4 usa FAMD cuando hay nominales;
  los niveles one-hot de una fuente cuentan como una variable mixta.
* D1–D6 separan lente y espacio de clustering; la rejilla Mapper predefinida es
  6/8/10 cubos × 0.30/0.40/0.50 de solapamiento. Cada celda tiene submuestras
  preliminares según YAML (10 en este protocolo), sin afirmar estabilidad final. UMAP es secundario y produce una
  limitación explícita si no está instalado.
* R0/R2/R3 elegibles tienen **200 submuestras al 80% sin reemplazo**. Los otros
  escenarios tienen el presupuesto secundario de 60. Bootstrap clásico, separado,
  usa **100 réplicas para R0 y R2 estimable**, refita con multiplicidades y
  representa cada paciente único una vez en Mapper. R3 usa 200 submuestras solo
  si pasa cobertura y estructura preespecificadas; de lo contrario usa 60.
  Los filtros, imputación, escalado, reducción y topología se refitan en cada réplica.
* El matching es Hungarian uno-a-uno sobre uniones de nodos, con auditoría de
  splits/merges, denominadores de ejecuciones válidas y comunidades evaluables,
  intervalos Wilson y coasignación. Los empates, pacientes no cubiertos y
  comunidades sin soporte se conservan; una comunidad no se denomina rama.
* Se ejecutan ablations por familia/dominio aplicable, panel con unidades válidas,
  permutaciones que conservan marginales y máscaras, controles de observación y
  estratos administrativos, y k-medoids/aglomerativo con K=2–5 y refit por submuestra.

* A5/context_excluded excluye D08/D09 y roles contextuales **antes de cada refit**
  de selección, redundancia, imputación, escalado, PCA y Mapper. No altera R0.
  A1/D01–D07, A2/familia y A6/constructos documentados tienen refits completos
  y presupuesto secundario. No se selecciona la rejilla por mayor cobertura.
* M0 fija las máscaras a fuentes/constructos R0, colapsando codificaciones y
  derivados documentados. Conserva estados explícitos, incluidos `unknown_detail`,
  sin interpretar un dato ausente como negativo. N2a usa solo máscaras y distancia
  Hamming balanceada por familia; N2b solo administración verificada y Gower;
  N2c combina distancias con pesos 1/2; N2d balancea dominios/instrumentos.
  Máscaras idénticas y totalmente observadas/ausentes se auditan y no se perturban
  artificialmente. Sin variabilidad se registra `NOT_ESTIMABLE`. El N2 histórico
  sigue etiquetado como mezcla de ausencia y administración.
* M1 combina valores R0 e indicadores con pesos de energía 1/2 y refits; N5
  permuta filas completas de máscaras; N6 permuta dentro de estratos amplios de
  protocolo/era cuando hay soporte. Se usan 199 permutaciones preespecificadas,
  p=(1+extremos)/(B+1), distribución nula e intersecciones auditadas. Son pruebas
  exploratorias múltiples: no identifican MCAR/MAR/MNAR ni mecanismos causales.
* Regresión logística regularizada diagnostica cobertura con cargas por
  familia/dominio y, por separado, administración. Imputer/scaler se entrenan en
  cada fold de CV estratificada repetida. Los percentiles son distribución de CV,
  no un IC de observaciones independientes. Cada contraste reporta n, soporte,
  universo completo y asignaciones duras comunes; los no cubiertos no son clase.
* La auditoría de cobertura usa los cubos exactos y los nodos emitidos de Mapper,
  distinguiendo cubos pequeños, ruido DBSCAN, nodos descartados y razón no resuelta.
  Registra distancias kNN, soporte local, bordes de cubos, carga observacional y
  efectos con bootstrap por paciente; no reasigna pacientes. N3 usa bandas de
  edad fijas, y protocolo solo usa aliases estructurales documentados.

El comando sin flags genera todos los CSV, figuras PNG/PDF aplicables, resumen
con cifras de ejecución, inventario de figuras no estimables, pesos y auditorías.
El descriptor `02_graph_release_manifest.json` registra la referencia, las
representaciones elegibles y el estado científico. Los archivos por paciente son
de uso interno restringido.

## Sensibilidad factorial histórica de missingness en Graph02

`configs/missingness_methods_02.yaml` activa `factorial_missingness_v3` al
ejecutar Graph02 o el ejecutor integral. Se ejecuta por separado para R0 y R2
con sus pacientes basales, columnas codificadas y configuración de Mapper. A
es la referencia histórica. B reconstruye valores, C añade la máscara clínica a
A y D combina la **misma** reconstrucción de B con la **misma** máscara de C.
Los controles MDS sobre distancia clínica, -I/-M históricos, -D y -DG quedan
identificados por separado. El registro cubre los seis contrastes dentro del
factorial, los contrastes históricos y de lente, los cruces con -D/-DG y
R0 frente a R2 en cada condición.

- **Procedencia.** La máscara se construye antes de imputar. Los códigos
  explícitos en `__missingness_reason` y los estados documentados de fuente
  distinguen indicación clínica, protocolo/era/visita, estructura y calidad.
  `not_requested` sin motivo queda como desconocido. La máscara primaria usa
  observado frente a ausencia clínica documentada y exige dos dominios
  compartidos y al menos 40% del peso. El peso principal es 0.25. Se auditan
  0, 0.10 y 0.50, y los umbrales de soporte 25% y 50%. Los pares indefinidos
  se conservan como NA. Peso cero conserva la distancia, la lente y Mapper
  de la representación base. Un constructo con derivación sin regla validada
  o ausencia estructural puede requerir el control de mediana del panel común.
- **Reconstrucción.** Mediana histórica y mediana/moda se comparan con bajo
  rango regularizado en continuas, cadenas ridge/logística penalizada por
  fuente y cadenas PMM con cinco donantes de entrenamiento. Los ordinales
  se tratan como categorías de niveles legales. Si la referencia conserva solo
  parte de una codificación nominal, se usa la proyección de niveles documentada
  en el catálogo. Los folds externos e internos
  separan identidades, incluso con multiplicidad bootstrap. Se ocultan 10% y
  20% de observaciones en réplicas aleatorias, por instrumento o dominio,
  dependientes de contexto observado y bajo un MNAR simulado. Se excluyen
  predictores reservados. Las observaciones originales se conservan y las
  faltantes con motivo desconocido se consideran elegibles solo como supuesto
  de reconstrucción cuando se mantiene el panel basal.
- **Selección.** Se requieren 80% de repeticiones exitosas, 80% de cobertura
  de predicción, 2% de mejora pareada respecto de mediana/moda, un límite
  inferior del intervalo bootstrap por paciente mayor que cero y un máximo de
  0.10 de deterioro de pérdida estandarizada por dominio y tipo. Se audita
  también la regla histórica de 100% de repeticiones. La selección usa
  reconstrucción y soporte. Las métricas de Mapper y los desenlaces quedan
  fuera de la selección.
- **Incertidumbre.** Las 20 realizaciones de PMM, si procede, reestiman con
  bootstrap por paciente y muestrean donantes/categorías. Se reportan como
  sensibilidad empírica de imputación. Se separan las realizaciones sobre la
  cohorte fija de los refits de pacientes, con un diseño anidado reducido de
  una realización por refit. El delta simétrico ±0.5 desplaza valores continuos
  por escala de entrenamiento o inclina probabilidades de niveles ordenados.
  Se aplica dentro de motivos elegibles por separado. El nominal sin dirección
  preespecificada queda fijo. Estos escenarios dependen de supuestos y no
  identifican el mecanismo de ausencia.
- **Topología y falsación.** Se solicitan 60 submuestras, 20 bootstrap
  clásicos y 20 submuestras para pesos alternativos, además del presupuesto
  histórico de las referencias. El contrato vigente aporta los umbrales de
  soporte y matching. ARI/NMI se estiman sobre asignaciones duras compartidas
  con soporte. La coasignación guarda `n_same` y `n_evaluable`, tanto
  para asignaciones duras como para uniones de nodos con solapamiento.
  Se conservan controles N2a–N2d, M1 y N5/N6. El factorial añade máscaras
  clínicas, administrativas y ampliadas, y permutaciones de filas completas
  con y sin estratos administrativos.

Los nuevos archivos usan el prefijo `02_graph_missingness_`. El resumen
`factorial_summary.md` enlaza el registro, las comparaciones, la cobertura,
los intentos y las decisiones. El manifiesto aditivo
`missingness_sensitivity.factorial_v3` registra configuración, estados y
hashes de artefactos. Los CSV de celdas, membresía y pares quedan restringidos
al entorno autorizado. Las figuras agregadas se generan con sus CSV de
respaldo y el umbral de publicación de Graph02. La decisión técnica y la
recomendación de revisión se registran por separado. Las variantes son
sensibilidades y el conjunto definitorio que lee Graph03 sigue siendo el del
contrato histórico. Se usan las dependencias CPU existentes en
`requirements.txt`.

### Auditoría y reproducción clínica

`CLINICAL_VALIDATION_PENDING`. La auditoría histórica documenta R0-I como
no estimable por nominales no soportados y R2-I por falta de un rango
validado. Las razones clínicas de R0-M y R2-M siguen sin verificarse. Si la
corrida anterior está disponible en el destino habitual, Graph02 audita el
descriptor y los intentos disponibles antes de reemplazar los archivos.
Si no se dispone del bundle previo se registra `SOURCE_UNAVAILABLE`.

Desde la raíz del repositorio, en el entorno autorizado:

```bash
python src/studies/graph/02_graph_representation_sensitivity.py --preflight-only
python src/studies/graph/02_graph_representation_sensitivity.py
```

El preflight requiere el parquet de Step10
`data/analytic/10_build_integrated_longitudinal_dataset/10_integrated_longitudinal_clinical_episode.parquet`.
En `outputs/tables/studies/pharma/00_profile_labs/` requiere el bundle
Pharma00 compatible con ese parquet, con `00_pharma_graph_lab_candidates.csv`,
`00_pharma_profile_summary.json`, `00_pharma_graph_lab_selection_audit.csv` y
`00_pharma_lab_profile.csv` (o el nombre indicado en el resumen Pharma00).
La tabla
`data/analytic/blockA/11_integrated_baseline_characterization/11_integrated_baseline_patient_level.csv`
aporta edad de diagnóstico cuando está disponible. El mapa
`src/studies/graph/configs/graph_s4_lab_group_map.csv` se conserva en el repositorio.
El preflight y las pruebas sintéticas verifican el contrato técnico.

## Archivos vigentes

Cada etapa reemplaza sus propios archivos en su carpeta de siempre. Las etapas
calculan primero en un temporal y publican el resumen al completar sus archivos.
En caso de error, queda el último resultado completo y se registra un
`*_failure.json` con el estado del intento fallido.

| Etapa | Carpeta bajo `outputs/tables/studies/graph/` |
|---|---|
| Graph01 | `01_run_topological_phenotyping/` |
| Graph02 | `02_graph_representation_sensitivity/` |
| Graph03 | `03_graph_community_characterization/` |
| Ejecutor integral | `run_graph_study/` |

Graph01 conserva la jerarquía habitual de figuras, QC y logs bajo `outputs/`
y de intermedios analíticos bajo `data/analytic/studies/`. Graph02 y Graph03
publican las figuras bajo `outputs/figures/studies/graph/`. Los CSV que
respaldan las figuras llevan el sufijo `_source.csv`.

Graph03 comprueba la cohorte, las membresías y el QC de la salida actual de
Graph02. El ejecutor integral corre Graph02 y luego Graph03 sobre el release
recién publicado. `graph_study_results_summary.md` informa el estado y los
resultados de ambas etapas. Graph01 se ejecuta por separado.

## Qué ejecuta Graph03

* Flujo de pacientes, denominadores, tabla basal y missingness por comunidad.
* N1 (`N1_DEFINING`) describe las variables que definieron Mapper. N2
  (`N2_RELATED`) describe componentes, derivados o constructos relacionados.
  Ambos conservan roles, linaje y bloqueo de inferencia circular.
* Contexto Pop descriptivo, con ARI/NMI y denominadores auditados. Los estados
  inválido, ausente y `Unclassified` se distinguen de la ausencia de comunidad.
* R0 conserva el papel de referencia congelada. R1, R3 y R4 son comparadores
  técnicos. R2 conserva su interpretación clínica provisional. Las reglas de
  supresión y de complemento pueden retener figuras N1/N2 completas.
* Elegibilidad longitudinal explícita y modelos mixtos parsimoniosos con
  `tiempo × comunidad`, intercepto por paciente y tiempo real irregular posterior
  a la fecha basal congelada. Se comprueban soporte, rango y convergencia.
  Transiciones observadas de Pop son descriptivas, no movimiento por el grafo.
* Los controles de independencia, estabilidad y soporte siguen aplicándose
  a los artefactos de compatibilidad. La inferencia N3 queda archivada.

## Diagnóstico y compatibilidad

Estos parámetros son opcionales:

```bash
python src/studies/graph/run_graph_study.py --pipeline-config /ruta/pipeline.yaml
python src/studies/graph/run_graph_study.py --preflight-only
python src/studies/graph/03_graph_community_characterization.py --graph02-release /ruta/runs/ID/02_graph_release_manifest.json
```

`--output-dir` permite indicar el directorio de salida. El preflight del
ejecutor integral comprueba las fuentes de Graph02. El preflight de Graph03
comprueba las salidas actuales de Graph02. Los comandos de diagnóstico guardan
su estado de preflight sin reemplazar el resumen del análisis completo.

Graph01 conserva su interfaz. Las funciones históricas Graph02 viven ahora en
`src/_internal/studies/graph/stage02/s02_legacy.py`, con exports de compatibilidad desde el script numerado.
La CLI histórica, incluidos `--config`, `--canonical-config`, `--quick-exploratory`
y `--allow-without-lab`, sigue disponible explícitamente:

```bash
python src/studies/graph/02_graph_representation_sensitivity.py --preflight-only
```

Los CSV históricos no se sobrescriben. La ejecución completa conserva también los
nombres principales de membresía, estabilidad, feature sets, resumen y pesos S4;
los artefactos normalizados del manifiesto son la interfaz de Graph03. El estimador
nuevo añade matching uno-a-uno y distingue subsampling de bootstrap; no se debe
comparar una métrica legacy sin comprobar método y denominador.

## Validación y privacidad

```bash
python -m pip install -r src/studies/graph/requirements.txt
python -m pytest -q tests/test_graph_pipeline.py tests/test_graph_representation_sensitivity.py tests/test_graph_bootstrap_qc.py tests/test_graph_feature_catalog.py tests/test_graph_lab_contract_v2.py tests/test_graph_lab_ingestion.py tests/test_topological_phenotyping.py
```

La CI utiliza únicamente fuentes sintéticas. Los CSV de pacientes, nodos,
coasignación y réplicas permanecen bajo `outputs/` ignorado por Git, dentro de la
infraestructura clínica autorizada; no se publican en GitHub. La aprobación del
mapa clínico, la comprobación de fechas/unidades reales y la ejecución definitiva
en HPC siguen dependiendo de fuentes y revisión clínica reales.

Ver [inventario y límites de implementación](graph02_03_implementation.md).

## Sensibilidad transversal histórica a datos faltantes (Graph02)

Las variantes históricas incluyen `R0-I`, `R0-D`, `R0-M`, `R2-I`, `R2-D` y
`R2-M`, definidos en [configs/missingness_methods_02.yaml](../../../src/studies/graph/configs/missingness_methods_02.yaml).
Son sensibilidades no definitorias: mantienen las fuentes y pacientes de su
referencia. R0/S3 y R2 conservan sus cálculos, presupuestos de 200 submuestras y
100 bootstrap, tablas y membresías. R1, R3, R4 y S0–S4 reciben auditoría de
missingness, familias/dominios y comparabilidad de pares. R0 frente a R2 mezcla
selección, ponderación y geometría; ese contraste no aísla missingness.

| Variante | Pregunta y método | Límite explícito |
| --- | --- | --- |
| `-I` | Reconstrucción de bajo rango regularizada con pesos singulares ajustados por familia R0 o constructo → subdominio → dominio R2; después se ejecuta la representación original | No equivale a `missMDA::imputeMFA`. Paneles con nominales no soportados quedan `NOT_ESTIMABLE`, sin excluirlos o imputar sus niveles continuamente |
| `-D` | Diferencias robustas de resultados compartidos, una contribución por fuente/constructo, ponderación jerárquica | Mínimo dos familias/dominios y 40% de peso compartido; matrices incompletas quedan `NOT_ESTIMABLE`, conservando NA y su auditoría; nunca se rellenan pares |
| `-M` | Distancia clínica más desacuerdo de estados de disponibilidad del propio panel | Peso principal 0.25, contrastes 0.10 y 0.50. Peso cero conserva exactamente el objeto de referencia. M1 histórico no es un alias |

El benchmark histórico con SVD minimiza residuo cuadrático observado ponderado con penalización
nuclear y rango máximo preespecificado. Inicializa con medianas del entrenamiento,
ajusta normalizaciones singulares sólo en ese entrenamiento y las congela durante
la reconstrucción. Alterna SVD con contracción fija del 10% del primer singular
inicial y restauración exacta de celdas observadas. Evalúa rangos 2/3/4 con diez
particiones de pacientes; alterna enmascaramiento artificial por fuente e
instrumento, al 10%. Los factores, límites, escalas y pesos se ajustan sin los
pacientes de evaluación; éstos sólo ajustan sus propios scores mediante ridge
0.10 sobre sus resultados disponibles. El criterio es MAE normalizado ponderado
por celdas ocultadas; nunca outcomes ni comunidades. Tolerancia relativa 1e-5,
máximo 200 iteraciones: falta de soporte, exceso de memoria o no convergencia
producen `NOT_ESTIMABLE`, sin fallback silencioso. Las observaciones originales
se conservan, las binarias mantienen sus niveles y las ordinales su orden
previamente validado upstream. No se acepta una etiqueta nominal como continua.

Las distancias `-D` pueden incumplir la desigualdad triangular. MDS métrico es
sólo una lente sobre una matriz completa; DBSCAN recibe la disimilitud original,
no las coordenadas MDS. Se reportan constructos/dominios compartidos, fracción
de peso, pares no estimables y pacientes sin vecinos fiables. Los cortes 25% y
50% son sensibilidades fijas, sin optimizar cobertura. Los niveles one-hot
cuentan una sola vez. Las máscaras se construyen antes de imputar, deduplican
linaje de fuentes y conservan `observed`, `missing`, `partial`, `unknown_detail`
y razones upstream disponibles. No se infiere una ausencia administrativa o
estructural cuando no está documentada. D08/D09 permanecen fuera del panel R2;
los bloques administrativos no entran en las máscaras clínicas.

Cada variante principal solicita 60 submuestras; `-I` añade 20 bootstrap clásicos.
Cada sensibilidad de peso/corte solicita 20 submuestras sin cruzar la grilla
Mapper. Imputación, pesos, escalas, máscaras, reducción y Mapper se reajustan en
cada réplica sobre el panel congelado; no se submuestrea una matriz completada
previamente. Son cálculos CPU. El coste
crece especialmente con la validación de rangos dentro de cada refit. No requieren
GPU. El test sintético incluye un panel de 159 × 98 y control de memoria.

En la carpeta de Graph02, los CSV `02_graph_missingness_*` contienen registro
de métodos, paneles, estados agregados, reconstrucción, soporte de distancias,
comparaciones geométricas y comunitarias, cobertura, estabilidad y QC. Se separan
`FAILED` y `NOT_ESTIMABLE`; una variante secundaria fallida limita el release y
no reemplaza la referencia. Los CSV internos de membresías, componentes de
distancia y soporte por pares no son productos públicos. Las siete figuras
PNG/PDF incluyen CSV fuente, denominadores y supresión de nodos/celdas menores
a `minimum_publication_cell`. El resumen técnico no declara fenotipos validados,
causalidad del proceso de observación ni progresión temporal.

El descriptor registra la función de sensibilidad, la versión del estimador
y los estados de las variantes. Graph03 usa sus agregados para el contexto y
las representaciones elegibles de Graph02 para la caracterización clínica.

Pruebas sintéticas y regresión:

```bash
python -m pytest tests/test_graph_missingness_variants.py tests/test_graph_pipeline.py \
  tests/test_graph_representation_sensitivity.py tests/test_graph_missingness_v2.py \
  tests/test_graph_clinical_domain_mapping_v2.py tests/test_graph_coverage_diagnostics_v2.py \
  tests/test_graph_bootstrap_qc.py -q
```

La ejecución real sin flags se intentó en el entorno de implementación del
2026-10-29 y se detuvo antes del análisis: falta
`data/analytic/10_build_integrated_longitudinal_dataset/10_integrated_longitudinal_clinical_episode.parquet`.
No se generó ni publicó un release clínico ni se sustituyeron fuentes privadas
por datos sintéticos. La verificación funcional usa fuentes sintéticas con el
contrato Pharma00, comprueba identidad SHA256 de ocho salidas históricas al
activar las variantes y compatibilidad con el lector Graph03. La corrida real
completa queda pendiente de disponer de los insumos privados autorizados.

Referencias: Josse y Husson, *missMDA* (2016), DOI
[10.18637/jss.v070.i01](https://www.jstatsoft.org/article/view/v070i01);
[`missMDA::imputeMFA`](https://search.r-project.org/CRAN/refmans/missMDA/html/imputeMFA.html).
La validación con enmascaramiento artificial no identifica el mecanismo real de
missingness; estabilidad técnica no establece validez clínica.

### Graph03 clínico y longitudinal sobre Screen congelado

```bash
python src/studies/graph/03_graph_community_characterization.py --screen-clinical-plan --preflight-only
python src/studies/graph/03_graph_community_characterization.py --screen-clinical-plan
```

Los perfiles de reconstrucción sin `--output-dir` escriben en
`outputs/tables/studies/graph/02_graph_representation_sensitivity/reconstruction/{clinical,synthetic}/<perfil>/<etapa>/`.
La ruta estable permite repetir una publicación. Un directorio de salida
explícito conserva la interfaz versionada de reproducción. El preflight
normal de Graph02 escribe en su propio subdirectorio `preflight/`.

El modo lee `outputs/graph02_reconstruction/clinical/screen/16f1031bef75281d6bed7e20/release`.
Acepta una copia mediante `--graph02-release` y, si se trasladó el Parquet
Effective, `--effective-input`. Comprueba los hashes, empareja las seis comunidades
por igualdad exacta de conjuntos, y verifica el episodio basal y los denominadores
fijados antes de estimar efectos. Los resultados quedan bajo
`outputs/tables/studies/graph/03_graph_community_characterization/screen` o en `--output-dir`.

| Contraste | Grupo focal | Comparador |
|---|---:|---:|
| C0 vs. complemento | 71 | 88 |
| C0 vs. complemento cubierto | 71 | 60 |
| C0 duro vs. otras asignaciones duras válidas | 46 | 63 |
| C0 vs. complemento en soporte clínico ≥70 % | 40 | 67 |
| C0 vs. complemento en soporte clínico ≥80 % | 34 | 54 |
| C2 vs. complemento, secundario | 29 | 130 |

Cobertura y soporte restringen la unión original. El contraste duro usa la
etiqueta dura original, que puede diferir de una pertenencia solapada. El soporte
promedia los seis dominios clínicos evaluables con el mismo peso y excluye la
inaplicabilidad estructural. El complemento principal incluye 28 pacientes sin
cobertura. C0 describe una región central exploratoria de la cohorte.

- La tabla basal usa los valores observados del episodio seleccionado. Los
  contrastes cuantitativos incluyen diferencia de medianas y diferencia de
  desviación absoluta media respecto a la mediana común de la cohorte. Las
  proporciones se contrastan en su escala original. Los intervalos bootstrap por
  paciente son puntuales y condicionales a la membresía y a la mediana común.
  Las sensibilidades basales se limitan a actividad, síntomas, inmunología,
  hematología y mediciones glandulares fijadas en el código.
- El perfil C1–C4 compara cada comunidad con C0, informa el solapamiento y
  reutiliza la misma extracción de cada paciente compartido en ambos grupos
  de una réplica. El mapa de calor muestra delta de Cliff o diferencia de
  prevalencia con signo. Solo se contabiliza C5. Las correlaciones de Spearman
  usan la distancia al centroide global de la lente congelada y se presentan
  para la cohorte, C0 y no-C0.
- El mapa de 107 constructos identifica coincidencias directas y parciales con
  dominios de ESSDAI e ítems de ESSPRI. La interpretación basal de ambos
  instrumentos debe considerar ese solapamiento con la geometría.
- Las tablas longitudinales usan puntuaciones observadas vinculadas al episodio
  clínico de Effective. El tiempo se mide desde el basal congelado hasta la
  fecha del episodio, cuya vinculación se verifica por clave. La fecha exacta
  de administración del instrumento puede diferir. Las pendientes usan
  `grupo × tiempo` con errores agrupados por paciente. Se muestran tamaños de
  muestra, disponibilidad, seguimiento y cambios respecto a los valores
  basales observados. Las sensibilidades principales ajustan por nivel basal
  o restringen a pacientes con observaciones repetidas. La selección de visitas
  y la disponibilidad desigual limitan la interpretación de las pendientes.
  Los intervalos son exploratorios y no se calculan valores p. Si falta el
  Effective congelado, las estimaciones que lo requieren se marcan como no
  estimables.

## Frozen Screen demographic sensitivity

Run from the repository root on HPC with the frozen Screen release and its
original Effective source available. The preflight verifies the release,
cohort, fixed panel, and reference lens and Mapper replay. The full command
adds the single demographic ablation and the independent original-C0
recruitment audit. See the [versioned plan](../../../src/studies/graph/configs/demography_ablation.json)
for the pinned experiment, seed, and decision rules.

```bash
PY=/usr/local/Anaconda/envs/py3.10/bin/python
"$PY" src/studies/graph/02_graph_demography_ablation.py --preflight-only
"$PY" src/studies/graph/02_graph_demography_ablation.py
```

The audit writes restricted aggregate artifacts to
`outputs/graph02_demography_ablation/`. Use `--graph02-release` for a relocated
copy and `--effective-input` for the identical Effective bytes at a new path.
Enrollment protocol and year require a reviewed source. Without one, the audit
reports the selected baseline calendar year and, when supported by the frozen
Effective schema, the selected episode's source protocol.

Pass `--enrollment-contract` with an internal JSON descriptor for a reviewed,
locally linked Parquet export. The descriptor uses these fields.

| Field | Value |
| --- | --- |
| `schema_version` | `graph02.reviewed_enrollment.v1` |
| `release_id` and `effective_sha256` | Frozen Screen release directory ID and Effective file hash |
| `artifact` and `sha256` | Parquet path relative to the descriptor and its SHA-256 |
| `source_id`, `schema_or_codebook`, and `linkage_review` | Internal references identifying the source, field definitions, and completed linkage review |
| `protocol_semantics` | `authoritative_enrollment_in_both_target_protocols` |
| `date_semantics` | `actual_protocol_enrollment_date` |
| `fields` | Object mapping `patient_id`, `clinical_episode_id`, `protocol`, and `enrollment_date` to documented Parquet column names |

Each enrollment record must link to the selected clinical baseline episode
through both keys. A patient can have separate verified enrollment rows for
both target protocols. Their earliest verified date supplies the year when
both dates are resolved. External use requires institutional disclosure review.


### Diagnóstico focalizado antes de Full

El entry point de Graph02 admite `--profile screen --stage diagnostics` (datos
clínicos canónicos) y `--profile smoke --synthetic --stage diagnostics` (fixture).
No ejecuta Mapper, refits topológicos ni Graph03. Las salidas se publican en
`reconstruction/clinical/screen/diagnostics/` o
`reconstruction/synthetic/smoke/diagnostics/`, sin modificar los releases.

Los diagnósticos anteriores compararon 100/300/500 iteraciones de NMF con tres
inicializaciones, las políticas ROW_ABSTAIN y EXCLUDE_INCOMPATIBLE, y la
codificación factorial NOMINAL_ONLY frente a NOMINAL_BINARY. Mantener los
resultados anteriores para comparación. Se adoptan 300 iteraciones para NMF
únicamente (SVD sin cambios) y EXCLUDE_INCOMPATIBLE como sensibilidad I2.
Smoke conserva 50 iteraciones. La proyección excluye las coordenadas negativas
del ajuste NNLS, conserva las observaciones originales y exige rango completo
y suficientes coordenadas en los pacientes afectados. No hay ABB de continuas.
El control ROW_ABSTAIN sigue disponible mediante la configuración existente.
La cobertura recuperada no demuestra menor error ni superioridad clínica.

Se adopta NOMINAL_BINARY para la imputación FAMD; NOMINAL_ONLY permanece
disponible como control. Ordinales, conteos y puntuaciones conservan el
tratamiento numérico previo, sin validar distancias iguales entre categorías
ordinales. No se modifica la representación downstream. Los factores tienen
etiquetas únicas, reversibles a niveles observados. Los errores de R se
clasifican sin copiar datos clínicos desde stderr. Los reintentos acotados
reducen el límite de rango únicamente para errores explícitos de rango o
convergencia; no garantizan validez científica.

En PCA/FAMD, las variables sin variación visible (incluido un dummy inactivo
en PCA) se excluyen únicamente del ajuste factorial como fuentes completas.
Se preservan ejes, tipos y observaciones; sus objetivos permanecen
UNRESOLVED sin ABB. Se informa cada fuente excluida y sus denominadores.
No se autoriza un grafo incompleto ni se cambia el panel canónico. Si el
subpanel activo carece de soporte mixto o de observaciones por paciente,
se conserva el gate. R2/R3 mantienen sus estados.

La etapa diagnostics actual repite solo MNAR 20% con I0/I5 sobre los mismos
paneles y máscaras. Los paneles COMMON exactamente equivalentes se vinculan
a NATIVE sin repetir el ajuste. Revisar los CSV de benchmark, diagnóstico y
manifiesto por design, diagnostic_variant, representation, panel y
mask_sha256. No mezclar métricas transductivas con inductivas.

### Comparabilidad topológica

Los escenarios principales de valores I0/I5 (I5 en R0/R1/R4), los valores
COMMON principales, la fusión I0 B1/B2/B3 y sus controles de solo máscara
usan un presupuesto PRIMARY_PAIRED: Full conserva 200 subsamplings y 100
bootstraps, Screen aplica sus límites existentes. N2a–N2d también usan los
dos presupuestos primarios. Las otras sensibilidades con presupuesto
reducido se identifican como SECONDARY_EXPLORATORY. Las semillas y el orden
basal son comunes: comparar hashes de muestras por modo e índice de réplica,
incluidas multiplicidades. No interpretar como comparable una clasificación
de diferente presupuesto. Los fallos R conocidos quedan registrados por
réplica. No se relajan criterios de recuperación.

I0 completa B1/B2/B3 × 0, .05, .10, .20, .30, .50, 1. Peso cero se conserva
como geometría de fusión sin observación y se compara explícitamente con
el espacio de valores nativo; no es alias automático del grafo nativo.
Peso uno enlaza al control de observación correspondiente. No reutilizar
refits entre representaciones a partir de la sola igualdad del panel
completo. Los demás imputadores conservan su rejilla previa. No promover
fusiones a referencia clínica basándose en estabilidad.

El CSV de estabilidad incluye size_stratum (le10, 11_20, 21_40, gt40).
La comparación de métodos incluye, por estrato, nodos totales, clasificados
por ambos remuestreos, robustos, no clasificados, frecuencias y recuperación
media condicionadas a clasificación. Los denominadores cero producen NA,
no estabilidad cero. Incluye también nodos emitidos excluidos y mínimos
de soporte. Son resúmenes descriptivos de nodos solapados, sin inferencia
independiente ni elección retrospectiva de umbrales.

El perfil de missingness distingue oportunidades documentadas sí/no y
desconocidas, aplicabilidad, razones y estratos de protocolo y era
calendaria de cinco años basada en la fecha ancla existente. Los estratos
de era no identifican cambios de protocolo. Effective y sus sidecars de
procedencia documentan disponibilidad/transformación de valores, no
necesariamente oportunidades de colección. No traducir nulos o decisiones
de armonización en ausencias clínicas o motivos documentados. Las fuentes
de evidencia opcionales no configuradas permanecen indisponibles y B4/B5/B6
conservan sus gates. No reconstruir el upstream.

Ejecutar pruebas sintéticas, diagnostics focalizado y Smoke completo antes
de revisar si procede Screen completo. No ejecutar Full ni Graph03 sin
validación de los resultados y autorización posterior.

Referencia: Josse y Husson (2016), Journal of Statistical Software, 70(1),
doi:10.18637/jss.v070.i01.


## Full HPC: parallel execution and equivalence

Use `sbatch src/studies/graph/run_graph_full.sbatch` from the repository root
after validation. The launcher requests 32 CPUs, 192 GB and 96 h on norm,
loads the existing provisioned Graph environment, and uses one BLAS/OpenMP
thread per process. It runs only Graph02 with the canonical Full profile and
the existing verified resume cache. No scientific parameter is changed.

- Reconstruction benchmark: prepare each training-only fold and its artificial
  masks once; distribute fold/method tasks. Evaluate every mask with one fitted
  chain/forest before releasing it. Retain held-out predictions for pooled
  scores. A deterministic I0 reference is recomputed within each method task;
  reference metrics and masks are published only once.
- Full-cohort reconstruction: preserve the draw-zero stopping rule and original
  seeds; compute independent remaining draws in workers. Parent publishes
  results. Reuse NATIVE/COMMON completion only on exact typed input equality
  (values, metadata, applicability, opportunity, reasons; selected encodings
  also checked for native factorial completion).
- Stability: group candidate generation by representation, resampling mode
  and ordered patient draw. Prepare the sample once across its methods and
  weights, including bootstrap multiplicities. Reuse compatible value spaces
  and observation distances within that task. Each fusion still constructs
  its own distance/lens and Mapper graph. Candidate hashes, matching,
  denominators, gates and budgets remain unchanged. Keep groups bounded by
  representation rather than storing every representation's candidate graphs
  simultaneously. Expected numerical/support failures retain their status;
  unexpected group execution failures stop publication rather than hide
  incomplete computations.
- Independent observed-value permutations run in workers. R dependency checks
  are cached per worker/runtime, while every required missMDA fit still runs.
  Workers use bounded joblib batches; only the parent aggregates and publishes.
  Full-cohort scenario construction, legacy control orchestration, matching,
  consensus, figures and reporting retain their existing structure.

No new dependencies or clinical outputs. The existing log records phase and
group elapsed times, not estimated speedups. Run focused computational
equivalence tests first:

```bash
source /data/salazarda/data/graph_env.sh
"$PY" -m pytest -q tests/test_graph02_reconstruction_v2.py \
  -k "grouped_refits_match or draw_local_preparation or parallel_benchmark or bounded_ordered_map"
```

Then run the synthetic serial/parallel release comparison:

```bash
"$PY" -m pytest -q tests/test_graph02_reconstruction_v2.py \
  -k "parallel_smoke_equivalence"
```

Finally, on the authorized clinical HPC only, check a small subset of real
refits and a paired I0/I4 benchmark without publishing any datasets:

```bash
GRAPH02_CLINICAL_EQUIVALENCE=1 "$PY" -m pytest -q tests/test_graph02_reconstruction_v2.py -k clinical_parallel_equivalence
```

This opt-in test uses the canonical input preparation and compares individual
versus grouped refits for both resampling modes. It checks a small clinical
benchmark with two folds, two draws and one MCAR mask. These are validation-only
budgets, never changes to the Full profile. Keep any failing clinical test
output local because diagnostics may contain analytic patient identifiers.

Verify metrics, provenance/attempt status, masks, node and edge recovery and
scenario denominators before Full. Timings and warning telemetry need not
match. Tests use isolated temporary synthetic outputs; no clinical dataset
is rebuilt. The existing clinical Screen is retained. Full is not a clinical
reference approval, and Graph03 must not run automatically.


## Graph03: consolidated node, edge and observation characterization

Graph03 consumes a frozen Graph02 release. Standalone execution without
arguments reads the canonical clinical Full manifest under
`02_graph_representation_sensitivity/reconstruction/clinical/full/release/`.
`--screen` reads the corresponding Screen and writes the separate
`03_graph_community_characterization/screen/` destinations. Use
`--preflight-only` to check the inputs without performing characterization.
The historical `--screen-clinical-plan` remains pinned to its historical
release and must not be used with the corrected Screen. Explicit
`--graph02-release` remains supported. The combined study API still passes the
exact release it just produced; no search for a latest run or automatic fallback.

The exhaustive scenario and object inventories preserve the original Graph02
identifiers, dual-mode stability, size, support and limitations. The detailed
policy is fixed independently of all clinical outcomes: draw-zero values
(all estimable representations, panels and imputers), historical maps,
I0/I1 fusion at weight zero or 0.50 for B1–B3 when present, B1–B3 mask-only
maps and the four standalone observation controls. Other settings/draws
remain inventoried, not silently omitted. On the supplied corrected Screen
aggregate this rule selects 133 of 958 scenarios (3,471 nodes and 7,223 edges).
This is a policy count, not a completed clinical characterization.
No scenario is promoted to a clinical reference.

Each node/edge has its frozen robustness status and denominator, and
profiles of observed clinical data with source-level roles. Edge A-only,
shared and B-only groups are disjoint within the edge; different edges and
nodes overlap. Patient categories are distinct from overlapping membership
attributes; recurrence counts use design families rather than pooling all
draws, masks and experimental settings. N1 is an exact defining value source,
N2 documented related lineage, observation-linked means an availability
input, and unreviewed sources are pending (not independent). For fusions
the native value panel is read from its exact companion scenario, rather
than treating the raw mask panel as N1. No scenario-specific inference is
approved. Existing community analyses and their N3 gates remain available.

The observation profile uses the same frozen source panel for all groups:
applicability UNKNOWN is not NOT_APPLICABLE, design/visit exclusions are
excluded from the eligible denominator, and collection opportunity remains
yes/no/unknown. Administrative context reports anonymous protocol strata and
five-year calendar era; it does not infer changes in measurement protocol.
Clinical snapshot/window profiles have their own observed denominators.
Matching plans explicitly compare NATIVE/COMMON, imputers/I0, R1–R4/R0,
historical, native/PCoA, fusion/zero and fusion/mask, and controls/R0.
Jaccard matching retains split/merge/unmatched candidates; only unique
correspondences get aligned clinical differences. No forced assignment,
pooled node-level inference or temporal meaning of edges.

Existing profile, contrast and patient/support tables remain. Additive products:
- `03_graph_topology_scenarios.csv`, `03_graph_topology_objects.csv`
- `03_graph_topology_source_roles.csv`, `03_graph_topology_comparison_plan.csv`
- `03_graph_topology_observation.csv`, `03_graph_topology_administrative.csv`
- `03_graph_topology_longitudinal.csv`, `03_graph_topology_endpoint_audit.csv`

Longitudinal topology descriptions use primary technical I0 draw-zero value
maps, robust nodes and patient groups. ESSDAI/ESSPRI join the existing
endpoint audit; no dates are approved by this change. Unverified endpoints
are NOT_ESTIMABLE with unavailable denominators, not zero follow-up. Verified
post-index and post-six-month-window observations provide first/last
patient-level summaries and repeated-visit changes only with the existing
minimum patient support. No new models, projection, prediction or Pop
approval. Existing community longitudinal contracts are retained.

The offline `03_graph_node_edge_characterization.html` has family/representation
navigation, selectable nodes and edges, clinical profiles, availability,
administrative context, cross-scenario correspondences and follow-up
summaries. It embeds only bounded observed previews, aggregate rows and
the existing restricted analytic aliases, not complete clinical matrices.
Small display cells are withheld; all outputs require local authorized
review and are not shareable exports. Static overview and its exact
aggregate CSV reuse frozen values. No graph or clinical model is recalculated
by the report.

Profile calculation reuses identical patient sets and parallelizes independent
sets and membership comparisons through the existing bounded worker utility.
`GRAPH03_WORKERS` optionally bounds processes; default is one outside Slurm
and the scheduler allocation inside Slurm. Only the parent writes results.
Graph02 and the effective source are checked before/after characterization.
No change to Graph02 code, profiles, budgets or upstream data.

### Validation while Full is running

Do not switch branches or pull in the live Graph02 checkout during Full.
Use a separate temporary code worktree, with the original canonical
`--pipeline-config` when checking the clinical Screen, so upstream source
paths remain in the real study checkout. The synthetic tests use only invented
data; the clinical preflight requires the authorized frozen artifacts on HPC.

```bash
"$PY" -m pytest -q tests/test_graph_node_edge_stability.py
"$PY" -u src/studies/graph/03_graph_community_characterization.py --screen --preflight-only
"$PY" -u src/studies/graph/03_graph_community_characterization.py --screen
```

Use the last two commands from the main checkout only after Full finishes,
or with the original absolute pipeline-config path from the separate worktree.
Do not interpret a successful Screen execution as approval of a Full reference.


### Graph03 episode-anchor follow-up and local explorer

The discovery exclusion remains unchanged in Graph02. Graph03 preserves a
narrow outcome/episode projection of the exact Effective source before the
legacy discovery-column filter. ESSDAI and ESSPRI are evaluated alongside
the configured PROs. The existing strict measurement-date auditor and all
clinical independence/projection/model approvals remain unchanged.

Two temporal bases are deliberately separate in the longitudinal table:

- `VERIFIED_MEASUREMENT_DATE_REQUIRED`: existing endpoint-specific policy;
  unverified dates remain NOT_ESTIMABLE.
- `CLINICAL_EPISODE_ANCHOR_DESCRIPTIVE`: observed canonical scores by the
  clinical episode's anchor day, relative to the exact selected Graph02
  baseline. This is not the original instrument measurement date. Exclude
  nonclinical episodes, invalid scores/dates and ambiguous distinct episodes
  on the same follow-up day. No arbitrary averaging or new imputation.
  Report post-index and strictly after the selected six-calendar-month
  window separately. First/last change requires repeated observations and
  the configured patient support. Never label episode counts as verified
  measurement counts.

`03_graph_topology_endpoint_audit.csv` now includes the episode-level
availability counts alongside the unchanged strict status/reason.
`03_graph_topology_episode_followup.parquet` is restricted local data:
only the canonical patient/episode keys, endpoint, value, relative day
and window for the five requested/configured endpoints. The report consumes
these same observations for individual trajectories.

The clinical HTML displays the original analytic patient_id and
clinical_episode_id (no names, MRN, extra subject-number mapping or raw
source text). It must remain local and is not a shareable export.
The family/representation selector filters the overview by default, with
an explicit all-scenario option and active-scenario highlight and metrics.
The separated network uses a deterministic, display-only spring layout
with drag, pan, zoom, size and reset controls. The original Mapper lens
remains selectable. Neither layout nor dragging changes memberships,
clinical geometry, edges, stability or any analytic result. No remote
assets or requests. Static figures do not display individual identifiers.
