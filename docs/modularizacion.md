# Modularización del pipeline

La rama parte de `e7543ca`, que incorpora la limpieza estructural. Los comandos principales, las configuraciones y los puntos de publicación siguen en sus rutas vigentes. Los módulos privados viven bajo `src/_internal/`.

```text
src/
  block_A/                         Comandos numerados, incluido el audit vigente
  semantic_harmonization/          Comandos, configuración y lector de Effective
  studies/                         Comandos y configuración de cada estudio
  reports/baseline/app.py          Servidor local
  _internal/
    block_A/                       Paquetes por paso
    semantic_harmonization/        Inferencia, reportes, publicación y caché
    studies/
      graph/                       Graph01, stage02 y stage03
      longitudinal_graph/          Mapper y módulos compartidos de revisión
      pharma/                      Perfil de labs, análisis principal y evidencia
    reports/baseline/              Artefactos, filtros, resúmenes y recursos web
```

## Movimientos y consumidores

Las rutas internas de destino de esta tabla son relativas a `src/_internal/`.

| Origen | Destino | Consumidores e interfaces |
|---|---|---|
| `src/block_A/_internal/` | `block_A/` | Comandos de Block A y lectores en Semantic Harmonization, Graph, Pharma y Baseline. Steps 08 y 15–17 conservan sus paquetes. |
| `src/semantic_harmonization/` | `semantic_harmonization/` | Componentes privados, JavaScript y plantilla. `run_pipeline.py`, `00_prepare_resources.py`, los comandos de auditoría y el API de `study_input.py` siguen en su ruta pública. |
| `src/studies/graph/stage02/` y `stage03/` | `studies/graph/stage02/` y `stage03/` | Pipelines y lectores de releases, incluido `s02_legacy.py`, el corredor R y los módulos dimensionales. El mecanismo archivado de Graph03 N3 conserva sus comandos con imports actualizados. |
| `src/studies/longitudinal_graph/_review/` y auxiliares compartidos | `studies/longitudinal_graph/` | Los cuatro comandos usan las mismas configuraciones, escenarios y referencias de revisión. |
| `src/studies/pharma/stage05/` y `_semantic_input.py` | `studies/pharma/_05_pharma_deck_evidence/` y `studies/pharma/_semantic_input.py` | El productor del deck, los adaptadores y el launcher de colección comparten las mismas implementaciones. |
| Auxiliares y recursos de `src/reports/baseline/` | `reports/baseline/` | El servidor conserva su comando, endpoints, filtros, vistas y rutas HTTP. |

Economic conserva su lector de Effective. Las interfaces compartidas de Graph para labs, catálogo y configuración siguen bajo `src/studies/graph/`. El audit de visibilidad de medicamentos sigue en su ubicación y el adaptador de documentación archivado sigue junto a sus pruebas históricas. Step 11, Step 12 y los productores pequeños y cohesionados conservan su estructura.

## Extracciones

| Comando | Líneas antes → después | Responsabilidades extraídas |
|---|---:|---|
| Block A 01 Pop | 881 → 248 | Clasificación, datasets, resúmenes, figuras y QC. |
| Block A 01 Serología | 1899 → 675 | Esquemas, unidades y resultados, selección, historia, datasets, tablas, figuras y QC. Conserva el módulo longitudinal existente. |
| Block A 06 | 1240 → 237 | Episodios, incidencia, asociaciones, sensibilidad, figuras y QC. |
| Block A 07 | 1322 → 410 | Catálogo, fuentes, fenotipos, prevalencia, risk sets, modelos, figuras y QC. |
| Block A 09 | 615 → 121 | Datasets, resúmenes, modelos, figuras y QC de PRO. |
| Block A 10 | 1139 → 135 | Contratos, registro, integración, publicación y QC. Reutiliza los lectores de medicamentos y las reglas de share. |
| Block A 13 | 1663 → 383 | Contratos, entradas, endpoints, supervivencia, modelos, dominios, sensibilidad, figuras, QC y escritura del cambio absoluto. Conserva las dos implementaciones de patrones observados. |
| Block A 14 | 2399 → 507 | Predictores, datasets, composición, diseño, modelos, tareas, figuras, QC y procedencia. Conserva `explainwhy_*`. |
| Semantic Harmonization | 868 → 95 | Identidad, reproducción histórica, caché y publicación activa. |
| Graph01 | 1183 → 420 | Entradas, manifiesto de features, embedding, Mapper, pertenencia, estabilidad, caracterización, figuras y publicación. |
| Longitudinal Graph 01 y 02 | 268 / 460 → 167 / 126 | Contrato temporal de features, geometría, pertenencia, escenarios y diagnósticos. |
| Pharma 00 y 01 | 835 / 919 → 250 / 171 | Perfil y elegibilidad de labs, catálogos, datasets y transiciones, asociaciones, modelos y figuras. |

Graph02 y Graph03 mantienen sus familias cohesionadas, incluidos los controles N3 y la geometría dimensional. Los comandos auxiliares de Graph y Pharma conservan sus análisis sin divisiones adicionales.

## Contratos y procedencia

- Step 10 conserva el grano paciente × episodio, las claves, los aliases, las fuentes de medicamentos y los sidecars. Los estudios conservan el contrato de lectura de Effective y su publicación mantiene los mismos nombres, rutas y operaciones de revisión y share.
- Graph02 y Graph03 conservan la validación de releases y las referencias congeladas. Los inventarios verifican las rutas nuevas. El registro de deriva de Graph03 reconoce las rutas que constan en los manifiestos anteriores y compara sus SHA-256 con el código actual.
- Step 14 incluye los paquetes extraídos en la huella de código. Cambian las huellas de código de las publicaciones nuevas, incluida la identidad de caché de Semantic Harmonization. Las huellas congeladas de inputs y artefactos publicados conservan sus valores registrados.
- Los manifiestos de Step 13 generados con una huella anterior pueden requerir su revisión original para pasar el control de productor de Step 14. Para reproducir un release anterior con ese control, usar el commit y la configuración registrados en su manifiesto.

## Ejecución y validación

Los comandos principales se ejecutan desde el editor o con Python como antes. Los modos existentes de Graph, Pharma y Block A conservan sus opciones. El reporte local conserva `python -m src.reports.baseline.app`.

La validación se hizo con Python 3.12, fixtures sintéticos y destinos temporales. Quedan fuera la ejecución Full con datos clínicos, la inferencia LLM, la verificación de artefactos clínicos preexistentes y las mejoras independientes de monitorización y reportes.

### Resultados de la verificación

| Verificación | Resultado |
|---|---|
| `python -m pytest --collect-only -q` | Se reprodujeron los errores previos de colección de `test_btris_unmapped_lab_audit.py` y `test_pharma.py`. Ambos apuntan a rutas retiradas durante la limpieza estructural. |
| `python -m pytest -q tests/test_semantic_harmonization.py tests/test_semantic_active_publication.py tests/test_semantic_active_report.py tests/test_semantic_note_recovery.py tests/test_baseline_report.py tests/test_longitudinal_mapper_cli.py tests/test_secondary_comparison_contract.py` | La línea base pasó 173 pruebas. En la rama pasaron 172 en la corrida agrupada y la prueba de reanudación pasó al repetirla con el parche de prueba dirigido al módulo histórico. |
| `python -m pytest -v tests/test_graph_pipeline.py` con las pruebas de familias Graph, Longitudinal Graph y Pharma | Pasó `test_zero_argument_full_study_and_standalone_entries` con fixtures. También pasaron las pruebas focalizadas de resolución de rutas históricas, colección del deck y los controles de modelos y procedencia ejecutados por separado. |
| Comparación antes y después de fixtures | Igualdad exacta de 18 DataFrames de Step 10, Step 13, Step 14 y el perfil Pharma, incluidos valores, claves, índices, tipos y faltantes. La revisión sintáctica de los cálculos extraídos confirmó la conservación de sus cuerpos, con cambios localizados de imports, flujos de publicación y huellas. |
| `python -m compileall -q src`, imports, ejecución por ruta y `git diff --check` | Código compilable, recursos locales resueltos y 21 comprobaciones de `--help` desde otro directorio. Pharma 05 conserva su interfaz fija sin argumentos y se comprobó por import. Se verificó la presencia del corredor R en su ruta nueva. |

La suite completa quedó limitada por los errores de colección preexistentes.
Las comparaciones focalizadas reprodujeron fallos previos en los fixtures de PRO,
Pharma y comorbilidades, en la comparación de Step 14 contra una revisión
auditada más antigua y en una prueba de deriva de Graph03. La autorización de
un manifiesto histórico de Step 13 ya fallaba al comparar el SHA-256 de
`config.py` en la línea base. El intérprete R y los datasets clínicos quedaron
fuera de la verificación. Los auxiliares de procedencia sin importar en Pharma
03 y 03b ya faltaban en la revisión de partida.
