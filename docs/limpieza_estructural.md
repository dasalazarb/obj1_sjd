# Limpieza estructural de obj1_sjd

## Referencia e inventario

Base de trabajo `e72ebd093da8fc2b842c20f777719aa63cdc78ef`. El inventario de Git
pasa de 615 a 613 archivos en 69 directorios versionados (59 antes). El área
`old/` pasa de 6 a 54 archivos. Fuera de `old/` quedan 559 archivos, incluidos
configuración, pruebas, documentos y marcadores de directorio. Se retiraron
cuatro archivos generados de Graphify del índice y se conservaron en el entorno
de trabajo bajo `outputs/reports/graphify/`.

## Movimientos y publicación

| Origen | Destino o contrato |
| --- | --- |
| `src/00_input data.py` | `src/00_input_data.py` |
| `story_map.md` | `docs/block_A/story_map.md` |
| `graph03_schema_inventory.py` | `src/studies/graph/graph03_schema_inventory.py` |
| `data/raw/graph_s4_lab_group_map.csv` | `src/studies/graph/configs/graph_s4_lab_group_map.csv`. Mismo blob de Git. |
| `collect_pharma_deck.sh` | `src/studies/pharma/collect_pharma_deck.sh`. Admite invocación desde otro directorio. |
| `pharma_deck_outputs.zip` | `outputs/reports/studies/pharma/collect_pharma_deck/pharma_deck_outputs.zip`. Empaquetado y verificación en el mismo filesystem que el destino. |
| `outputs/{tables,figures,qc}/blockA/<script>/` | `outputs/{tables,figures,qc}/block_A/<script>/`. Se actualizaron productores de Block A, los lectores de las etapas 13–17 y los consumidores Baseline y Pharma. |
| `outputs/logs/<script>/` de Steps 13 y 14 | `outputs/logs/block_A/<script>/`. Step 14 publica el conjunto bajo bloqueo, con rollback y manifiesto al final. La comparación toma la publicación previa. `--dry-run` escribe diagnósticos bajo `preflight/`. |
| `outputs/tables/qc/semantic_harmonization/` | QC operativo en `outputs/qc/semantic_harmonization/run_pipeline/` y HTML offline en `outputs/reports/semantic_harmonization/run_pipeline/`. El cache conserva su ruta y se admite la identidad anterior si coinciden los hashes de compatibilidad y la configuración, las dependencias y los recursos de inferencia. |
| `outputs/graph02_reconstruction/clinical/<profile>/<run_id>/<stage>/` | `outputs/tables/studies/graph/02_graph_representation_sensitivity/reconstruction/clinical/<profile>/<stage>/`. Smoke sintético usa un árbol separado. La reproducción con `--output-dir` conserva su interfaz versionada. |
| `outputs/graph03_screen_clinical/` | Screen en `outputs/{tables,figures,qc}/studies/graph/03_graph_community_characterization/screen/`. El preflight canónico usa QC y el resultado Screen incluye las rutas relativas de sus figuras. |

El inventario de cambios de Git incluye las guías reubicadas por componente
bajo `docs/`. Los CSV, JSON y figuras de evidencia fija conservan su ubicación
y procedencia cuando una ruta forma parte de la evidencia. Las guías de Step 08
que corresponden exclusivamente a auditorías retiradas acompañan al archivo
histórico.

## Código archivado y compatibilidad

- `src/block_B/` pasó a `old/block_B/`. La búsqueda de constantes, rutas y
  nombres de productos de los seis pasos no encontró consumidores en el código
  productivo. Las constantes exclusivas del bloque quedaron junto al archivo.
- Los módulos históricos y diagnósticos de `src/block_A/audit/08_medications/`
  pasaron a `old/block_A/08_medications/`. El diagnóstico de sensibilidad
  conserva su import del matcher histórico. Step 08 mantiene su contrato de
  características por episodio para Step 10. El trabajo de auditoría que lee
  productos de documentación de medicamentos conserva sus entradas y el
  orquestador completo sigue deshabilitado.
- `old/graph03_n3/entrypoints/` conserva el mecanismo de recuperación de 03c–03g.
  Los módulos N3 de C/D y de resolución siguen conectados al análisis y a los
  contratos de evidencias. Se conserva el auditor 03g en el paquete original
  debido a su contrato de huellas de implementación. Graph02 conserva
  `s02_legacy.py`, importado por el flujo actual.

Desde la raíz, las pruebas históricas se recolectan explícitamente con
`PYTHONPATH=tests python -m pytest old/block_B/tests old/block_A/08_medications/tests`.
Los tests de contratos compartidos y el control del orquestador deshabilitado
siguen en `tests/`.

## Excepciones y verificación

- El Screen congelado de Graph02 conserva su ruta, identidad y comunidad fijadas.
  Sus archivos clínicos no estaban disponibles. La ruta de resultados Screen
  nuevos no cambia el insumo congelado de Graph03.
- Las publicaciones Graph02/03 conservan con sus tablas los artefactos que
  verifican los manifiestos sellados. Los modos de reproducción de Graph y
  Longitudinal Graph y los reportes históricos de Semantic Harmonization
  conservan sus rutas y referencias explícitas.
- Step 08 conserva su bundle privado `outputs/audit/08_medications/` de
  publicación con permisos y enlaces existentes. Effective, su `to_share.csv`
  de revisión, el export propio de Step 10, sus sidecars y los datasets de
  `data/analytic/` y `data/intermediate/` conservan sus rutas.
- El inventario local del checkout original no encontró productos ignorados
  bajo `outputs/`, `data/analytic/` o `data/intermediate/`. La migración de
  resultados clínicos existentes y su cotejo quedan pendientes en HPC. El
  índice no incluye outputs, archivos de datos ni archivos de revisión nuevos.
- Candidatos para una fase posterior: interfaces de auditoría de Step 14 y Steps
  15–17, la separación de manifiestos y QC de Graph02/03, los modos mixtos de
  reporte de Semantic Harmonization y el reporte interactivo de Baseline.
  La monitorización operativa y la revisión del reporte interactivo quedan
  pendientes.

## Validación local

Se ejecutaron `git diff --cached --check`, `python -m compileall -q common.py
config.py src old`, `bash -n src/studies/pharma/collect_pharma_deck.sh` y la
ayuda del inventario Graph03 desde un directorio externo. Se comparó el blob
del catálogo antes y después de moverlo y se contrastó la identidad del cache
activo con la revisión base bajo configuración y dependencias equivalentes.

Las pruebas de Step 00, Step 08, Pharma deck y Semantic Harmonization, junto
con dos casos de Step 14, dieron 142 aprobadas y una omitida. Las pruebas
focalizadas de publicación verificaron cinco casos, incluidos
perfiles canónicos separados, Step 14 repetido, preflight aislado, error de
publicación simulado y conservación de las salidas previas. En las pruebas
archivadas, 265 casos pasaron y los cinco fallos de Block B también se
reprodujeron en la base. La colección global detectó dos errores preexistentes
por módulos ausentes en `test_btris_unmapped_lab_audit.py` y
`test_pharma.py`. Se usó `PYTHONPATH=tests` con dependencias de prueba
instaladas en un directorio temporal. La selección de Graph02 y Graph03
Screen con Baseline Report dio 19 aprobadas, incluida la reanudación de Smoke
sobre un release sintético versionado. Una selección parcialmente solapada
con Pharma 05 dio 23 aprobadas.

**Estado WARNING.** Se comprobó la reorganización con datos sintéticos y
metadatos de Git. El cotejo clínico y la migración física en HPC siguen
pendientes.
