# Pipeline de comparadores

Desde el checkout de OBJ1 que contiene el entrypoint, ejecuta este comando en el entorno autorizado de Biowulf.

```bash
/usr/local/Anaconda/envs/py3.10/bin/python src/build_comparators.py
```

También puedes abrir `src/build_comparators.py` en el editor y usar Run con el mismo intérprete. Los dos checkouts deben contener la implementación de la rama `feat/comparator-pipeline`. OBJ1 utiliza el `EDA_SJD_ROOT` canónico de `common.py` y admite su override de entorno. Fuera de Biowulf, si la ruta canónica no existe, busca el checkout `eda_sjd` junto a OBJ1. El proceso EDA usa el mismo intérprete con el que iniciaste el comando.

## Alcance ejecutable

1. **Registro.** Step 12 conserva sus rutas en EDA. Se reutiliza cuando coinciden los hashes de los insumos, el código y los productos, y las versiones del entorno. Cuando la validación anterior no tiene los hashes requeridos, se reconstruye con sus insumos congelados.
2. **EHR y laboratorios.** EDA filtra por MRN documentado en los comparadores admitidos y ejecuta 19, 20c, 20 y 20b en un espacio temporal privado. La vista temporal de episodios presenta el baseline de referencia bajo el contrato de los productores de laboratorios. La publicación del lote ocurre tras verificar la cobertura, las claves y los hashes. Los pacientes sin filas EHR siguen presentes en las tablas basales. Las dos rutas de extractos deben tener sus archivos `Lab*.csv` originales autorizados bajo `data_raw/BTRIS/{11D,15D}/`; catálogos y referencia usan las rutas canónicas de EDA.

El comando devuelve 0 con estado global `WARNING` cuando terminan estas dos fases. Devuelve 2 si faltan insumos o falla una fase. Para proseguir con Fases 3–6 se necesita revisar la cobertura EHR real y cerrar el contrato de variables comparables, el POP no aplicable y la publicación semántica autorizada. El resumen registra esas fases como `NOT_IMPLEMENTED`. Se conservan los defaults de Block A, Graph, Pharma y Economic.

## Rutas y verificación

| Raíz | Producto |
| --- | --- |
| EDA | Productos existentes de Step 12 bajo su nombre lógico `12_build_comparator_cohort_registry` |
| EDA | Extractos comparadores bajo `data_intermediate/BTRIS/comparators/` |
| EDA | Parquet longitudinal 20 y Parquet basales 20b bajo `data_analytic/BTRIS/comparators/` |
| EDA | Cobertura y manifiesto bajo `outputs/qc/build_comparators/ehr_labs/` |
| OBJ1 | `outputs/qc/build_comparators/validation.json` |
| OBJ1 | `outputs/reports/build_comparators/comparator_inventory.html` |
| OBJ1 | `outputs/logs/build_comparators/execution.log` |

Consulta primero el estado en `validation.json`. Los productos de una ejecución anterior pueden seguir en disco si se bloquea el flujo. Su manifiesto EHR identifica la publicación de Step 12 y los insumos de la corrida que los produjo. El informe funciona sin red y muestra la cobertura agregada más la historia clínica con alias locales y fechas relativas.
