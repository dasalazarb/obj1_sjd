"""Historical Block B output and transition dataset paths."""

import common

BLOCKB_TABLES_DIR = common.OUTPUTS_DIR / "tables" / "blockB"
BLOCKB_FIGURES_DIR = common.OUTPUTS_DIR / "figures" / "blockB"
BLOCKB_QC_DIR = common.OUTPUTS_DIR / "qc" / "blockB"
BLOCKB_LOGS_DIR = common.OUTPUTS_DIR / "logs"
TRANSITION_EPISODE_PARQUET = common.INTERMEDIATE_DATA_DIR / "23_build_transition_episode_dataset" / "23_transition_episode_dataset.parquet"
TRANSITION_EPISODE_CSV = common.INTERMEDIATE_DATA_DIR / "23_build_transition_episode_dataset" / "23_transition_episode_dataset.csv"
