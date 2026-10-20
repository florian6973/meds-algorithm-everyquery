#!/usr/bin/env bash
# Model-owned cluster settings. This file is the only SLURM file expected to need routine edits.
PARTITION_CPU="cpu"
PARTITION_GPU="gpu"
TIME_CPU="01:00:00"
TIME_GPU="04:00:00"
CPUS="4"
MEMORY="16G"
GPUS="1"
RUN_ROOT="${RUN_ROOT:-runs}"

# Print the implementation-specific key=value arguments for one command of the zero_shot_direct profile. Keep
# secrets out of this file; obtain them from the submit environment. Paths below are examples and must be
# finalized with tests/e2e.py. Task-independent artifacts (data/, pretrained/) are in $SHARED_DIR; per-run
# artifacts (model/, inference/, predictions/) in $RUN_DIR. submit.sh sets both (SHARED_DIR defaults to RUN_DIR).
# TASK_PREDICATES_FILE (default PREDICATES_FILE) binds the task for predict. When it defines label concepts
# (e.g. a task-suite layer with `aki`), it must differ from PREDICATES_FILE, which preprocess_data may ingest.
stage_args() {
  case "$1" in
    preprocess_data) printf '%s\n' "external_meds_dir=${MEDS_ROOT:?set MEDS_ROOT}" "external_predicates_file=${PREDICATES_FILE:?set PREDICATES_FILE}" "output_data_dir=${SHARED_DIR:?set SHARED_DIR}/data" ;;
    pretrain) printf '%s\n' "input_data_dir=$SHARED_DIR/data" "output_pretrained_model_dir=$SHARED_DIR/pretrained" ;;
    predict) printf '%s\n' "input_data_dir=$SHARED_DIR/data" "input_pretrained_model_dir=$SHARED_DIR/pretrained" "external_labels_dir=${LABELS_DIR:?set LABELS_DIR}" "external_task_criteria_file=${TASK_CRITERIA_FILE:?set TASK_CRITERIA_FILE}" "external_predicates_file=${TASK_PREDICATES_FILE:-${PREDICATES_FILE:?set PREDICATES_FILE}}" "splits=[${SPLIT:-held_out}]" "output_predictions_dir=$RUN_DIR/predictions" ;;
    *) return 2 ;;
  esac
}
