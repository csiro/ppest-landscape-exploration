#!/bin/bash

SCRIPT_DIR=$( cd -- "$( dirname -- "${BASH_SOURCE[0]}" )" &> /dev/null && pwd )

get_realpath() {
    # Check if an argument was provided
    if [ -z "$1" ]; then
        echo "Usage: get_realpath <path>" >&2
        return 1
    fi

    python3 -c "import os,sys; print(os.path.realpath(sys.argv[1]))" "$1"
}

readonly DATA_DIR=$(get_realpath "${PPEST_DATA_DIR:-${SCRIPT_DIR}/../data/}")
readonly STRAT_RANDOM=$(get_realpath "${DATA_DIR}/simulation/ppESTclade_jun24_40_nosig_main_notaligned.fasta")

readonly -a TASKS=("overall_activity" "thermostability" "octanoate_preference")
readonly BATCH_SIZE=10
readonly ROUNDS=100
readonly SEEDS=10
readonly HIT_PERCENTILE=90

start=$(date +%s)

# Format with 3 digits (zero-padded)
printf -v B "%03d" "$BATCH_SIZE"
printf -v R "%03d" "$ROUNDS"
printf -v S "%03d" "$SEEDS"

BASE_OUTPUT_DIR="${PPEST_EXPERIMENTS_DIR:-experiments}/ISR_B${B}_R${R}_S${S}"
if [ -d "$BASE_OUTPUT_DIR" ] && [ -n "$(ls -A "$BASE_OUTPUT_DIR" 2>/dev/null)" ]; then
    echo "Error: Output directory '${BASE_OUTPUT_DIR}' already exists and is not empty." >&2
    echo "Set PPEST_EXPERIMENTS_DIR to write to a new location without overwriting existing data." >&2
    exit 1
fi
mkdir -p "$BASE_OUTPUT_DIR"

#-------------------------------------------------------------------------------
#                                Helper Functions
#-------------------------------------------------------------------------------

run_simulation() {
    local target_dir="$1"
    local policy="$2"
    local task="$3"
    shift 3

    echo "---------------------------------------------------------"
    echo "Running: ${task}/${policy}"
    echo "---------------------------------------------------------"

        python "${SCRIPT_DIR}/run_simulation.py"                               \
               --data "${DATA_DIR}"                                            \
               --target "${target_dir}"                                        \
               --task-name "${task}"                                           \
               --policy-name "${policy}"                                       \
               --batch-size "${BATCH_SIZE}"                                    \
               --rounds "${ROUNDS}"                                            \
               --hit-percentile "${HIT_PERCENTILE}"                            \
               --initial-fasta "${STRAT_RANDOM}"                               \
               --initial-fasta-add-m                                           \
               "$@"

    if [ $? -ne 0 ]; then
        echo "Error during run: ${task}/${policy}. Halting."
        exit 1
    fi
}

#-------------------------------------------------------------------------------
#                                Pre-trained models
#-------------------------------------------------------------------------------

# The 'pretrained' policy relies on fixed a priori rankings and does not adapt
# its strategy based on experimental observations. Because the resulting
# simulation trajectory is deterministic, multiple trials across different
# random seeds are redundant. Consequently, only a single execution is required
# for each task.

for task in "${TASKS[@]}"; do
    run_name="${task}/pretrained"
    target_dir="${BASE_OUTPUT_DIR}/${run_name}"
    mkdir -p "$target_dir"

    run_simulation                                                             \
        "${target_dir}"                                                        \
        "pretrained"                                                           \
        "${task}"
done

#-------------------------------------------------------------------------------
#                                Random selection
#-------------------------------------------------------------------------------

# The 'random' policy serves as a baseline for comparing the performance of
# model-based selection strategies. Because candidate selection is stochastic,
# the simulation is executed across multiple random seeds to characterise the
# distribution of possible outcomes and calculate robust performance statistics.

for seed in $(seq 1 $SEEDS); do
    for task in "${TASKS[@]}"; do
        printf -v seed_pad "%03d" "$seed"
        run_name="${task}/random/${seed_pad}"
        target_dir="${BASE_OUTPUT_DIR}/${run_name}"
        mkdir -p "$target_dir"

        run_simulation                                                         \
            "${target_dir}"                                                    \
            "random"                                                           \
            "${task}"                                                          \
            --seed "${seed}"
    done
done

#-------------------------------------------------------------------------------
#                            Model-based selection
#-------------------------------------------------------------------------------

# The model-based selection policies (CNN and CNN ensemble) use machine learning
# to predict sequence performance and guide the selection process. These
# policies are adaptive, retraining on the expanding pool of observed sequences
# at each round of the simulation. Because the training process and initial data
# selection are stochastic, the experiments are repeated across multiple random
# seeds to quantify performance variance and ensure the reliability of the
# benchmarking results.

policies=("cnn" "cnn_ensemble")
for seed in $(seq 1 $SEEDS); do
    for task in "${TASKS[@]}"; do
        for policy in "${policies[@]}"; do
            printf -v seed_pad "%03d" "$seed"
            run_name="${task}/${policy}/${seed_pad}"
            target_dir="${BASE_OUTPUT_DIR}/${run_name}"
            mkdir -p "$target_dir"

            run_simulation                                                     \
                "${target_dir}"                                                \
                "${policy}"                                                    \
                "${task}"                                                      \
                --seed "${seed}"
        done
    done
done

end=$(date +%s)
elapsed=$(( end - start ))

echo "All experiments completed!"
echo "Elapsed time: ${elapsed} seconds"
