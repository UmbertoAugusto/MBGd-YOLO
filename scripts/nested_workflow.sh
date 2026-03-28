#!/bin/bash

cat << "EOF"
  __  __ ____   _____ _____  
 |  \/  |  _ \ / ____|  __ \ 
 | \  / | |_) | |  __| |  | |
 | |\/| |  _ <| | |_ | |  | |
 | |  | | |_) | |__| | |__| |
 |_|  |_|____/ \_____|_____/ 
                             
                             
EOF
echo " --- Welcome to MBGd workflow ! ---"
echo " content: train and evaluate model to detect objects "

# Load configurations from config.yaml
CONFIG_FILE="configs/nested_config.yaml"

# Path to Local yq (linux)
YQ_LOCAL="./yq"

# Verifica se o yq local existe
if [ ! -f "$YQ_LOCAL" ]; then
    echo "yq not found. Downloading yq..."
    wget https://github.com/mikefarah/yq/releases/download/v4.35.2/yq_linux_amd64 -O yq
    chmod +x yq
fi

# Extract values from config.yaml usando yq local
OBJ=$($YQ_LOCAL e '.OBJECT' $CONFIG_FILE)
FOLDS=$($YQ_LOCAL e '.NUM_FOLDS' $CONFIG_FILE)
DATA=$($YQ_LOCAL e '.DATA' $CONFIG_FILE)
#DEVICE=$($YQ_LOCAL e '.DEVICE' $CONFIG_FILE)
INITIAL_FOLD_TEST=$($YQ_LOCAL e '.INITIAL_FOLD_TEST' $CONFIG_FILE)
INITIAL_FOLD_VAL=$($YQ_LOCAL e '.INITIAL_FOLD_VAL' $CONFIG_FILE)

# START MOSQUITOES WORKFLOW
echo "Starting training workflow for ${OBJ} detection, ${FOLDS} folds, with ${DATA} data."
echo "Current date and time: $(date +"%Y-%m-%d %H:%M:%S")"
echo ""
SECONDS=0

for ((outer_fold=INITIAL_FOLD_TEST; outer_fold<=FOLDS; outer_fold++)); do

    for ((inner_fold=1; inner_fold<=5; inner_fold++)); do

        if (( outer_fold == INITIAL_FOLD_TEST && inner_fold < INITIAL_FOLD_VAL )); then
            continue
        fi

        if (( inner_fold == outer_fold )); then
            continue
        fi

        echo ""
        echo "Current date and time: $(date +"%Y-%m-%d %H:%M:%S")"
        duration=$SECONDS
        echo "Time spent: $((duration / 3600)) hours, $(((duration / 60) % 60)) minutes and $((duration % 60)) seconds"
        echo ""

        echo "Running nested_train_val_test.py with fold $inner_fold for validation and fold $outer_fold excluded for later test"
        python codes/nested_train_val_test.py --config-file $CONFIG_FILE --object "${OBJ}" --fold-for-test "$outer_fold" --fold-for-validation "$inner_fold" --data "${DATA}"

    done
done

# FINISH MOSQUITOES WORKFLOW
echo ""
echo "Current date and time: $(date +"%Y-%m-%d %H:%M:%S")"
duration=$SECONDS
echo "Time spent: $((duration / 3600)) hours, $(((duration / 60) % 60)) minutes and $((duration % 60)) seconds"
echo ""
echo "Training workflow completed."