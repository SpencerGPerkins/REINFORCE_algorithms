#!/bin/bash

# Check number of arguments
if [ "$#" -ne 5 ]; then
    echo "Usage: ./run.sh <model> <exp> <lr> <gamma> <lambda>"
    exit 1
fi

MODEL=$1
EXP=$2
LR=$3
GAMMA=$4
LAMBDA=$5

# Map model name to script
case $MODEL in
    reinforce)
        SCRIPT="reinforce.py"
        ;;
    reinforce_baseline)
        SCRIPT="reinforce_baseline.py"
        ;;
    reinforce_gae)
        SCRIPT="reinforce_gae.py"
        ;;
    *)
        echo "Unknown model: $MODEL"
        exit 1
        ;;
esac

# Run the selected script
python3 $SCRIPT \
    --exp $EXP \
    --lr $LR \
    --gamma $GAMMA \
    --gae_lambda $LAMBDA