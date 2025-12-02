#!/bin/bash

# ==========================================
# Configuration
# ==========================================
SCRIPT_NAME="cnn_raider_dql.py"
MAP_PATH="map_presets/grid.csv"
NUM_EPISODES=15000  
SEEDS=(170715)  

# Create directories
mkdir -p cnn_logs
mkdir -p cnn_checkpoints

# ==========================================
# Helper Function
# ==========================================
run_training() {
    local sweep_name=$1
    local seed=$2
    local extra_args=$3

    echo "----------------------------------------------------------------"
    echo "Experiment: $sweep_name | Seed: $seed"
    echo "Params: $extra_args"
    echo "----------------------------------------------------------------"

    python "$SCRIPT_NAME" \
        --map "$MAP_PATH" \
        --seed "$seed" \
        --num_episodes "$NUM_EPISODES" \
        --sweep_type "${sweep_name}_s${seed}" \
        $extra_args
}

# Loop through all seeds for robustness
for seed in "${SEEDS[@]}"; do

    # ==========================================
    # 1. Baseline (The Control Group)
    # ==========================================
    # Uses all the defaults defined in your python script
    run_training "baseline" "$seed" ""

    # ==========================================
    # 2. Learning Dynamics (LR & Gamma)
    # ==========================================
    
    # Learning Rate: Test higher (faster, unstable?) and lower (slower, precise?)
    run_training "lr_1e-3" "$seed" "--lr 0.001"
    run_training "lr_0.025" "$seed" "--lr 0.025"
    run_training "lr_0.05" "$seed" "--lr 0.05"
    run_training "lr_" "$seed" "--lr 0.1"


    # Gamma: Test short-sighted (0.9) vs extremely long-sighted (0.999)
    run_training "gamma_0.9"   "$seed" "--gamma 0.9"
    run_training "gamma_0.95"   "$seed" "--gamma 0.95"
    run_training "gamma_0.975"   "$seed" "--gamma 0.975"
    run_training "gamma_0.99"   "$seed" "--gamma 0.99"

    # ==========================================
    # 3. Buffer & Batch Strategy
    # ==========================================
    
    # Batch Size: Does a larger batch stabilize the gradient?
    run_training "batch_64"  "$seed" "--batch_size 64"
    run_training "batch_128" "$seed" "--batch_size 128"
    run_training "batch_256" "$seed" "--batch_size 256"


    # Capacity: Small buffer (on-policyish) vs Huge buffer
    run_training "cap_20k"  "$seed" "--buffer_capacity 20000"
    run_training "cap_100k"  "$seed" "--buffer_capacity 100000"
    # Note: Ensure you have enough RAM for large buffers
    run_training "cap_200k" "$seed" "--buffer_capacity 200000"
    run_training "cap_500k" "$seed" "--buffer_capacity 500000"

    # ==========================================
    # 4. Network Update Strategy
    # ==========================================

    # Target Sync: Frequent (unstable?) vs Rare (stable but slow?)
    run_training "sync_1k"  "$seed" "--target_sync 1000"
    run_training "sync_20k" "$seed" "--target_sync 20000"

    # Update Frequency: Train every step vs every 4 steps (Classic Atari)
    run_training "update_freq_4" "$seed" "--update_frequency 4"

    # ==========================================
    # 5. Architecture (Hidden Dim)
    # ==========================================
    
    # Capacity of the Neural Network
    run_training "hidden_128" "$seed" "--hidden_dim 128"
    run_training "hidden_512" "$seed" "--hidden_dim 512"

    # ==========================================
    # 6. Exploration (Epsilon)
    # ==========================================

    # Linear is default (Baseline). Testing Exponential decay here.
    # Start high, decay fast initially, but linger on low epsilon longer.
    run_training "eps_exp_decay" "$seed" "--epsilon_function exp --eps_decay 0.995 --eps_start 1.0 --eps_end 0.01"

done

echo "================================================================"
echo "All sweeps completed."
echo "================================================================"
