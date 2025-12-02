#!/usr/bin/env pwsh
# run_experiments.ps1

param(
    [ValidateSet("all", "lr_gamma", "buffer_batch", "network_update", "architecture", "exploration")]
    [string]$SweepGroup = "all"
)

# ==========================================
# Configuration
# ==========================================
$ScriptName   = "cnn_raider_dql.py"
$MapPath      = "map_presets/grid_with_weapon.csv"
$NumEpisodes  = 15000    # Adjust as needed
$Seeds        = @(170715)  # Add more seeds like @(170715, 42, 1234)

# Create directories (equivalent to mkdir -p)
New-Item -ItemType Directory -Path "cnn_logs" -Force  | Out-Null
New-Item -ItemType Directory -Path "cnn_checkpoints" -Force | Out-Null

# ==========================================
# Helper Function
# ==========================================
function Run-Training {
    param(
        [string]$SweepName,
        [int]   $Seed,
        [string]$ExtraArgs
    )

    Write-Host "----------------------------------------------------------------"
    Write-Host "Experiment: $SweepName | Seed: $Seed"
    Write-Host "Params: $ExtraArgs"
    Write-Host "----------------------------------------------------------------"

    # Base args
    $argsList = @(
        $ScriptName,
        "--map", $MapPath,
        "--seed", $Seed,
        "--num_episodes", $NumEpisodes,
        "--sweep_type", "${SweepName}_s${Seed}"
    )

    # Append extra args if provided (split by spaces)
    if ($ExtraArgs -ne "") {
        $argsList += $ExtraArgs.Split(" ")
    }

    # Call python
    python @argsList
}

# ==========================================
# Sweep Group Functions
# ==========================================

function Run-BaselineAndLrGamma {
    param(
        [int]$Seed
    )

    # 1. Baseline (The Control Group)
    Run-Training "baseline" $Seed ""

    # 2. Learning Dynamics (LR & Gamma)
    Run-Training "lr_1e-4"  $Seed "--lr 0.0001"
    Run-Training "lr_0.025" $Seed "--lr 0.025"
    Run-Training "lr_0.05"  $Seed "--lr 0.05"
    Run-Training "lr_0.1"   $Seed "--lr 0.1"

    # Gamma sweeps
    Run-Training "gamma_0.9"   $Seed "--gamma 0.9"
    Run-Training "gamma_0.95"  $Seed "--gamma 0.95"
    Run-Training "gamma_0.975" $Seed "--gamma 0.975"
    Run-Training "gamma_0.99"  $Seed "--gamma 0.99"
}

function Run-BufferBatch {
    param(
        [int]$Seed
    )

    # 3. Buffer & Batch Strategy
    Run-Training "batch_32"   $Seed "--batch_size 32"
    Run-Training "batch_64"   $Seed "--batch_size 64"
    Run-Training "batch_128"  $Seed "--batch_size 128"
    Run-Training "batch_256"  $Seed "--batch_size 256"

    Run-Training "cap_20k"    $Seed "--buffer_capacity 20000"
    Run-Training "cap_100k"   $Seed "--buffer_capacity 100000"
    Run-Training "cap_200k"   $Seed "--buffer_capacity 200000"
    Run-Training "cap_500k"   $Seed "--buffer_capacity 500000"
}

function Run-NetworkUpdate {
    param(
        [int]$Seed
    )

    # 4. Network Update Strategy
    Run-Training "sync_500"        $Seed "--target_sync 500"
    Run-Training "sync_1k"        $Seed "--target_sync 1000"
    Run-Training "sync_10k"        $Seed "--target_sync 10000"
    Run-Training "sync_20k"       $Seed "--target_sync 20000"

    Run-Training "update_freq_1k"  $Seed "--update_frequency 1000"
    Run-Training "update_freq_5k"  $Seed "--update_frequency 5000"
    Run-Training "update_freq_10k"  $Seed "--update_frequency 10000"
    Run-Training "update_freq_20k"  $Seed "--update_frequency 20000"
}

function Run-Architecture {
    param(
        [int]$Seed
    )

    # 5. Architecture (Hidden Dim)
    Run-Training "hidden_64" $Seed "--hidden_dim 64"
    Run-Training "hidden_128" $Seed "--hidden_dim 128"
    Run-Training "hidden_256" $Seed "--hidden_dim 256"
    Run-Training "hidden_512" $Seed "--hidden_dim 512"
}

function Run-Exploration {
    param(
        [int]$Seed
    )

    # 6. Exploration (Epsilon)
    Run-Training "eps_exp_decay" $Seed "--epsilon_function exp --eps_decay 0.995 --eps_start 1.0 --eps_end 0.01"
    Run-Training "eps_linear_decay" $Seed "--epsilon_function linear --eps_decay 0.995 --eps_start 1.0 --eps_end 0.01"
}

# ==========================================
# Main Loop: loop through all seeds
# ==========================================
foreach ($seed in $Seeds) {

    if ($SweepGroup -eq "all" -or $SweepGroup -eq "lr_gamma") {
        Run-BaselineAndLrGamma -Seed $seed
    }

    if ($SweepGroup -eq "all" -or $SweepGroup -eq "buffer_batch") {
        Run-BufferBatch -Seed $seed
    }

    if ($SweepGroup -eq "all" -or $SweepGroup -eq "network_update") {
        Run-NetworkUpdate -Seed $seed
    }

    if ($SweepGroup -eq "all" -or $SweepGroup -eq "architecture") {
        Run-Architecture -Seed $seed
    }

    if ($SweepGroup -eq "all" -or $SweepGroup -eq "exploration") {
        Run-Exploration -Seed $seed
    }
}

Write-Host "================================================================"
Write-Host "All sweeps completed."
Write-Host "================================================================"
