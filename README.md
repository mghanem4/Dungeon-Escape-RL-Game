# COMP4010 - Dungeon Escape RL Game

## Authors

1. Saad Sheikh
2. Hamza Alsarakbi
3. Jad Fakhoury
4. Mohammad Ghanem

## Setup Instructions

1. Make sure you have conda installed on your system
2. Install dependencies:

```bash
conda env create -f environment.yml
```

3. Activate your environment

```bash
conda activate dungeon-escape-game
```

4. For Windows/Linux users, run:

```bash
conda install pytorch torchvision torchaudio pytorch-cuda=12.1 -c pytorch -c nvidia
```

4. For MacOS users, run:

```bash
conda install pytorch torchvision torchaudio -c pytorch
```

5. Run `verify.py`, you should get something along these lines:

```txt
OS: [Linux/Darwin/Win]
Torch: 2.5.1
CUDA available: True
```

6. Run `main.py`, you will be able to see the environment.

7. Run `new_raider_dql.py`, you should be able to train the agent on 250 episodes and you will get the average reward at the end.

## Devcontainer

Devcontainer is not maintained, run at your own risk.

## Updating Environment

Talk to Hamza.
