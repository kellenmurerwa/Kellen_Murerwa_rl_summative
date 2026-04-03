# Smart Crop Management - Reinforcement Learning Summative

A reinforcement learning system for optimizing smallholder farming decisions in Nyagatare District, Rwanda. The trained agent acts as a virtual farming advisor — making daily decisions about planting, irrigation, fertilization, pest control, harvesting, and selling — designed to power a USSD-based agricultural advisory system accessible via basic feature phones.

## Project Structure

```
project_root/
├── environment/
│   ├── custom_env.py            # Custom Gymnasium environment (CropManagementEnv)
│   ├── rendering.py             # Pygame 2D visualization
├── training/
│   ├── dqn_training.py          # DQN training with 10 hyperparameter configs
│   ├── pg_training.py           # REINFORCE (from scratch), PPO training
│   ├── plot_results.py          # Report visualizations and analysis plots
├── models/
│   ├── dqn/                     # Saved DQN models
│   └── pg/                      # Saved policy gradient models
├── results/                     # Training logs, CSVs, and plots
├── main.py                      # Entry point for running/training/plotting/API demo
├── requirements.txt             # Project dependencies
└── README.md
```

## Setup

```bash
pip install -r requirements.txt
```

## Usage

### Train all models (DQN, REINFORCE, PPO x 10 configs each)
```bash
python main.py --train
```

### Train a specific algorithm
```bash
python main.py --train --algo dqn
python main.py --train --algo reinforce
python main.py --train --algo ppo
```

### Run best model with Pygame visualization
```bash
python main.py
```

### Run random agent demo (no training needed)
```bash
python main.py --random
```

### Generate report plots
```bash
python main.py --plot
```

### Demo JSON API for USSD integration
```bash
python main.py --api-demo
```

## Environment Details

- **Agent**: Virtual farming advisor for Nyagatare District, Rwanda
- **Episode**: 120-day growing season (Season A: Sep-Jan or Season B: Feb-Jun)
- **Action Space**: 8 discrete actions (Wait, Plant Maize, Plant Beans, Irrigate, Fertilize, Pesticide, Harvest, Sell)
- **Observation Space**: 17-dimensional continuous (weather, soil, crop, market conditions)
- **Reward Structure**: Composite dense+sparse rewards encouraging optimal crop management
- **Terminal Conditions**: Successful sale, crop death, season end, or budget depletion

## Algorithms

1. **DQN** (Deep Q-Network) — Value-based method via Stable Baselines3
2. **REINFORCE** — Policy gradient, implemented from scratch with PyTorch
3. **PPO** (Proximal Policy Optimization) — Policy gradient via Stable Baselines3

## USSD Integration

The `CropAdvisoryAPI` class in `main.py` serializes model predictions to JSON, enabling integration with a USSD backend. Farmers dial a short code, the system queries weather data + the RL model, and returns advice in Kinyarwanda via text menus.

```bash
python main.py --api-demo
```
