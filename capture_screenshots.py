"""
Capture screenshots of the Pygame simulation at key moments
for inclusion in the project report.
"""

import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
os.environ["SDL_VIDEODRIVER"] = "dummy"

import numpy as np
from pathlib import Path
from PIL import Image

from environment.custom_env import CropManagementEnv, ACTION_NAMES

SCREENSHOT_DIR = Path("results/screenshots")
SCREENSHOT_DIR.mkdir(parents=True, exist_ok=True)


def capture_frame(env, filename):
    """Render env to rgb_array and save as PNG."""
    frame = env.render()
    img = Image.fromarray(frame)
    path = SCREENSHOT_DIR / filename
    img.save(path)
    print(f"  Saved: {path}")


def run_and_capture(agent_name, get_action, num_episodes=1):
    """Run an agent and capture screenshots at key moments."""
    env = CropManagementEnv(render_mode="rgb_array")
    print(f"\n{'='*60}")
    print(f"Capturing: {agent_name}")
    print(f"{'='*60}")

    for ep in range(num_episodes):
        obs, info = env.reset()
        done = False
        step = 0
        captured_stages = set()

        # Capture initial state
        capture_frame(env, f"{agent_name}_01_initial.png")

        while not done:
            action = get_action(obs)
            obs, reward, terminated, truncated, info = env.step(action)
            step += 1
            done = terminated or truncated

            # Capture at key milestones
            stage = info.get("growth_stage_name", "")
            day = info.get("day", step)

            # Early season (around day 15)
            if day >= 15 and "early" not in captured_stages:
                capture_frame(env, f"{agent_name}_02_early_season.png")
                captured_stages.add("early")

            # After planting (first time crop appears)
            if info.get("crop_type", "none") != "none" and "planted" not in captured_stages:
                capture_frame(env, f"{agent_name}_03_planted.png")
                captured_stages.add("planted")

            # Vegetative stage
            if stage == "vegetative" and "vegetative" not in captured_stages:
                capture_frame(env, f"{agent_name}_04_vegetative.png")
                captured_stages.add("vegetative")

            # Flowering stage
            if stage == "flowering" and "flowering" not in captured_stages:
                capture_frame(env, f"{agent_name}_05_flowering.png")
                captured_stages.add("flowering")

            # Maturity stage
            if stage == "maturity" and "maturity" not in captured_stages:
                capture_frame(env, f"{agent_name}_06_maturity.png")
                captured_stages.add("maturity")

            # Harvestable
            if stage == "harvestable" and "harvestable" not in captured_stages:
                capture_frame(env, f"{agent_name}_07_harvestable.png")
                captured_stages.add("harvestable")

            # After harvest
            if info.get("harvested", False) and "harvested" not in captured_stages:
                capture_frame(env, f"{agent_name}_08_harvested.png")
                captured_stages.add("harvested")

            # After sale
            if info.get("sold", False) and "sold" not in captured_stages:
                capture_frame(env, f"{agent_name}_09_sold.png")
                captured_stages.add("sold")

        # Final state
        capture_frame(env, f"{agent_name}_10_final.png")

    env.close()


# ---- Random Agent ----
def random_action(obs):
    return np.random.randint(0, 8)

run_and_capture("random_agent", random_action)


# ---- DQN Agent (best model) ----
try:
    from stable_baselines3 import DQN
    dqn_path = Path("models/dqn/very_high_lr/best_model.zip")
    if not dqn_path.exists():
        dqn_path = Path("models/dqn/very_high_lr/final_model.zip")
    dqn_model = DQN.load(str(dqn_path))

    def dqn_action(obs):
        action, _ = dqn_model.predict(obs, deterministic=True)
        return int(action)

    run_and_capture("dqn_agent", dqn_action)
except Exception as e:
    print(f"DQN capture failed: {e}")


# ---- PPO Agent (best model) ----
try:
    from stable_baselines3 import PPO
    ppo_path = Path("models/pg/ppo/many_epochs/best_model.zip")
    if not ppo_path.exists():
        ppo_path = Path("models/pg/ppo/many_epochs/final_model.zip")
    ppo_model = PPO.load(str(ppo_path))

    def ppo_action(obs):
        action, _ = ppo_model.predict(obs, deterministic=True)
        return int(action)

    run_and_capture("ppo_agent", ppo_action)
except Exception as e:
    print(f"PPO capture failed: {e}")


# ---- REINFORCE Agent (best model) ----
try:
    import torch
    from training.pg_training import REINFORCEAgent

    env_tmp = CropManagementEnv()
    agent = REINFORCEAgent(
        obs_dim=env_tmp.observation_space.shape[0],
        act_dim=env_tmp.action_space.n,
    )
    reinforce_path = Path("models/pg/reinforce/low_entropy/best_model.pt")
    if not reinforce_path.exists():
        reinforce_path = Path("models/pg/reinforce/low_entropy/final_model.pt")
    agent.load(str(reinforce_path))
    env_tmp.close()

    def reinforce_action(obs):
        obs_t = torch.FloatTensor(obs).unsqueeze(0)
        with torch.no_grad():
            probs = agent.policy(obs_t)
            return probs.argmax(dim=-1).item()

    run_and_capture("reinforce_agent", reinforce_action)
except Exception as e:
    print(f"REINFORCE capture failed: {e}")


print(f"\nAll screenshots saved to: {SCREENSHOT_DIR.resolve()}")
