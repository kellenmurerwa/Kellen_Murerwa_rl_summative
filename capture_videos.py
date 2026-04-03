"""
Capture demo videos of the Pygame simulation for each agent.
Saves MP4 videos to results/videos/.
"""

import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
os.environ["SDL_VIDEODRIVER"] = "dummy"

import numpy as np
from pathlib import Path
import imageio

from environment.custom_env import CropManagementEnv, ACTION_NAMES

VIDEO_DIR = Path("results/videos")
VIDEO_DIR.mkdir(parents=True, exist_ok=True)

FPS = 10  # Playback speed


def record_episode(agent_name, get_action, num_episodes=1):
    """Run an agent, capture every frame, and save as MP4."""
    env = CropManagementEnv(render_mode="rgb_array")

    for ep in range(num_episodes):
        print(f"\n{'='*60}")
        print(f"Recording: {agent_name} (Episode {ep+1})")
        print(f"{'='*60}")

        obs, info = env.reset()
        done = False
        frames = []

        # Capture initial frame (hold for ~1 second)
        frame = env.render()
        for _ in range(FPS):
            frames.append(frame)

        step = 0
        while not done:
            action = get_action(obs)
            obs, reward, terminated, truncated, info = env.step(action)
            step += 1
            done = terminated or truncated

            frame = env.render()
            # 2 frames per step = ~0.2s per day at 10fps
            frames.append(frame)
            frames.append(frame)

            if step % 20 == 0:
                day = info.get("day", step)
                print(f"  Day {day} | Action: {ACTION_NAMES[action]:<18s} | "
                      f"Health: {info.get('crop_health', 0):.0%}")

        # Hold final frame for ~2 seconds
        for _ in range(FPS * 2):
            frames.append(frame)

        # Save video
        filename = VIDEO_DIR / f"{agent_name}_ep{ep+1}.mp4"
        imageio.mimwrite(str(filename), frames, fps=FPS, quality=8)
        print(f"  Saved: {filename} ({len(frames)} frames, ~{len(frames)/FPS:.0f}s)")

    env.close()


# ============================================================
# 1. Random Agent
# ============================================================
def random_action(obs):
    return np.random.randint(0, 8)

record_episode("random_agent", random_action, num_episodes=2)


# ============================================================
# 2. DQN Agent (best model)
# ============================================================
try:
    from stable_baselines3 import DQN
    dqn_path = Path("models/dqn/very_high_lr/best_model.zip")
    if not dqn_path.exists():
        dqn_path = Path("models/dqn/very_high_lr/final_model.zip")
    dqn_model = DQN.load(str(dqn_path))

    def dqn_action(obs):
        action, _ = dqn_model.predict(obs, deterministic=True)
        return int(action)

    record_episode("dqn_agent", dqn_action)
except Exception as e:
    print(f"DQN recording failed: {e}")


# ============================================================
# 3. PPO Agent (best model)
# ============================================================
try:
    from stable_baselines3 import PPO
    ppo_path = Path("models/pg/ppo/many_epochs/best_model.zip")
    if not ppo_path.exists():
        ppo_path = Path("models/pg/ppo/many_epochs/final_model.zip")
    ppo_model = PPO.load(str(ppo_path))

    def ppo_action(obs):
        action, _ = ppo_model.predict(obs, deterministic=True)
        return int(action)

    record_episode("ppo_agent", ppo_action)
except Exception as e:
    print(f"PPO recording failed: {e}")


# ============================================================
# 4. REINFORCE Agent (best model)
# ============================================================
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

    record_episode("reinforce_agent", reinforce_action)
except Exception as e:
    print(f"REINFORCE recording failed: {e}")


print(f"\nAll videos saved to: {VIDEO_DIR.resolve()}")
