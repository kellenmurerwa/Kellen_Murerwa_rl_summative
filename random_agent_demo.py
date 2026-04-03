"""
Random Agent Demo - Static File
=================================
Demonstrates the environment visualization with a random agent
taking random actions (no trained model). This shows all GUI
components and environment dynamics without any training.

Run:
    python random_agent_demo.py
"""

import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from environment.custom_env import CropManagementEnv, ACTION_NAMES


def main():
    print("=" * 60)
    print("RANDOM AGENT DEMO - Smart Crop Management")
    print("Nyagatare District, Rwanda")
    print("=" * 60)
    print("\nThis demo shows the environment with RANDOM actions.")
    print("No trained model is used — purely for visualization.\n")

    env = CropManagementEnv(render_mode="human")

    for episode in range(3):
        obs, info = env.reset()
        total_reward = 0
        done = False
        step = 0

        print(f"\n--- Episode {episode + 1} | Season: {info['season']} ---")

        while not done:
            # Random action (no model)
            action = env.action_space.sample()

            obs, reward, terminated, truncated, info = env.step(action)
            total_reward += reward
            step += 1
            done = terminated or truncated

            # Render the Pygame GUI
            env.render()

            # Print status every 10 steps
            if step % 10 == 0:
                print(
                    f"  Day {info['day']:3d} | "
                    f"Action: {ACTION_NAMES[action]:<18s} | "
                    f"Crop: {info['crop_type']:<6s} "
                    f"Stage: {info['growth_stage_name']:<12s} | "
                    f"Health: {info['crop_health']:.0%} | "
                    f"Budget: {info['budget']:.0f} | "
                    f"Reward: {total_reward:+.1f}"
                )

        # Episode summary
        status = "SOLD" if info.get("sold") else (
            "CROP DIED" if info["crop_health"] <= 0 else "SEASON ENDED")
        print(f"\n  Episode {episode + 1} Result: {status}")
        print(f"  Days: {step} | Total Reward: {total_reward:+.1f}")
        print(f"  Final crop: {info['crop_type']} | "
              f"Growth: {info['growth_stage']:.1%} | "
              f"Health: {info['crop_health']:.0%}")

    env.close()
    print("\n" + "=" * 60)
    print("Random demo complete. Run 'python main.py' for trained agent.")
    print("=" * 60)


if __name__ == "__main__":
    main()
