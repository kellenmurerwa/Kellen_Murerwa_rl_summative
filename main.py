"""
Main Entry Point - Smart Crop Management RL
=============================================
Runs the best-performing trained model with Pygame visualization,
or demonstrates random actions if no trained model is found.

Usage:
    python main.py                     # Run best model (auto-detect)
    python main.py --model dqn         # Run specific algorithm's best model
    python main.py --random            # Run random agent demo
    python main.py --train             # Train all models
    python main.py --train --algo dqn  # Train specific algorithm
    python main.py --plot              # Generate all report plots
    python main.py --api-demo          # Show JSON API serialization for USSD
"""

import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from environment.custom_env import CropManagementEnv, ACTION_NAMES


# ============================================================
# JSON API Serialization for USSD Integration
# ============================================================

class CropAdvisoryAPI:
    """
    JSON API interface that serializes the trained RL model's recommendations
    for use as a backend service in the USSD-based advisory system.

    This demonstrates how the trained agent can be integrated into a
    production pipeline — a USSD frontend sends farmer data, this API
    returns actionable advice formatted for SMS-length text menus.
    """

    ACTION_ADVICE = {
        0: "No action needed today. Continue monitoring your crops.",
        1: "Plant maize now — soil conditions are favorable for germination.",
        2: "Plant beans now — soil conditions are favorable for germination.",
        3: "Irrigate your field — soil moisture is low and crops need water.",
        4: "Apply fertilizer (NPK) — your crops need nutrients for growth.",
        5: "Apply pesticide — pest pressure is high and threatens your crop.",
        6: "Harvest your crop — it has reached maturity for optimal yield.",
        7: "Sell your harvest at market — prices are favorable today.",
    }

    ACTION_KINYARWANDA = {
        0: "Nta gikorwa gikenewe uyu munsi. Komeza gukurikirana.",
        1: "Tera ibigori ubu — ubutaka bwameze neza.",
        2: "Tera ibishyimbo ubu — ubutaka bwameze neza.",
        3: "Kuhira imirima — ubutaka bukeneye amazi.",
        4: "Shyiramo ifumbire — ibihingwa bikeneye intungamubiri.",
        5: "Shyiramo umuti w'ibyonnyi — ibyonnyi birenga urugero.",
        6: "Sarura umusaruro — ibihingwa byeze neza.",
        7: "Gurisha umusaruro — ibiciro ni byiza uyu munsi.",
    }

    def __init__(self, model, model_type="sb3"):
        self.model = model
        self.model_type = model_type

    def get_recommendation(self, farmer_data):
        """
        Get farming recommendation from trained RL model.

        Args:
            farmer_data: dict with farmer's current conditions

        Returns:
            dict: JSON-serializable recommendation for USSD frontend
        """
        obs = self._farmer_data_to_obs(farmer_data)

        if self.model_type == "reinforce":
            import torch
            obs_t = torch.FloatTensor(obs).unsqueeze(0)
            with torch.no_grad():
                probs = self.model.policy(obs_t).numpy()[0]
            action = int(np.argmax(probs))
            confidence = float(probs[action])
            all_probs = {ACTION_NAMES[i]: float(p) for i, p in enumerate(probs)}
        else:
            action, _ = self.model.predict(obs, deterministic=True)
            action = int(action)
            confidence = 0.85  # SB3 doesn't expose action probs easily
            all_probs = {}

        # Build risk alerts
        risk_alerts = []
        if farmer_data.get("soil_moisture", 0.5) < 0.2:
            risk_alerts.append("LOW SOIL MOISTURE: Drought risk detected.")
        if farmer_data.get("pest_pressure", 0) > 0.5:
            risk_alerts.append("HIGH PEST PRESSURE: Crop damage likely.")
        if farmer_data.get("budget_remaining", 100) < 20:
            risk_alerts.append("LOW BUDGET: Prioritize essential actions only.")

        return {
            "status": "success",
            "district": farmer_data.get("district", "Nyagatare"),
            "recommended_action": ACTION_NAMES[action],
            "action_id": action,
            "confidence": round(confidence, 2),
            "advice_en": self.ACTION_ADVICE[action],
            "advice_rw": self.ACTION_KINYARWANDA[action],
            "risk_alerts": risk_alerts,
            "action_probabilities": all_probs,
            "ussd_message": self._format_ussd(action, risk_alerts),
            "farmer_input": farmer_data,
        }

    def _farmer_data_to_obs(self, data):
        """Convert farmer-provided data to observation vector."""
        crop_map = {"none": 0.0, "maize": 0.5, "beans": 1.0}
        stage_map = {"unplanted": 0.0, "germination": 0.2, "vegetative": 0.4,
                     "flowering": 0.6, "maturity": 0.8, "harvestable": 1.0}

        return np.array([
            data.get("day_of_season", 30) / 120.0,
            1.0 if data.get("season", "A") == "B" else 0.0,
            (data.get("temperature", 26) - 18.0) / 17.0,
            min(data.get("rainfall_today", 0) / 50.0, 1.0),
            data.get("soil_moisture", 0.4),
            data.get("soil_nitrogen", 0.5),
            crop_map.get(data.get("crop_type", "none"), 0.0),
            stage_map.get(data.get("growth_stage", "unplanted"), 0.0),
            data.get("crop_health", 1.0),
            data.get("pest_pressure", 0.1),
            data.get("disease_risk", 0.1),
            data.get("days_since_irrigation", 7) / 14.0,
            data.get("days_since_fertilizer", 15) / 30.0,
            data.get("days_since_pesticide", 10) / 21.0,
            data.get("budget_remaining", 80) / 100.0,
            data.get("market_price", 0.5),
            data.get("drought_streak", 0) / 21.0,
        ], dtype=np.float32)

    def _format_ussd(self, action, risk_alerts):
        """Format as USSD-compatible short text message."""
        msg = f"AMAKURU Y'UBUHINZI:\n{self.ACTION_KINYARWANDA[action]}"
        if risk_alerts:
            msg += f"\n⚠ {risk_alerts[0]}"
        return msg

    def to_json(self, recommendation):
        return json.dumps(recommendation, indent=2, ensure_ascii=False)


def demo_api():
    """Demonstrate the JSON API for USSD integration."""
    print("=" * 60)
    print("CROP ADVISORY API - USSD Integration Demo")
    print("=" * 60)

    # Sample farmer data (as would come from USSD session + weather API)
    sample_requests = [
        {
            "district": "Nyagatare",
            "season": "A",
            "day_of_season": 5,
            "temperature": 27.5,
            "rainfall_today": 0.0,
            "soil_moisture": 0.45,
            "soil_nitrogen": 0.6,
            "crop_type": "none",
            "growth_stage": "unplanted",
            "crop_health": 1.0,
            "pest_pressure": 0.05,
            "disease_risk": 0.02,
            "budget_remaining": 95,
            "market_price": 0.5,
            "drought_streak": 2,
        },
        {
            "district": "Nyagatare",
            "season": "A",
            "day_of_season": 45,
            "temperature": 29.0,
            "rainfall_today": 0.0,
            "soil_moisture": 0.12,
            "soil_nitrogen": 0.3,
            "crop_type": "maize",
            "growth_stage": "vegetative",
            "crop_health": 0.7,
            "pest_pressure": 0.6,
            "disease_risk": 0.2,
            "budget_remaining": 55,
            "market_price": 0.55,
            "drought_streak": 8,
        },
        {
            "district": "Nyagatare",
            "season": "B",
            "day_of_season": 100,
            "temperature": 25.0,
            "rainfall_today": 5.0,
            "soil_moisture": 0.5,
            "soil_nitrogen": 0.2,
            "crop_type": "beans",
            "growth_stage": "maturity",
            "crop_health": 0.85,
            "pest_pressure": 0.15,
            "disease_risk": 0.1,
            "budget_remaining": 30,
            "market_price": 0.75,
            "drought_streak": 0,
        },
    ]

    # Try to load best model
    algo, config_name, _ = find_best_model()
    if algo:
        model = _load_model(algo, config_name)
        model_type = "reinforce" if algo == "reinforce" else "sb3"
        api = CropAdvisoryAPI(model, model_type)
    else:
        print("No trained model found. Using random policy for demo.\n")
        # Create a dummy model
        class RandomModel:
            def predict(self, obs, deterministic=False):
                return np.random.randint(0, 8), None
        api = CropAdvisoryAPI(RandomModel(), "sb3")

    for i, farmer_data in enumerate(sample_requests):
        print(f"\n{'─'*60}")
        print(f"USSD Request {i+1}: Farmer in {farmer_data['district']}")
        print(f"  Season: {farmer_data['season']}, Day: {farmer_data['day_of_season']}")
        print(f"  Crop: {farmer_data['crop_type']}, Stage: {farmer_data['growth_stage']}")
        print(f"{'─'*60}")

        recommendation = api.get_recommendation(farmer_data)
        print(api.to_json(recommendation))


# ============================================================
# Model loading and running
# ============================================================

def find_best_model():
    """Find the best performing model across all algorithms."""
    import pandas as pd

    best_reward = -float("inf")
    best_algo = None
    best_config = None

    for algo, path in [
        ("dqn", Path("results/dqn/dqn_summary.csv")),
        ("reinforce", Path("results/pg/reinforce/reinforce_summary.csv")),
        ("ppo", Path("results/pg/ppo/ppo_summary.csv")),
    ]:
        if path.exists():
            df = pd.read_csv(path)
            idx = df["mean_reward"].idxmax()
            if df.loc[idx, "mean_reward"] > best_reward:
                best_reward = df.loc[idx, "mean_reward"]
                best_algo = algo
                best_config = df.loc[idx, "name"]

    if best_algo:
        print(f"Best model: {best_algo.upper()} ({best_config}) "
              f"with mean reward: {best_reward:.2f}")

    return best_algo, best_config, best_reward


def _load_model(algo, config_name):
    """Load a trained model."""
    if algo == "reinforce":
        import torch
        from training.pg_training import REINFORCEAgent
        env = CropManagementEnv()
        agent = REINFORCEAgent(
            obs_dim=env.observation_space.shape[0],
            act_dim=env.action_space.n,
        )
        model_path = Path("models/pg/reinforce") / config_name / "best_model.pt"
        if not model_path.exists():
            model_path = Path("models/pg/reinforce") / config_name / "final_model.pt"
        agent.load(str(model_path))
        env.close()
        return agent
    else:
        from stable_baselines3 import DQN, PPO
        algo_map = {"dqn": DQN, "ppo": PPO}
        if algo == "dqn":
            model_dir = Path("models/dqn") / config_name
        else:
            model_dir = Path("models/pg") / algo / config_name
        model_path = model_dir / "best_model.zip"
        if not model_path.exists():
            model_path = model_dir / "final_model.zip"
        return algo_map[algo].load(str(model_path))


def run_agent(algo, config_name, num_episodes=3, render=True):
    """Run a trained agent in the environment."""
    print("=" * 60)
    print(f"RUNNING {algo.upper()} AGENT: {config_name}")
    print("=" * 60)

    render_mode = "human" if render else None
    env = CropManagementEnv(render_mode=render_mode)

    model = _load_model(algo, config_name)
    is_reinforce = (algo == "reinforce")

    for ep in range(num_episodes):
        obs, info = env.reset()
        total_reward = 0
        done = False
        step = 0

        print(f"\n--- Episode {ep + 1} | Season: {info['season']} ---")

        while not done:
            if is_reinforce:
                import torch
                obs_t = torch.FloatTensor(obs).unsqueeze(0)
                with torch.no_grad():
                    probs = model.policy(obs_t)
                    action = probs.argmax(dim=-1).item()
            else:
                action, _ = model.predict(obs, deterministic=True)
                action = int(action)

            obs, reward, terminated, truncated, info = env.step(action)
            total_reward += reward
            step += 1
            done = terminated or truncated

            if render:
                env.render()

            if step % 10 == 0:
                print(f"  Day {info['day']:3d} | Action: {ACTION_NAMES[action]:<18s} | "
                      f"Crop: {info['crop_type']:<6s} Stage: {info['growth_stage_name']:<12s} | "
                      f"Health: {info['crop_health']:.0%} | Budget: {info['budget']:.0f} | "
                      f"Reward: {total_reward:+.1f}")

        status = "SOLD" if info.get("sold") else (
            "CROP DIED" if info["crop_health"] <= 0 else "SEASON ENDED")
        print(f"  Result: {status} | Steps: {step} | "
              f"Total Reward: {total_reward:+.1f}")

    env.close()


def run_random_agent(num_episodes=3, render=True):
    """Demo with random agent."""
    print("=" * 60)
    print("RANDOM AGENT DEMONSTRATION")
    print("=" * 60)

    render_mode = "human" if render else None
    env = CropManagementEnv(render_mode=render_mode)

    for ep in range(num_episodes):
        obs, info = env.reset()
        total_reward = 0
        done = False
        step = 0

        print(f"\n--- Episode {ep + 1} | Season: {info['season']} ---")

        while not done:
            action = env.action_space.sample()
            obs, reward, terminated, truncated, info = env.step(action)
            total_reward += reward
            step += 1
            done = terminated or truncated

            if render:
                env.render()

            if step % 20 == 0:
                print(f"  Day {info['day']:3d} | Action: {ACTION_NAMES[action]:<18s} | "
                      f"Health: {info['crop_health']:.0%} | "
                      f"Reward: {total_reward:+.1f}")

        print(f"  Finished: Steps={step}, Reward={total_reward:+.1f}")

    env.close()


def main():
    parser = argparse.ArgumentParser(
        description="Smart Crop Management RL - Nyagatare District")
    parser.add_argument("--random", action="store_true",
                        help="Run random agent demo")
    parser.add_argument("--model", type=str, default=None,
                        choices=["dqn", "reinforce", "ppo"],
                        help="Specific model to run")
    parser.add_argument("--config", type=str, default=None,
                        help="Specific config name")
    parser.add_argument("--train", action="store_true",
                        help="Train models")
    parser.add_argument("--algo", type=str, default="all",
                        choices=["dqn", "reinforce", "ppo", "all"],
                        help="Algorithm to train")
    parser.add_argument("--plot", action="store_true",
                        help="Generate report plots")
    parser.add_argument("--api-demo", action="store_true",
                        help="Demonstrate JSON API for USSD")
    parser.add_argument("--episodes", type=int, default=3,
                        help="Number of episodes")
    parser.add_argument("--no-render", action="store_true",
                        help="Disable Pygame rendering")
    args = parser.parse_args()

    if args.train:
        if args.algo in ("dqn", "all"):
            from training.dqn_training import run_all_experiments
            run_all_experiments()
        if args.algo in ("reinforce", "all"):
            from training.pg_training import run_reinforce_experiments
            run_reinforce_experiments()
        if args.algo in ("ppo", "all"):
            from training.pg_training import run_ppo_experiments
            run_ppo_experiments()
        return

    if args.plot:
        from training.plot_results import generate_all_plots
        generate_all_plots()
        return

    if args.api_demo:
        demo_api()
        return

    if args.random:
        run_random_agent(num_episodes=args.episodes,
                         render=not args.no_render)
        return

    if args.model:
        algo = args.model
        config_name = args.config
        if not config_name:
            _, config_name, _ = find_best_model()
        if config_name:
            run_agent(algo, config_name, num_episodes=args.episodes,
                      render=not args.no_render)
        else:
            print(f"No trained {algo} model found. Run --train first.")
        return

    # Auto-detect best model
    algo, config_name, reward = find_best_model()
    if algo:
        run_agent(algo, config_name, num_episodes=args.episodes,
                  render=not args.no_render)
    else:
        print("No trained models found. Running random agent demo.")
        print("To train: python main.py --train\n")
        run_random_agent(num_episodes=args.episodes,
                         render=not args.no_render)


if __name__ == "__main__":
    main()
