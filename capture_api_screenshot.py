"""
Render the CropAdvisoryAPI JSON request/response as clean, readable screenshot images.
"""

import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import json
import numpy as np
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUTPUT_DIR = Path("results/screenshots")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

from environment.custom_env import CropManagementEnv, ACTION_NAMES
from main import CropAdvisoryAPI

# Load the best PPO model
from stable_baselines3 import PPO
ppo_path = Path("models/pg/ppo/many_epochs/best_model.zip")
if not ppo_path.exists():
    ppo_path = Path("models/pg/ppo/many_epochs/final_model.zip")
model = PPO.load(str(ppo_path))
api = CropAdvisoryAPI(model, "sb3")


def render_json_block(text, filename, title, title_color="#a6e3a1", highlight_keys=None):
    """Render a JSON block as a dark-themed code screenshot."""
    lines = text.split("\n")
    n_lines = len(lines)
    fig_h = max(4, 0.32 * n_lines + 1.5)

    fig, ax = plt.subplots(figsize=(10, fig_h))
    fig.patch.set_facecolor("#1e1e2e")
    ax.set_facecolor("#282a36")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # Title bar
    ax.text(0.03, 0.97, title, fontsize=14, fontweight="bold",
            color=title_color, va="top", fontfamily="monospace",
            transform=ax.transAxes)

    # Render each line with syntax coloring
    y_start = 0.90
    line_height = 1.0 / (n_lines + 5)

    for i, line in enumerate(lines):
        y = y_start - i * line_height
        if y < 0.02:
            break

        # Basic syntax highlighting
        colored_line = line
        color = "#cdd6f4"  # default text

        stripped = line.strip()
        if stripped.startswith('"') and '":' in stripped:
            # Key-value line
            key = stripped.split('":')[0].strip('"')
            if highlight_keys and key in highlight_keys:
                color = "#f38ba8"  # red/pink for highlighted keys
            else:
                color = "#89b4fa"  # blue for keys
        elif stripped.startswith('"') and stripped.endswith((',', '"')):
            color = "#a6e3a1"  # green for string values
        elif stripped in ("{", "}", "[", "]", "{}", "[]") or stripped.rstrip(",") in ("{", "}", "[", "]"):
            color = "#6c7086"  # dim for brackets
        elif "LOW SOIL MOISTURE" in stripped or "HIGH PEST" in stripped or "LOW BUDGET" in stripped:
            color = "#f38ba8"  # red for alerts

        ax.text(0.03, y, line, fontsize=10.5, color=color,
                va="top", fontfamily="monospace", transform=ax.transAxes)

    # Border
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_color("#585880")
        spine.set_linewidth(2)

    path = OUTPUT_DIR / filename
    plt.savefig(path, dpi=150, bbox_inches="tight", facecolor="#1e1e2e", pad_inches=0.3)
    plt.close()
    print(f"Saved: {path}")


# ============================
# Scenario 1: Drought-stressed
# ============================
request1 = {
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
}

resp1 = api.get_recommendation(request1)
resp1_clean = {k: v for k, v in resp1.items()
               if k not in ("farmer_input", "action_probabilities")}

render_json_block(
    json.dumps(request1, indent=2),
    "api_request_drought.png",
    "REQUEST  -  Farmer Data (Drought-Stressed Maize, Day 45)",
    title_color="#f9e2af",
)

render_json_block(
    json.dumps(resp1_clean, indent=2, ensure_ascii=False),
    "api_response_drought.png",
    "RESPONSE  -  RL Agent Recommendation (PPO best model)",
    title_color="#a6e3a1",
    highlight_keys=["recommended_action", "advice_en", "advice_rw", "risk_alerts", "confidence"],
)


# ============================
# Scenario 2: Harvest-ready
# ============================
request2 = {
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
}

resp2 = api.get_recommendation(request2)
resp2_clean = {k: v for k, v in resp2.items()
               if k not in ("farmer_input", "action_probabilities")}

render_json_block(
    json.dumps(request2, indent=2),
    "api_request_harvest.png",
    "REQUEST  -  Farmer Data (Mature Beans, Day 100)",
    title_color="#f9e2af",
)

render_json_block(
    json.dumps(resp2_clean, indent=2, ensure_ascii=False),
    "api_response_harvest.png",
    "RESPONSE  -  RL Agent Recommendation (PPO best model)",
    title_color="#a6e3a1",
    highlight_keys=["recommended_action", "advice_en", "advice_rw", "risk_alerts", "confidence"],
)

print("\nDone! 4 images saved.")
