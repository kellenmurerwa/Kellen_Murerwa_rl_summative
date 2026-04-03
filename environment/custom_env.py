"""
Smart Crop Management Environment
===================================
A custom Gymnasium environment simulating a 120-day growing season on a
smallholder farm in Nyagatare District, Rwanda. The agent acts as a virtual
farming advisor, making daily decisions about planting, irrigation, fertilizer
application, pest control, harvesting, and selling — optimizing crop yield
and farmer income under stochastic weather conditions.

This environment models realistic agricultural dynamics for beans and maize,
calibrated to Nyagatare's semi-arid climate (~25-28°C avg, ~827mm annual
rainfall, two rainy seasons). It is designed to power a USSD-based advisory
system that delivers ML-driven recommendations to farmers via basic phones.
"""

import gymnasium as gym
import numpy as np
from gymnasium import spaces


# Action constants
WAIT = 0
PLANT_MAIZE = 1
PLANT_BEANS = 2
IRRIGATE = 3
FERTILIZE = 4
PESTICIDE = 5
HARVEST = 6
SELL = 7

ACTION_NAMES = [
    "Wait/Monitor", "Plant Maize", "Plant Beans", "Irrigate",
    "Apply Fertilizer", "Apply Pesticide", "Harvest", "Sell at Market"
]

# Crop type encoding
CROP_NONE = 0.0
CROP_MAIZE = 0.5
CROP_BEANS = 1.0


class CropManagementEnv(gym.Env):
    """
    Smart Crop Management Environment for Nyagatare District, Rwanda.

    Observation Space (17 dimensions, all normalized [0, 1]):
        0  day_of_season       - Current day / 120
        1  season_type          - 0 = Season A (Sep-Jan), 1 = Season B (Feb-Jun)
        2  temperature          - Normalized daily temperature
        3  rainfall             - Normalized daily rainfall
        4  soil_moisture        - Current soil moisture level
        5  soil_nitrogen        - Soil nutrient (nitrogen) level
        6  crop_type            - 0=none, 0.5=maize, 1.0=beans
        7  growth_stage         - 0=unplanted to 1.0=harvestable
        8  crop_health          - Overall plant health
        9  pest_pressure        - Current pest threat level
        10 disease_risk         - Current disease risk
        11 days_since_irrigation - Normalized days since last irrigation
        12 days_since_fertilizer - Normalized days since last fertilizer
        13 days_since_pesticide  - Normalized days since last pesticide
        14 budget_remaining     - Remaining farmer budget (normalized)
        15 market_price         - Current crop market price
        16 drought_streak       - Consecutive days without rain / 21

    Action Space (8 discrete actions):
        0: Wait / Monitor      - Do nothing, observe conditions
        1: Plant Maize         - Plant maize seeds (cost: 15 budget)
        2: Plant Beans         - Plant bean seeds (cost: 10 budget)
        3: Irrigate            - Water the crops (cost: 8 budget)
        4: Apply Fertilizer    - Apply NPK fertilizer (cost: 12 budget)
        5: Apply Pesticide     - Apply pest control (cost: 10 budget)
        6: Harvest             - Harvest mature crops (cost: 5 budget)
        7: Sell at Market      - Sell harvested crop at current price (cost: 2 budget)

    Reward Structure:
        +100 * yield_quality * market_price  : Successful crop sale
        +20   : Optimal harvest timing bonus
        +3    : Growth stage advancement
        +1    : Crop health improvement
        +2    : Well-timed irrigation / fertilizer / pesticide
        -2    : Invalid action (wrong timing/state)
        -3    : Wasted resources (e.g., irrigating saturated soil)
        -5    : Crop under severe stress
        -30   : Episode ends without harvest
        -50   : Total crop failure (health reaches 0)

    Terminal Conditions:
        - Successful sale completed (terminated)
        - Crop death: health reaches 0 (terminated)
        - Season ends: day >= 120 (truncated)
        - Budget depleted with no harvestable crop (terminated)
    """

    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 10}

    # Action costs in budget units
    ACTION_COSTS = {
        WAIT: 0, PLANT_MAIZE: 15, PLANT_BEANS: 10, IRRIGATE: 8,
        FERTILIZE: 12, PESTICIDE: 10, HARVEST: 5, SELL: 2,
    }

    def __init__(self, render_mode=None, max_days=120):
        super().__init__()

        self.render_mode = render_mode
        self.max_days = max_days

        # 8 discrete actions
        self.action_space = spaces.Discrete(8)

        # 17-dimensional continuous observation, all normalized [0, 1]
        self.observation_space = spaces.Box(
            low=0.0, high=1.0, shape=(17,), dtype=np.float32
        )

        # Rendering state
        self._renderer = None
        self._screen = None
        self._clock = None
        self._action_log = []

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)

        # Season: randomly pick A (Sep-Jan) or B (Feb-Jun)
        self.season_type = self.np_random.integers(0, 2)

        # Day counter
        self.day = 0

        # Weather state
        self.temperature = 0.0
        self.rainfall = 0.0
        self.drought_streak = 0
        self._rain_state = "dry"  # Markov chain state

        # Soil state
        self.soil_moisture = self.np_random.uniform(0.3, 0.6)
        self.soil_nitrogen = self.np_random.uniform(0.4, 0.7)

        # Crop state
        self.crop_type = CROP_NONE
        self.growth_stage = 0.0
        self.crop_health = 1.0
        self.planted = False
        self.harvested = False
        self.sold = False

        # Threat state
        self.pest_pressure = self.np_random.uniform(0.0, 0.15)
        self.disease_risk = self.np_random.uniform(0.0, 0.1)

        # Action tracking
        self.days_since_irrigation = 14  # never irrigated
        self.days_since_fertilizer = 30
        self.days_since_pesticide = 21

        # Economy
        self.budget = 100.0
        self.initial_budget = 100.0
        self.market_price = self.np_random.uniform(0.4, 0.6)

        # Episode tracking
        self.total_reward = 0.0
        self.yield_quality = 0.0
        self._action_log = []

        # Generate today's weather
        self._update_weather()

        return self._get_obs(), self._get_info()

    def _update_weather(self):
        """Generate weather for the current day using Nyagatare climate model."""
        # Temperature: seasonal sinusoidal pattern + noise
        # Nyagatare averages 25-28°C, range ~20-32°C
        seasonal_phase = 2.0 * np.pi * self.day / self.max_days
        base_temp = 26.5 + 3.0 * np.sin(seasonal_phase)
        self.temperature = base_temp + self.np_random.normal(0, 1.5)
        self.temperature = np.clip(self.temperature, 18.0, 35.0)

        # Rainfall: Markov chain (wet/dry state)
        # Season A peak rainfall around day 30-80, Season B around day 20-70
        season_factor = self._season_rainfall_factor()

        if self._rain_state == "dry":
            p_rain = 0.20 + 0.20 * season_factor
        else:
            p_rain = 0.55  # rain tends to persist

        if self.np_random.random() < p_rain:
            self._rain_state = "wet"
            self.rainfall = self.np_random.exponential(8.0)
            self.rainfall = min(self.rainfall, 50.0)
            self.drought_streak = 0
        else:
            self._rain_state = "dry"
            self.rainfall = 0.0
            self.drought_streak += 1

    def _season_rainfall_factor(self):
        """Return rainfall probability factor based on season and day."""
        if self.season_type == 0:  # Season A: peak Oct-Dec (days 30-90)
            center, width = 60, 40
        else:  # Season B: peak Mar-May (days 20-70)
            center, width = 45, 35

        dist = abs(self.day - center)
        return max(0.0, 1.0 - dist / width)

    def step(self, action):
        action = int(action)  # handle numpy array/int from SB3
        self.day += 1
        reward = 0.0

        # Check action affordability
        cost = self.ACTION_COSTS[action]
        can_afford = self.budget >= cost

        # Track previous growth stage for milestone rewards
        prev_growth = self.growth_stage

        # ---- Process action ----
        if action == WAIT:
            # Penalize waiting if crop not planted yet (encourages planting)
            if not self.planted and self.day <= 30:
                reward -= 1.0

        elif action == PLANT_MAIZE:
            if not self.planted and can_afford and self.day <= 30:
                self.budget -= cost
                self.planted = True
                self.crop_type = CROP_MAIZE
                self.growth_stage = 0.05
                self.crop_health = 1.0
                reward += 10.0  # strong reward for planting
            else:
                reward -= 1.0  # mild penalty for invalid

        elif action == PLANT_BEANS:
            if not self.planted and can_afford and self.day <= 30:
                self.budget -= cost
                self.planted = True
                self.crop_type = CROP_BEANS
                self.growth_stage = 0.05
                self.crop_health = 1.0
                reward += 10.0
            else:
                reward -= 1.0

        elif action == IRRIGATE:
            if self.planted and can_afford:
                self.budget -= cost
                self.days_since_irrigation = 0
                if self.soil_moisture < 0.3:
                    reward += 3.0  # well-timed
                elif self.soil_moisture > 0.7:
                    reward -= 2.0  # wasted water
                else:
                    reward += 0.5
                self.soil_moisture = min(1.0, self.soil_moisture + 0.3)
            else:
                reward -= 1.0

        elif action == FERTILIZE:
            if self.planted and can_afford:
                self.budget -= cost
                self.days_since_fertilizer = 0
                if 0.2 <= self.growth_stage <= 0.7:
                    reward += 3.0  # best during vegetative/flowering
                else:
                    reward += 0.5
                self.soil_nitrogen = min(1.0, self.soil_nitrogen + 0.4)
            else:
                reward -= 1.0

        elif action == PESTICIDE:
            if self.planted and can_afford:
                self.budget -= cost
                self.days_since_pesticide = 0
                if self.pest_pressure > 0.4:
                    reward += 3.0  # well-timed
                else:
                    reward += 0.5
                self.pest_pressure = max(0.0, self.pest_pressure - 0.6)
                self.disease_risk = max(0.0, self.disease_risk - 0.3)
            else:
                reward -= 1.0

        elif action == HARVEST:
            if self.planted and not self.harvested and self.growth_stage >= 0.8 and can_afford:
                self.budget -= cost
                self.harvested = True
                self.yield_quality = self.crop_health * min(self.growth_stage / 0.9, 1.0)
                if self.growth_stage >= 0.9:
                    reward += 25.0  # optimal harvest timing
                else:
                    reward += 10.0
            else:
                reward -= 1.0

        elif action == SELL:
            if self.harvested and not self.sold and can_afford:
                self.budget -= cost
                self.sold = True
                base_yield = 1.0 if self.crop_type == CROP_MAIZE else 0.8
                sale_reward = 100.0 * self.yield_quality * base_yield * self.market_price
                reward += sale_reward
            else:
                reward -= 1.0

        # ---- Update environment dynamics ----
        self._update_weather()
        self._update_soil()
        self._update_crop_growth()
        self._update_crop_health()
        self._update_pests()
        self._update_market()

        # Increment action tracking counters
        self.days_since_irrigation += 1
        self.days_since_fertilizer += 1
        self.days_since_pesticide += 1

        # ---- Dense reward shaping ----
        if self.planted and not self.harvested:
            # Continuous growth reward — key signal for learning
            growth_delta = self.growth_stage - prev_growth
            if growth_delta > 0:
                reward += growth_delta * 30.0  # ~0.24 per step at optimal

            # Growth milestone bonuses (each 0.2 = new stage)
            if int(self.growth_stage * 5) > int(prev_growth * 5):
                reward += 5.0

            # Health maintenance reward
            if self.crop_health > 0.7:
                reward += 0.2  # small per-step bonus for healthy crop

            # Crop stress penalty
            if self.crop_health < 0.3:
                reward -= 2.0

        # ---- Terminal conditions ----
        terminated = False
        truncated = False

        if self.sold:
            terminated = True

        if self.planted and self.crop_health <= 0.0:
            reward -= 20.0  # crop death
            terminated = True

        if self.budget <= 0 and not self.harvested and self.growth_stage < 0.8:
            reward -= 5.0  # bankrupt with no harvest
            terminated = True

        if self.day >= self.max_days:
            truncated = True
            if not self.sold:
                reward -= 10.0  # season ended without selling

        # Log action
        self._action_log.append({
            "day": self.day,
            "action": ACTION_NAMES[action],
            "reward": round(reward, 1),
        })
        if len(self._action_log) > 10:
            self._action_log.pop(0)

        self.total_reward += reward

        return self._get_obs(), reward, terminated, truncated, self._get_info()

    def _update_soil(self):
        """Update soil moisture and nitrogen based on weather and crop uptake."""
        # Evapotranspiration
        evapotranspiration = 0.02 + 0.01 * (self.temperature - 20.0) / 15.0

        # Crop water uptake
        crop_uptake = 0.03 * self.growth_stage if self.planted else 0.0

        # Rainfall adds moisture
        self.soil_moisture += self.rainfall / 50.0
        self.soil_moisture -= evapotranspiration + crop_uptake
        self.soil_moisture = np.clip(self.soil_moisture, 0.0, 1.0)

        # Nitrogen depletion during growth
        if self.planted and self.growth_stage > 0.1:
            self.soil_nitrogen -= 0.005 * self.growth_stage
            self.soil_nitrogen = max(0.0, self.soil_nitrogen)

    def _update_crop_growth(self):
        """Update crop growth stage based on conditions."""
        if not self.planted or self.harvested or self.crop_health <= 0:
            return

        # Base growth rate
        growth_rate = 0.008 * self.crop_health

        # Moisture factor
        if 0.25 < self.soil_moisture < 0.8:
            growth_rate *= 1.5  # optimal moisture
        elif self.soil_moisture < 0.15:
            growth_rate *= 0.3  # drought stress

        # Temperature factor (optimal 22-30°C for Nyagatare crops)
        if 22.0 <= self.temperature <= 30.0:
            growth_rate *= 1.3
        elif self.temperature < 18.0 or self.temperature > 33.0:
            growth_rate *= 0.5

        # Nutrient factor
        nutrient_factor = min(self.soil_nitrogen / 0.3, 1.0)
        growth_rate *= (0.5 + 0.5 * nutrient_factor)

        # Beans grow slightly faster than maize
        if self.crop_type == CROP_BEANS:
            growth_rate *= 1.15

        prev_stage = self.growth_stage
        self.growth_stage = min(1.0, self.growth_stage + growth_rate)

        # Check for stage advancement (each 0.2 = new stage)
        if int(self.growth_stage * 5) > int(prev_stage * 5):
            # Will be rewarded in step() via info tracking
            pass

    def _update_crop_health(self):
        """Update crop health based on stress factors."""
        if not self.planted or self.harvested:
            return

        # Drought stress (reduced rates so crops survive longer)
        if self.soil_moisture < 0.15:
            self.crop_health -= 0.02 * (1.0 - self.soil_moisture / 0.15)

        # Waterlogging
        if self.soil_moisture > 0.85:
            self.crop_health -= 0.015

        # Pest damage
        if self.pest_pressure > 0.5:
            self.crop_health -= 0.02 * self.pest_pressure

        # Disease damage
        if self.disease_risk > 0.5:
            self.crop_health -= 0.015 * self.disease_risk

        # Natural recovery under good conditions
        if (self.soil_moisture > 0.2 and self.pest_pressure < 0.4
                and self.disease_risk < 0.4):
            self.crop_health += 0.015

        self.crop_health = np.clip(self.crop_health, 0.0, 1.0)

    def _update_pests(self):
        """Update pest pressure and disease risk."""
        # Pests thrive in warm, moist conditions
        temp_factor = max(0, (self.temperature - 20.0)) / 15.0
        pest_growth = 0.012 * temp_factor * self.soil_moisture
        self.pest_pressure += pest_growth + self.np_random.normal(0, 0.02)
        self.pest_pressure = np.clip(self.pest_pressure, 0.0, 1.0)

        # Disease thrives in excess moisture
        disease_growth = 0.03 * max(0.0, self.soil_moisture - 0.6)
        self.disease_risk += disease_growth + self.np_random.normal(0, 0.01)
        self.disease_risk = np.clip(self.disease_risk, 0.0, 1.0)

    def _update_market(self):
        """Update market price with random walk and seasonal trend."""
        seasonal_trend = 0.001 * (self.day / self.max_days)
        self.market_price += self.np_random.normal(seasonal_trend, 0.02)
        self.market_price = np.clip(self.market_price, 0.2, 1.0)

    def _get_obs(self):
        """Return normalized observation vector."""
        obs = np.array([
            self.day / self.max_days,                           # 0: day
            float(self.season_type),                            # 1: season
            (self.temperature - 18.0) / 17.0,                   # 2: temp [18-35] -> [0,1]
            min(self.rainfall / 50.0, 1.0),                     # 3: rainfall
            self.soil_moisture,                                 # 4: soil moisture
            self.soil_nitrogen,                                 # 5: nitrogen
            self.crop_type,                                     # 6: crop type
            self.growth_stage,                                  # 7: growth stage
            self.crop_health,                                   # 8: crop health
            self.pest_pressure,                                 # 9: pests
            self.disease_risk,                                  # 10: disease
            min(self.days_since_irrigation / 14.0, 1.0),        # 11: irrigation
            min(self.days_since_fertilizer / 30.0, 1.0),        # 12: fertilizer
            min(self.days_since_pesticide / 21.0, 1.0),         # 13: pesticide
            self.budget / self.initial_budget,                  # 14: budget
            self.market_price,                                  # 15: market price
            min(self.drought_streak / 21.0, 1.0),               # 16: drought
        ], dtype=np.float32)

        return np.clip(obs, 0.0, 1.0)

    def _get_info(self):
        """Return human-readable state information."""
        # Growth stage names
        stage_names = ["Unplanted", "Germination", "Vegetative",
                       "Flowering", "Maturity", "Harvestable"]
        stage_idx = min(int(self.growth_stage * 5), 5)

        crop_names = {CROP_NONE: "None", CROP_MAIZE: "Maize", CROP_BEANS: "Beans"}

        return {
            "day": self.day,
            "max_days": self.max_days,
            "season": "A (Sep-Jan)" if self.season_type == 0 else "B (Feb-Jun)",
            "temperature": round(self.temperature, 1),
            "rainfall": round(self.rainfall, 1),
            "soil_moisture": round(self.soil_moisture, 2),
            "soil_nitrogen": round(self.soil_nitrogen, 2),
            "crop_type": crop_names[self.crop_type],
            "growth_stage": round(self.growth_stage, 3),
            "growth_stage_name": stage_names[stage_idx],
            "crop_health": round(self.crop_health, 2),
            "pest_pressure": round(self.pest_pressure, 2),
            "disease_risk": round(self.disease_risk, 2),
            "budget": round(self.budget, 1),
            "market_price": round(self.market_price, 2),
            "drought_streak": self.drought_streak,
            "planted": self.planted,
            "harvested": self.harvested,
            "sold": self.sold,
            "total_reward": round(self.total_reward, 1),
            "action_log": list(self._action_log),
        }

    def render(self):
        if self.render_mode == "human":
            from environment.rendering import render_frame
            return render_frame(self)
        elif self.render_mode == "rgb_array":
            from environment.rendering import render_to_array
            return render_to_array(self)

    def close(self):
        if self._screen is not None:
            import pygame
            pygame.quit()
            self._screen = None
