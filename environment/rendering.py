"""
Pygame Visualization for the Smart Crop Management Environment.
Renders a top-down view of the farm plot with weather, soil, crop status,
action log, and reward panels — providing a rich 2D simulation display.
"""

import math
import numpy as np

try:
    import pygame
    PYGAME_AVAILABLE = True
except ImportError:
    PYGAME_AVAILABLE = False

# ---- Colors ----
BLACK = (0, 0, 0)
WHITE = (255, 255, 255)
DARK_BG = (35, 40, 35)
PANEL_BG = (45, 50, 45)
BORDER = (80, 90, 80)

# Farm colors
SOIL_DRY = (160, 120, 60)
SOIL_WET = (90, 65, 30)
CROP_GREEN = (40, 180, 50)
CROP_YELLOW = (200, 200, 40)
CROP_BROWN = (160, 120, 50)
CROP_DEAD = (100, 80, 50)

# Status colors
HEALTH_HIGH = (50, 200, 80)
HEALTH_MID = (220, 200, 40)
HEALTH_LOW = (220, 60, 50)
WATER_BLUE = (60, 140, 220)
NITROGEN_GREEN = (60, 180, 80)
PEST_RED = (200, 60, 50)
DISEASE_ORANGE = (220, 140, 40)
GOLD = (220, 200, 60)
SKY_BLUE = (100, 160, 220)
RAIN_BLUE = (80, 130, 200)
SUN_YELLOW = (255, 220, 60)

# Layout
WINDOW_W = 900
WINDOW_H = 650
FARM_X, FARM_Y = 20, 60
FARM_W, FARM_H = 420, 360
PANEL_X = 460
PANEL_W = 420


def _lerp_color(c1, c2, t):
    """Linear interpolation between two colors."""
    t = max(0.0, min(1.0, t))
    return tuple(int(c1[i] + (c2[i] - c1[i]) * t) for i in range(3))


def _status_color(value):
    """Return green/yellow/red based on value [0,1]."""
    if value > 0.6:
        return HEALTH_HIGH
    elif value > 0.3:
        return HEALTH_MID
    return HEALTH_LOW


def _draw_bar(surface, x, y, w, h, value, color, label, font, max_label=None):
    """Draw a labeled progress bar."""
    # Background
    pygame.draw.rect(surface, (60, 60, 60), (x, y, w, h), border_radius=3)
    # Fill
    fill_w = max(0, int(w * min(value, 1.0)))
    if fill_w > 0:
        pygame.draw.rect(surface, color, (x, y, fill_w, h), border_radius=3)
    # Border
    pygame.draw.rect(surface, BORDER, (x, y, w, h), 1, border_radius=3)
    # Label
    lbl = font.render(label, True, WHITE)
    surface.blit(lbl, (x, y - 16))
    # Value text
    if max_label:
        val_text = font.render(max_label, True, WHITE)
    else:
        val_text = font.render(f"{value:.0%}", True, WHITE)
    surface.blit(val_text, (x + w + 5, y + 1))


def _init_pygame(env):
    """Initialize pygame if needed."""
    if not PYGAME_AVAILABLE:
        raise ImportError("pygame is required for rendering. pip install pygame")

    if env._screen is None:
        pygame.init()
        if env.render_mode == "human":
            env._screen = pygame.display.set_mode((WINDOW_W, WINDOW_H))
            pygame.display.set_caption(
                "Smart Crop Management - Nyagatare District, Rwanda")
        else:
            env._screen = pygame.Surface((WINDOW_W, WINDOW_H))
        env._clock = pygame.time.Clock()
        env._font = pygame.font.SysFont("consolas", 13)
        env._font_med = pygame.font.SysFont("consolas", 15, bold=True)
        env._font_large = pygame.font.SysFont("consolas", 18, bold=True)
        env._font_title = pygame.font.SysFont("consolas", 20, bold=True)


def _draw_header(screen, env):
    """Draw the top header bar."""
    pygame.draw.rect(screen, (30, 35, 30), (0, 0, WINDOW_W, 50))
    pygame.draw.line(screen, BORDER, (0, 50), (WINDOW_W, 50), 2)

    title = env._font_title.render(
        "SMART CROP ADVISORY - Nyagatare District", True, CROP_GREEN)
    screen.blit(title, (15, 5))

    season = "Season A (Sep-Jan)" if env.season_type == 0 else "Season B (Feb-Jun)"
    info = env._font_med.render(
        f"Day {env.day}/{env.max_days}  |  {season}  |  "
        f"Budget: {env.budget:.0f}/100", True, WHITE)
    screen.blit(info, (15, 28))


def _draw_farm_plot(screen, env):
    """Draw the main farm plot with soil, crops, and weather effects."""
    # Soil color based on moisture
    soil_color = _lerp_color(SOIL_DRY, SOIL_WET, env.soil_moisture)
    pygame.draw.rect(screen, soil_color, (FARM_X, FARM_Y, FARM_W, FARM_H))
    pygame.draw.rect(screen, BORDER, (FARM_X, FARM_Y, FARM_W, FARM_H), 2)

    if not env.planted:
        # Empty field - draw soil rows
        for row in range(8):
            y = FARM_Y + 20 + row * 42
            pygame.draw.line(screen, _lerp_color(soil_color, DARK_BG, 0.3),
                             (FARM_X + 15, y), (FARM_X + FARM_W - 15, y), 2)
        msg = env._font_large.render("READY TO PLANT", True, WHITE)
        screen.blit(msg, (FARM_X + FARM_W // 2 - 80, FARM_Y + FARM_H // 2 - 10))
        return

    # Draw crops in a grid pattern
    crop_color = _lerp_color(CROP_DEAD, CROP_GREEN, env.crop_health)
    if env.harvested:
        crop_color = GOLD
    elif env.growth_stage > 0.85:
        crop_color = _lerp_color(CROP_GREEN, CROP_YELLOW, 0.5)

    rows, cols = 6, 10
    for r in range(rows):
        for c in range(cols):
            cx = FARM_X + 30 + c * 38
            cy = FARM_Y + 30 + r * 55

            if env.harvested:
                # Show harvested bundles
                pygame.draw.rect(screen, GOLD,
                                 (cx - 5, cy + 5, 12, 8), border_radius=2)
                continue

            # Crop height based on growth stage
            max_h = 40
            h = int(max_h * min(env.growth_stage / 0.8, 1.0))
            if h < 3:
                # Seed dot
                pygame.draw.circle(screen, (100, 80, 40), (cx, cy + 15), 3)
                continue

            # Stem
            pygame.draw.line(screen, crop_color,
                             (cx, cy + 20), (cx, cy + 20 - h), 2)

            # Leaves (appear at vegetative stage)
            if env.growth_stage > 0.3:
                leaf_len = min(8, int(env.growth_stage * 12))
                pygame.draw.line(screen, crop_color,
                                 (cx, cy + 20 - h // 2),
                                 (cx - leaf_len, cy + 20 - h // 2 - 3), 2)
                pygame.draw.line(screen, crop_color,
                                 (cx, cy + 20 - h // 2 + 5),
                                 (cx + leaf_len, cy + 20 - h // 2 + 2), 2)

            # Flower/fruit (appear at flowering/maturity)
            if env.growth_stage > 0.6:
                fruit_color = CROP_YELLOW if env.crop_type == 0.5 else (180, 140, 100)
                size = int(3 + env.growth_stage * 3)
                pygame.draw.circle(screen, fruit_color,
                                   (cx, cy + 20 - h), size)

    # Pest overlay (red dots)
    if env.pest_pressure > 0.3:
        n_pests = int(env.pest_pressure * 25)
        for _ in range(n_pests):
            px = FARM_X + np.random.randint(10, FARM_W - 10)
            py = FARM_Y + np.random.randint(10, FARM_H - 10)
            pygame.draw.circle(screen, PEST_RED, (px, py), 2)

    # Rain overlay
    if env.rainfall > 0:
        n_drops = min(int(env.rainfall * 3), 60)
        for _ in range(n_drops):
            rx = FARM_X + np.random.randint(0, FARM_W)
            ry = FARM_Y + np.random.randint(0, FARM_H)
            pygame.draw.line(screen, RAIN_BLUE, (rx, ry), (rx - 2, ry + 8), 1)

    # Crop type label
    crop_name = "Maize" if env.crop_type == 0.5 else "Beans"
    label = env._font_med.render(f"Crop: {crop_name}", True, WHITE)
    screen.blit(label, (FARM_X + 5, FARM_Y + FARM_H + 5))


def _draw_weather_panel(screen, env):
    """Draw weather information panel."""
    y = FARM_Y
    x = PANEL_X
    w = PANEL_W

    # Panel background
    pygame.draw.rect(screen, PANEL_BG, (x, y, w, 90), border_radius=5)
    pygame.draw.rect(screen, BORDER, (x, y, w, 90), 1, border_radius=5)

    title = env._font_med.render("WEATHER", True, SKY_BLUE)
    screen.blit(title, (x + 10, y + 5))

    # Weather icon (sun or rain)
    icon_x = x + w - 50
    if env.rainfall > 0:
        # Rain cloud
        pygame.draw.circle(screen, (150, 150, 160), (icon_x, y + 30), 15)
        pygame.draw.circle(screen, (150, 150, 160), (icon_x + 12, y + 28), 12)
        pygame.draw.circle(screen, (150, 150, 160), (icon_x - 10, y + 32), 10)
        for i in range(3):
            pygame.draw.line(screen, RAIN_BLUE,
                             (icon_x - 8 + i * 10, y + 45),
                             (icon_x - 10 + i * 10, y + 55), 2)
    else:
        # Sun
        pygame.draw.circle(screen, SUN_YELLOW, (icon_x, y + 35), 15)
        for angle in range(0, 360, 45):
            rad = math.radians(angle)
            sx = icon_x + int(22 * math.cos(rad))
            sy = y + 35 + int(22 * math.sin(rad))
            pygame.draw.line(screen, SUN_YELLOW,
                             (icon_x + int(17 * math.cos(rad)),
                              y + 35 + int(17 * math.sin(rad))),
                             (sx, sy), 2)

    # Temperature
    temp_text = env._font.render(
        f"Temperature: {env.temperature:.1f}°C", True, WHITE)
    screen.blit(temp_text, (x + 10, y + 28))

    # Rainfall
    rain_text = env._font.render(
        f"Rainfall: {env.rainfall:.1f} mm", True,
        RAIN_BLUE if env.rainfall > 0 else WHITE)
    screen.blit(rain_text, (x + 10, y + 46))

    # Drought
    drought_color = HEALTH_LOW if env.drought_streak > 7 else WHITE
    drought_text = env._font.render(
        f"Drought streak: {env.drought_streak} days", True, drought_color)
    screen.blit(drought_text, (x + 10, y + 64))


def _draw_soil_panel(screen, env):
    """Draw soil status panel."""
    y = FARM_Y + 100
    x = PANEL_X
    w = PANEL_W

    pygame.draw.rect(screen, PANEL_BG, (x, y, w, 85), border_radius=5)
    pygame.draw.rect(screen, BORDER, (x, y, w, 85), 1, border_radius=5)

    title = env._font_med.render("SOIL STATUS", True, NITROGEN_GREEN)
    screen.blit(title, (x + 10, y + 5))

    bar_w = 200
    _draw_bar(screen, x + 15, y + 38, bar_w, 14, env.soil_moisture,
              WATER_BLUE, "Moisture", env._font)
    _draw_bar(screen, x + 15, y + 65, bar_w, 14, env.soil_nitrogen,
              NITROGEN_GREEN, "Nitrogen", env._font)


def _draw_crop_panel(screen, env):
    """Draw crop status panel."""
    y = FARM_Y + 195
    x = PANEL_X
    w = PANEL_W

    pygame.draw.rect(screen, PANEL_BG, (x, y, w, 140), border_radius=5)
    pygame.draw.rect(screen, BORDER, (x, y, w, 140), 1, border_radius=5)

    title = env._font_med.render("CROP STATUS", True, CROP_GREEN)
    screen.blit(title, (x + 10, y + 5))

    bar_w = 200
    stage_names = ["Unplanted", "Germination", "Vegetative",
                   "Flowering", "Maturity", "Harvestable"]
    stage_idx = min(int(env.growth_stage * 5), 5)
    stage_name = stage_names[stage_idx]

    _draw_bar(screen, x + 15, y + 38, bar_w, 14, env.growth_stage,
              CROP_GREEN, f"Growth: {stage_name}", env._font,
              f"{env.growth_stage:.0%}")
    _draw_bar(screen, x + 15, y + 68, bar_w, 14, env.crop_health,
              _status_color(env.crop_health), "Health", env._font)
    _draw_bar(screen, x + 15, y + 98, bar_w, 14, env.pest_pressure,
              PEST_RED, "Pest Pressure", env._font)
    _draw_bar(screen, x + 15, y + 128, bar_w, 14, env.disease_risk,
              DISEASE_ORANGE, "Disease Risk", env._font)


def _draw_economy_panel(screen, env):
    """Draw market/economy panel."""
    y = FARM_Y + 345
    x = PANEL_X
    w = PANEL_W

    pygame.draw.rect(screen, PANEL_BG, (x, y, w, 60), border_radius=5)
    pygame.draw.rect(screen, BORDER, (x, y, w, 60), 1, border_radius=5)

    title = env._font_med.render("MARKET", True, GOLD)
    screen.blit(title, (x + 10, y + 5))

    bar_w = 200
    _draw_bar(screen, x + 15, y + 35, bar_w, 14, env.market_price,
              GOLD, "Price", env._font, f"{env.market_price:.2f}")


def _draw_action_log(screen, env):
    """Draw recent action log."""
    y = FARM_Y + FARM_H + 30
    x = FARM_X
    w = FARM_W
    h = 190

    pygame.draw.rect(screen, PANEL_BG, (x, y, w, h), border_radius=5)
    pygame.draw.rect(screen, BORDER, (x, y, w, h), 1, border_radius=5)

    title = env._font_med.render("ACTION LOG", True, WHITE)
    screen.blit(title, (x + 10, y + 5))

    for i, entry in enumerate(env._action_log[-8:]):
        color = HEALTH_HIGH if entry["reward"] > 0 else (
            HEALTH_LOW if entry["reward"] < -1 else WHITE)
        text = env._font.render(
            f"Day {entry['day']:3d}: {entry['action']:<18s} R={entry['reward']:+.1f}",
            True, color)
        screen.blit(text, (x + 10, y + 25 + i * 20))


def _draw_reward_panel(screen, env):
    """Draw cumulative reward display."""
    y = FARM_Y + 415
    x = PANEL_X
    w = PANEL_W

    pygame.draw.rect(screen, PANEL_BG, (x, y, w, 55), border_radius=5)
    pygame.draw.rect(screen, BORDER, (x, y, w, 55), 1, border_radius=5)

    title = env._font_med.render("TOTAL REWARD", True, WHITE)
    screen.blit(title, (x + 10, y + 5))

    rew_color = HEALTH_HIGH if env.total_reward >= 0 else HEALTH_LOW
    rew_text = env._font_large.render(
        f"{env.total_reward:+.1f}", True, rew_color)
    screen.blit(rew_text, (x + 15, y + 28))

    # Status indicators
    status_parts = []
    if env.planted:
        status_parts.append("PLANTED")
    if env.harvested:
        status_parts.append("HARVESTED")
    if env.sold:
        status_parts.append("SOLD")
    if not status_parts:
        status_parts.append("WAITING")

    status = env._font.render(" > ".join(status_parts), True, GOLD)
    screen.blit(status, (x + 150, y + 32))


def _draw_footer(screen, env):
    """Draw footer with legend."""
    y = WINDOW_H - 25
    pygame.draw.line(screen, BORDER, (0, y - 5), (WINDOW_W, y - 5), 1)

    legends = [
        (CROP_GREEN, "Healthy Crop"),
        (CROP_YELLOW, "Mature"),
        (PEST_RED, "Pest"),
        (RAIN_BLUE, "Rain"),
        (GOLD, "Harvested"),
    ]
    x = 15
    for color, text in legends:
        pygame.draw.circle(screen, color, (x + 5, y + 7), 5)
        lbl = env._font.render(text, True, (180, 180, 180))
        screen.blit(lbl, (x + 15, y))
        x += len(text) * 8 + 40


def render_frame(env):
    """Render a frame to the pygame display (human mode)."""
    _init_pygame(env)

    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            pygame.quit()
            env._screen = None
            return

    env._screen.fill(DARK_BG)

    _draw_header(env._screen, env)
    _draw_farm_plot(env._screen, env)
    _draw_weather_panel(env._screen, env)
    _draw_soil_panel(env._screen, env)
    _draw_crop_panel(env._screen, env)
    _draw_economy_panel(env._screen, env)
    _draw_action_log(env._screen, env)
    _draw_reward_panel(env._screen, env)
    _draw_footer(env._screen, env)

    pygame.display.flip()
    env._clock.tick(env.metadata["render_fps"])


def render_to_array(env):
    """Render a frame and return as numpy array (rgb_array mode)."""
    _init_pygame(env)

    env._screen.fill(DARK_BG)

    _draw_header(env._screen, env)
    _draw_farm_plot(env._screen, env)
    _draw_weather_panel(env._screen, env)
    _draw_soil_panel(env._screen, env)
    _draw_crop_panel(env._screen, env)
    _draw_economy_panel(env._screen, env)
    _draw_action_log(env._screen, env)
    _draw_reward_panel(env._screen, env)
    _draw_footer(env._screen, env)

    return np.transpose(
        np.array(pygame.surfarray.pixels3d(env._screen)), axes=(1, 0, 2))
