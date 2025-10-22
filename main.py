import environment as environment
import numpy as np
import random
import time

from helpers.time import get_timeout, change_speed
from overlays.overlays import OverlayType, Overlay, cleanup_overlays, rm_overlay
from shortcuts.shortcuts import ShortcutListener

# look at individual state of a single raider
def individual_state(state_2d, position, self_code):
    s = state_2d.copy()
    if (0 <= position[0] < s.shape[0]) and (0 <= position[1] < s.shape[1]):
        s[position] = self_code
    return s.astype(np.float32, copy=False)

if __name__ == "__main__":
    # load the grid map from csv
    #grid_map = np.loadtxt("map_presets/attacker_hunt.csv", delimiter=",", dtype=int)
    grid_map = np.loadtxt("map_presets/attacker_randomness.csv", delimiter=",", dtype=int)

    # create the environment
    env = environment.RaiderGame(grid_map=grid_map)

    # create the shortcut listener
    listener = ShortcutListener()
    
    # set episode state
    truncated = False
    terminated = False
    speed_multiplier = 1.0
    is_paused = False
    is_monster_paused = False

    # action space dimensions
    RAIDER_ACTION_DIM = 8
    overlays: dict[OverlayType, Overlay] = {}

    # Main loop
    while not (truncated or terminated):
        overlays = cleanup_overlays(overlays)

        for key in listener.pressed_keys():
            key = str(key).lower()
            if key == '-':
                speed_multiplier = change_speed(speed_multiplier, -0.1)
                overlays[OverlayType.SPEED] = Overlay(OverlayType.SPEED, f"x{speed_multiplier:.1f}")
            elif key == '=':
                speed_multiplier = change_speed(speed_multiplier, 0.1)
                overlays[OverlayType.SPEED] = Overlay(OverlayType.SPEED, f"x{speed_multiplier:.1f}")
            elif key == '0':
                speed_multiplier = 1.0
                overlays[OverlayType.SPEED] = Overlay(OverlayType.SPEED, f"x{speed_multiplier:.1f}")
            elif key in ['p', 'key.space']:
                if is_paused:
                    is_paused = False
                    overlays[OverlayType.PAUSED] = Overlay(OverlayType.PAUSED, "RESUMED")
                else:
                    is_paused = True
                    overlays[OverlayType.PAUSED] = Overlay(OverlayType.PAUSED, "PAUSED", duration_ms=None)
            elif key == 'm':
                if is_monster_paused:
                    is_monster_paused = False
                    overlays[OverlayType.MONSTER_PAUSED] = Overlay(OverlayType.MONSTER_PAUSED, "MONSTERS RESUMED")
                else:
                    is_monster_paused = True
                    overlays[OverlayType.MONSTER_PAUSED] = Overlay(OverlayType.MONSTER_PAUSED, "MONSTERS PAUSED", duration_ms=None)
            elif key in ['q', 'Q', 'key.esc']:
                exit(0)


        # random for now (use policy later)
        raider_actions = [random.randint(0, RAIDER_ACTION_DIM  - 1) for _ in range(env.number_of_raiders)]

        # run a step
        fully_visible_state, monsterside_los, (monster_rewards, raider_rewards), \
            (monster_positions, raider_positions), truncated, terminated = env.step(raider_actions, is_paused, is_monster_paused)

        # render grid at each step
        env.render(fully_visible_state, overlays=overlays)
        time.sleep(get_timeout(speed_multiplier))

    if (env.number_of_raiders_dead < env.number_of_raiders) or (env.number_of_raiders_exited == env.number_of_raiders):
        print(f"Raiders Win: {env.number_of_raiders_dead} out of {env.number_of_raiders} raiders dead")
    elif env.number_of_raiders_dead == env.number_of_raiders:
        print("Monsters Win")
    else:
        print("Draw")

    # view monsters' line of sight
    env.render_line_of_sight(monsterside_los)

    # view raiders' line of sight
    raiderside_los = None
    if (env.number_of_raiders_exited < env.number_of_raiders):
        if (env.number_of_raiders - env.number_of_raiders_dead > 0):
            print("Viewing raiders' line of sight")
            raiderside_los = env.line_of_sight(raider_positions)
            env.render_line_of_sight(raiderside_los)

    # view a single raider's line of sight, only if multiple raiders
    try:
        first_raider_idx = next(i for i, alive in enumerate(env.live_raiders) if alive)
        first_raider_pos = raider_positions[first_raider_idx]
    except StopIteration:
        # if none alive, just pick index 0 (might be dead_cell)
        first_raider_idx = 0
        first_raider_pos = raider_positions[0] if len(raider_positions) > 0 else (0, 0)

    if(raiderside_los is not None):
        indiv = individual_state(raiderside_los, first_raider_pos, environment.SELF)
        env.render_line_of_sight(indiv)

    # Reset if you want to run another episode
    env.reset()
    listener.stop()
