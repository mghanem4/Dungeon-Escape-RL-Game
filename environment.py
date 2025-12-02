import gymnasium as gym
import numpy as np
import pygame
import collections
import yaml
from enum import Enum
from gymnasium import spaces
from collections import deque
from loguru import logger

# Define actions for movement in the grid
ACTIONS = {
    'UP': (-1, 0),
    'DOWN': (1, 0),
    'LEFT': (0, -1),
    'RIGHT': (0, 1),
    'UPLEFT': (-1, -1),
    'UPRIGHT': (-1, 1),
    'DOWNLEFT': (1, -1),
    'DOWNRIGHT': (1, 1),
}

UNSEEN = -1
OPEN = 0
WALL = 1
RAIDER = 2
MONSTER = 3
SELF = 4
EXIT = 5
WEAPON = 6

try:
    with open('rewards.yaml', 'r') as file:
        rewards_structure = yaml.safe_load(file)
except FileNotFoundError:
    logger.error("rewards.yaml file not found")


class RaiderGame(gym.Env):
    _PATROL_SEQUENCE = [
        ACTIONS['RIGHT'], ACTIONS['RIGHT'],
        ACTIONS['DOWN'],  ACTIONS['DOWN'],
        ACTIONS['LEFT'],  ACTIONS['LEFT'],
        ACTIONS['UP'],    ACTIONS['UP'],
    ]
    
    def __init__(self, grid_map, max_timesteps=500, random_start=True, is_using_full_observation=False, rewards_path='rewards.yaml'):
        """
        Initialize the RaiderGame environment.

        Args:
            grid_map (str): Path to the CSV file containing the grid map.
            max_timesteps (int): Maximum number of timesteps per episode.
            random_start (bool): If True, place the raider at a random empty cell at the start of each episode.
        """

        # Initialize the grid, dimensions, max timesteps, and elapsed timesteps
        self.original_grid= np.loadtxt(grid_map, delimiter=",", dtype=int)
        self.grid = np.copy(self.original_grid)
        self.grid_height, self.grid_width = self.grid.shape
        self.channels = 6 # walls, raider, monster, exit, weapon
        self.max_timesteps = max_timesteps
        self.rng = np.random.RandomState(None)

        self.timesteps_elapsed = 0
        
        # we keep separate and redundant counts for the sake of statistics
        self.number_of_raiders_dead = 0
        self.number_of_raiders_exited = 0
        self.number_of_monster_dead = 0
        self.number_of_raiders = 0
        self.number_of_monsters = 0
        self.number_of_exits = 0
        
        # which agents are still alive?
        self.live_raiders = []
        self.live_monsters = []
        
        self.action_space = spaces.Discrete(8)
        self.monsterside_collision_set = [WALL, MONSTER, EXIT]
        self.raiders_collision_set = [WALL, RAIDER, MONSTER]
        
        self.monster_kill_set = [RAIDER]
        
        self.num_cell_types = 8  # Number of cell types (-1, 0, 1, 2, 3, 4, 5, 6)

        # Initialize positions of agents (MONSTER,  RAIDER) (these are tuples of row, column)
        self.monster_positions = [] 
        self.raider_positions = []
        self.exit_positions = []
        self.dead_cell = (-100, -100)
        self.weapon_positions = []
        self.raider_has_weapon = []
        
        self.monster_on_weapon = False

        # Pygame initialization flag
        self.pygame_initialized = False
        self.screen = None
        
        self.is_using_full_observation = is_using_full_observation

        # Find and set the initial positions of agents
        self.reset(random_start)

        # observation space (subject to change)
        if self.is_using_full_observation:
            self.observation_space = self.update_full_observation()
        else:
            self.observation_space = self.update_partial_observation(self.raider_positions)


        try:
            with open(rewards_path, 'r') as file:
                self.rewards_structure = yaml.safe_load(file)
        except FileNotFoundError:
            logger.error("rewards.yaml file not found")

    def random_grid_start(self, cell_type, replace_with):
        """ 
        Place the raider at a random empty cell in the grid.

        Args:
            place_raider (bool): If True, place the raider in the grid. If False, just return the position.

        Used in raider_dql.py
        """
        rng = np.random.default_rng()

        # 1) work on a copy to avoid mutating original until we're sure
        #grid = self.original_grid.copy()
        grid = self.grid.copy()

        # 2) clear any current cell_type: set value cell_type -> replace_with
        grid[grid == cell_type] = replace_with

        # 3) collect all replace_with positions
        other_positions = np.argwhere(grid == replace_with)   # shape (k, 2) of [row, col]

        if other_positions.size == 0:
            raise ValueError(f"No {replace_with} available to place the {cell_type}.")

        # 4) choose one random replace_with cell
        y, x = other_positions[rng.integers(len(other_positions))]

        # 5) place the cell_type at that spot and update stored grid
        grid[y, x] = cell_type
        self.grid = grid

        return grid, int(y), int(x)
    
    def _move_agent(self, position, action, agent_type, agent_id):
        # do nothing if the agent is dead
        if position == self.dead_cell:
            logger.debug(f"No Reward; Agent {agent_type} is dead.")
            return position, self.rewards_structure['rewards']['no_reward']
        
        moveset = self.get_moveset(agent_type)
        killset = self.get_killset(agent_type)
        collisionset = self.get_collisionset(agent_type)
        # If the action is out of bounds of the moveset, return negative reward
        if action >= len(moveset):
            logger.error(f'something went wrong, {action} is not a valid action for {agent_type}') 
            return position, self.rewards_structure['rewards']['invalid_action_penalty']  # Invalid action, negative reward

        # Calculate the new position based on the action taken
        delta = moveset[action]
        new_position = (position[0] + delta[0], position[1] + delta[1])

        # Collision check to ensure the agent stays within grid bounds and avoids walls
        if (0 <= new_position[0] < self.grid_height and 0 <= new_position[1] < self.grid_width):  # disallow collision with same team and walls

            #weapon pickup 
            if(agent_type == RAIDER and self.grid[new_position] == WEAPON): 
                if 0 <= agent_id < len(self.raider_has_weapon):
                    self.raider_has_weapon[0] = True

                if new_position in self.weapon_positions: 
                    self.weapon_positions.remove(new_position)

                self.grid[new_position] = RAIDER
                self.grid[position] = OPEN

                logger.debug("Raider picked up weapon")
                return new_position, rewards_structure['rewards']['weapon_pickup_bonus']
            
            #radier moves into monster
            if (agent_type == RAIDER and self.grid[new_position] == MONSTER): #penalize the RAIDER for moving into an monster
                has_weapon = self.raider_has_weapon[0]

                if has_weapon: 
                    self.live_monsters[0] = False
                    self.monster_positions[0] = self.dead_cell
                    self.number_of_monster_dead += 1

                    self.raider_has_weapon[0] = False
                    self.monster_on_weapon = False

                    self.grid[new_position] = RAIDER
                    self.grid[position] = OPEN

                    logger.debug("Raider killed monster with weapon by moving into it")
                    return new_position, rewards_structure['rewards']['kill_monster_bonus']
                else:
                    #raider dies
                    self.live_raiders[0] = False
                    self.raider_positions[0] = self.dead_cell
                    self.number_of_raiders_dead += 1
                    self.grid[position] = OPEN
                    logger.debug("Raider moved into monster")
                    return self.dead_cell, rewards_structure['rewards']['got_killed_penalty']
            
            if (agent_type == MONSTER and self.grid[new_position] == RAIDER):
                has_weapon = self.raider_has_weapon[0]

                if has_weapon: 
                    self.live_monsters[0] = False
                    self.monster_positions[0] = self.dead_cell
                    self.number_of_monster_dead += 1

                    self.raider_has_weapon[0] = False
                    self.monster_on_weapon = False

                    self.grid[new_position] = RAIDER
                    self.grid[position] = OPEN

                    logger.debug("Monster ran into armed raider and died")
                    return self.dead_cell, rewards_structure['rewards']['kill_monster_bonus']
                else:
                    #raider dies
                    self.live_raiders[0] = False
                    self.raider_positions[0] = self.dead_cell
                    self.number_of_raiders_dead += 1

                    self.grid[new_position] = MONSTER
                    self.grid[position] = OPEN
                    logger.debug("Monster killed raider")
                    return new_position, rewards_structure['rewards']['got_killed_penalty']

            #exit  
            if (agent_type == RAIDER and self.grid[new_position] == EXIT):
                self.number_of_raiders_exited += 1
                self.grid[position] = 0
                logger.debug("Raider reached exit")
                return self.dead_cell, rewards_structure['rewards']['exit_bonus']
            if (agent_type == MONSTER and self.grid[new_position] == EXIT):
                return position, -1
            
            if (self.grid[new_position] not in collisionset):

                if (agent_type == MONSTER): 
                    entering_weapon = (self.grid[new_position] == WEAPON)

                    self.grid[new_position] = MONSTER

                    if self.monster_on_weapon: 
                        self.grid[position] = WEAPON
                    else: 
                        self.grid[position] = OPEN

                    self.monster_on_weapon = entering_weapon

                    return new_position, rewards_structure['rewards']['step_penalty']
            
                self.grid[new_position] = self.grid[position]
                self.grid[position] = 0
                return new_position, self.rewards_structure['rewards']['step_penalty']  #agent gets negative reward either way
        return position, self.rewards_structure['rewards']['bump_penalty']

    def monster_move(self, action, agent_id):
        # Update monster position and get reward for the move
        self.monster_positions[agent_id], reward = self._move_agent(self.monster_positions[agent_id], action, MONSTER, agent_id)
        return reward

    def raider_move(self, action, agent_id):
        # Update RAIDER position and get reward for the move
        self.raider_positions[agent_id], reward = self._move_agent(self.raider_positions[agent_id], action, RAIDER, agent_id)
        return reward


    def step(self, raider_actions, is_paused: bool=False, is_monster_paused: bool=False):
        monster_actions = self._enemies_choose_actions()
        monster_reward = []
        raider_reward = []
        monsterside_vision = self.line_of_sight(self.monster_positions)
        
        truncated = self.timesteps_elapsed >= self.max_timesteps
        terminated = False
        info = {}

        if not (truncated or terminated):

            if is_paused:
                return self.grid, self.observation_space, monsterside_vision, (monster_reward, raider_reward), (self.monster_positions, self.raider_positions), truncated, terminated, info
            
            # Increment the timestep counter
            self.timesteps_elapsed += 1


            # Before moving, record old L1 distances to exit for each raider
            old_exit_dists = []
            for i, pos in enumerate(self.raider_positions):
                if self.live_raiders[i]:
                    d, _ = self.get_exit_distance_and_bearing(pos)
                else:
                    d = 0
                old_exit_dists.append(d)

            # 1) Monsters move first
            if not is_monster_paused:
                for i, monster_action in enumerate(monster_actions):
                    if self.live_monsters[i]:
                        monster_reward.append(self.monster_move(monster_action, i))
                    else:
                        monster_reward.append(0)

            # 2) Raiders move second
            for i, raider_action in enumerate(raider_actions):
                if self.live_raiders[i]:
                    raider_reward.append(self.raider_move(raider_action, i))
                else:
                    raider_reward.append(0)

            # if all raiders dead
            if (self.number_of_raiders_dead == self.number_of_raiders):
                raider_reward   = [x + self.rewards_structure['rewards']['got_killed_penalty'] for x in raider_reward]

            # if all raiders are dead or exited
            if (self.number_of_raiders_dead == self.number_of_raiders) or (self.number_of_raiders_exited == self.number_of_raiders):
                terminated = True
                monster_reward = [x + 10 for x in monster_reward]
            
            # After all moves, compute new distances and give shaping
            new_exit_dists = []
            for i, pos in enumerate(self.raider_positions):
                if self.live_raiders[i]:
                    d, _ = self.get_exit_distance_and_bearing(pos)
                else:
                    d = 0
                new_exit_dists.append(d)

            
            # Now give a potential reward based on how far the raider is to the exit
            # alpha = 0.1
            # for i in range(self.number_of_raiders):
            #     delta = old_exit_dists[i] - new_exit_dists[i]
            #     raider_reward[i] += alpha * float(delta)

        truncated = self.timesteps_elapsed >= self.max_timesteps

        monsterside_vision = self.line_of_sight(self.monster_positions)
        if self.is_using_full_observation:
            self.observation_space = self.update_full_observation()
        else:
            self.observation_space = self.update_partial_observation(self.raider_positions)

        return self.grid, self.observation_space, monsterside_vision, (monster_reward, raider_reward), (self.monster_positions, self.raider_positions), truncated, terminated, info

    def _ray_clear(self, start, delta, target_values, max_range=None):
        (y, x) = start
        steps = 0
        while True:
            y += delta[0]
            x += delta[1]
            steps += 1
            # return none if out of range, out of bounds, or hit a wall
            if max_range is not None and steps > max_range:
                return None
            if not (0 <= y < self.grid_height and 0 <= x < self.grid_width):
                return None
            if self.grid[y, x] == WALL:
                return None
            val = self.grid[y, x]
            if val in target_values:
                return ((y, x), val)

    def _los_targets_from(self, position, target_values=(RAIDER,), max_range=None):
        visible = []
        # 8-direction raycast (same directions as ACTIONS)
        directions = [ACTIONS['UP'], ACTIONS['DOWN'], ACTIONS['LEFT'], ACTIONS['RIGHT'], 
                      ACTIONS['UPLEFT'], ACTIONS['UPRIGHT'], ACTIONS['DOWNLEFT'], ACTIONS['DOWNRIGHT']]
        for delta in directions:
            hit = self._ray_clear(position, delta, target_values, max_range=max_range)
            if hit is not None:
                visible.append(hit)
        return visible
    
    def _valid_move(self, from_pos, delta, agent_type):
        """
        Check if moving from from_pos by delta is legal for agent_type (collision + bounds).
        """
        if from_pos == self.dead_cell:
            return False, from_pos
        ny = from_pos[0] + delta[0]
        nx = from_pos[1] + delta[1]
        if not (0 <= ny < self.grid_height and 0 <= nx < self.grid_width):
            return False, from_pos
        collisionset = self.get_collisionset(agent_type)
        if self.grid[ny, nx] in collisionset:
            return False, from_pos
        return True, (ny, nx)

    def _step_towards(self, src, dst, moveset, agent_type):
        if src == self.dead_cell:
            return (0,0), src
        best_delta = (0,0)
        best_pos = src
        best_dist = abs(dst[0] - src[0]) + abs(dst[1] - src[1])

        # simulate all moves, pick move that minimizes distance to target
        for d in moveset:
            ok, np = self._valid_move(src, d, agent_type)
            if not ok:
                continue
            dist = abs(dst[0] - np[0]) + abs(dst[1] - np[1])
            if dist < best_dist:
                best_dist = dist
                best_delta = d
                best_pos = np
        return best_delta, best_pos

    def _enemies_choose_actions(self):
        actions = []
        enemy_moveset = list(ACTIONS.values())

        for idx, pos in enumerate(self.monster_positions):
            if pos == self.dead_cell or not self.live_monsters[idx]:
                actions.append(-1)
                continue
            
            action_idx = self._choose_hunt_action(idx, pos)
            actions.append(action_idx)
            self._last_action[idx] = action_idx

        return actions
    
    def line_of_sight(self, agent_positions, max_range=None):
        # full grid set to unseen
        view = np.full(self.grid.shape, UNSEEN, dtype=self.grid.dtype)

        # cast rays from any position
        def cast_from(start):
            sy, sx = start
            # reveal the cell the agent stands on
            if 0 <= sy < self.grid_height and 0 <= sx < self.grid_width:
                view[sy, sx] = self.grid[sy, sx]
            directions = [(-1, 0),(1, 0),(0, -1),(0, 1),(-1, -1),(-1, 1),(1, -1),(1, 1)]
            # cast rays in all 8 directions
            for dy, dx in directions:
                steps = 0
                y, x = sy, sx
                while True:
                    y += dy; x += dx; steps += 1
                    if max_range is not None and steps > max_range:
                        break
                    if not (0 <= y < self.grid_height and 0 <= x < self.grid_width):
                        break
                    # reveal this cell
                    view[y, x] = self.grid[y, x]
                    # walls block further sight along this ray
                    if self.grid[y, x] == WALL or self.grid[y, x] == MONSTER: #fix bug here for line of sight - it only ends on a wall.
                        break

        # for each agent position, cast rays
        for pos in agent_positions:
            if pos == self.dead_cell:
                continue
            cast_from(pos)

        return view

    
    def get_killset(self, agent_type):
        if agent_type == MONSTER:
            return self.monster_kill_set
        else:
            return []
        
    def get_collisionset(self, agent_type):
        if agent_type == MONSTER:
            return self.monsterside_collision_set
        else:
            return self.raiders_collision_set

    def get_moveset(self, agent_type):
        # MONSTER has full moveset
        if agent_type == MONSTER:
            return list(ACTIONS.values())
        # RAIDER has full moveset
        elif agent_type == RAIDER:
            return list(ACTIONS.values())
        else:
            logger.error(f"Don't have moveset for agent type {agent_type}")
            return None

    def reset(self, random_start=True):
        """
        Reset the environment to its initial state and return the initial observation.

        Args:
            random_start (bool): If True, place the raider at a random empty cell at the start of the episode.

        Returns:
            np.ndarray: The initial observation of the environment.
        """

        # Reset the environment to its initial state
        self.timesteps_elapsed = 0
        
        self.number_of_raiders_dead = 0
        self.number_of_monster_dead = 0
        self.number_of_raiders_exited = 0
        
        self.number_of_monsters = 0
        self.number_of_raiders = 0
        self.number_of_exits = 0
        
        self.monster_positions = []
        self.raider_positions = []
        self.exit_positions = []
        self.weapon_positions = []

        self.monster_on_weapon = False
        
        self.grid = np.copy(self.original_grid)
        if random_start:
            self.random_grid_start(RAIDER, OPEN)
            self.random_grid_start(MONSTER, OPEN)
            self.random_grid_start(WEAPON, OPEN)
            # self.random_grid_start(EXIT, WALL)
        # Loop through the grid to find initial positions of agents
        for i in range(self.grid_height):
            for j in range(self.grid_width):
                if self.grid[i, j] == RAIDER:
                    self.raider_positions.append((i, j))  # RAIDER position
                    self.number_of_raiders += 1
                elif self.grid[i, j] == MONSTER:
                    self.monster_positions.append((i, j))  # monster position
                    self.number_of_monsters += 1
                elif self.grid[i, j] == EXIT:
                    self.exit_positions.append((i, j)) # Exit position
                    self.number_of_exits += 1
                elif self.grid[i,j] == WEAPON:
                    self.weapon_positions.append((i, j))

        self.live_raiders = [True] * self.number_of_raiders
        self.live_monsters = [True] * self.number_of_monsters
        self.raider_has_weapon = [False] * self.number_of_raiders

        self._patrol_idx = [0] * self.number_of_monsters
        self._last_seen_raider = [None] * self.number_of_monsters
        self._last_action = [None] * self.number_of_monsters   # optional, for inertia in tie-breaks
        # --- Build the initial observation (vector) ---
        # Use your observation builder. Typically we observe from the first raider.
        # It must return a 1D np.ndarray with fixed length every time.
        if self.is_using_full_observation:
            obs = self.update_full_observation()
        else:
            obs = self.update_partial_observation(self.raider_positions)
        return obs
            

    def render(self, grid, cell_size=20, overlays={}):
        # Render the current state of the grid using Pygame
        if not self.pygame_initialized:
            # Initialize Pygame if not already initialized
            pygame.init()
            self.screen = pygame.display.set_mode((self.grid_width * cell_size, self.grid_height * (cell_size + 3)))  # Extra space for overlays
            pygame.display.set_caption('RAIDER Game')
            self.pygame_initialized = True

        # Clear the screen
        self.screen.fill((0, 0, 0))

        # Draw the grid
        for i in range(self.grid_height):
            for j in range(self.grid_width):
                # Determine the color for each cell
                if grid[i,j] == RAIDER:
                    color = (0, 255, 0)  # Raider - Green
                elif grid[i,j] == MONSTER:
                    color = (255, 0, 0)  # Monster - Red
                elif grid[i, j] == WALL:
                    color = (0, 0, 0)  # Wall - Gray
                elif grid[i, j] == SELF:
                    color = (255, 255, 0)
                elif grid[i, j] == UNSEEN:
                    color = (150, 150, 150)  # Empty space - Light gray
                elif grid[i, j] == EXIT:
                    color = (0, 0, 255)  # Exit - Blue
                elif grid[i,j] == WEAPON: 
                    color = (128, 0, 128) # Weapon - Purple
                else:
                    color = (255, 255, 255)

                # Draw the cell
                pygame.draw.rect(self.screen, color, pygame.Rect(j * cell_size, i * cell_size, cell_size, cell_size))
                pygame.draw.rect(self.screen, (0, 0, 0), pygame.Rect(j * cell_size, i * cell_size, cell_size, cell_size), 1)  # Draw borders

        # Overlay rendering
        font = pygame.font.SysFont(None, 18)
        for overlay in overlays.values():
            text = font.render(overlay.label, True, (255, 255, 255))
            self.screen.blit(text, (overlay.x() + 10, self.grid_height * cell_size))


        # Update the display
        pygame.display.flip()
        
    def render_line_of_sight(self, agent_view, cell_size=20):
        pygame.init()
        los_screen = pygame.display.set_mode((self.grid_width * cell_size, self.grid_height * cell_size))
        pygame.display.set_caption('RAIDER Game with Line of Sight')

        running = True
        while running:
            # Event handling
            for event in pygame.event.get():
                if event.type == pygame.QUIT:  # Handle window close event
                    running = False

            # Clear the screen
            los_screen.fill((0, 0, 0))

            # Render the grid with line of sight differentiation
            for i in range(self.grid_height):
                for j in range(self.grid_width):
                    # Determine the color for each cell
                    if agent_view[i, j] == RAIDER:
                        color = (0, 255, 0)  # RAIDER - Green
                    elif agent_view[i, j] == MONSTER:
                        color = (255, 0, 0)  # monster - Red
                    elif agent_view[i, j] == WALL:
                        color = (0, 0, 0)  # Wall - Gray
                    elif agent_view[i, j] == SELF:
                        color = (255, 255, 0)  # Self - Yellow
                    elif agent_view[i, j] == OPEN:
                        color = (255, 255, 255)  # Empty space - Light gray
                    elif agent_view[i, j] == EXIT:
                        color = (0, 0, 255)  # Exit - Blue
                    else:
                        color = (150, 150, 150)  # Unseen tile - Dark gray

                    # Draw the cell with borders
                    pygame.draw.rect(los_screen, color, pygame.Rect(j * cell_size, i * cell_size, cell_size, cell_size))
                    pygame.draw.rect(los_screen, (0, 0, 0), pygame.Rect(j * cell_size, i * cell_size, cell_size, cell_size), 1)  # Draw borders

            # Update the display
            pygame.display.flip()

        pygame.quit()
    
    def update_partial_observation(self, agent_positions, max_range=None):
        # full grid set to unseen
        view = np.full(self.grid.shape, UNSEEN, dtype=self.grid.dtype)

        directions = [(-1, 0),(-1, 1),(0, 1),(1, 1),(1, 0),(1, -1),(0, -1),(-1, -1)]
        
        result = []
        added_any = False
        # cast rays from any position
        def cast_from(start):
            sy, sx = start
            # reveal the cell the agent stands on
            if 0 <= sy < self.grid_height and 0 <= sx < self.grid_width:
                view[sy, sx] = self.grid[sy, sx]
            #directions = [(-1, 0),(1, 0),(0, -1),(0, 1),(-1, -1),(-1, 1),(1, -1),(1, 1)]

            distances8, types8 = [], [] 

            
            # cast rays in all 8 directions
            for dy, dx in directions:
                steps = 0
                y, x = sy, sx
                obj_type = WALL

                while True:
                    #y += dy; x += dx; steps += 1
                    y += dy
                    x += dx

                    if not (0 <= y < self.grid_height and 0 <= x < self.grid_width):
                        break
                    
                    cell = self.grid[y, x]

                    # reveal this cell
                    view[y, x] = cell
                    if max_range is not None and steps > max_range:
                        obj_type = WALL
                        break


                    if cell == OPEN: 
                        steps += 1
                        continue

                    # walls block further sight along this ray
                    if cell == WALL: 
                        # print(steps, "WALL")
                        obj_type =  WALL
                    elif cell == MONSTER:
                        # print(steps, "MONSTER")
                        obj_type =  MONSTER
                    elif cell == EXIT:
                        # print(steps, "EXIT") 
                        obj_type =  EXIT
                    else:
                        obj_type = WALL
                    break

                distances8.append(steps)
                types8.append(obj_type)
            distances8 = np.array(distances8, dtype=np.float32)
            max_distance =  max(1, np.max(distances8))
            distances8 = distances8 / max_distance
            types8 = np.array(types8)
            
            result.append(np.hstack((distances8, types8)))
                        
        # for each agent position, cast rays
        for pos in agent_positions:
            if pos == self.dead_cell:
                continue
            cast_from(pos)
            added_any = True

        if not added_any:
            result.append(np.zeros(16, dtype=np.float32))

        L1_monster, bearing_monster = self.get_monster_distance_and_bearing(self.raider_positions[0])
        L1_exit, bearing_exit = self.get_exit_distance_and_bearing(self.raider_positions[0])

        monster_signal = np.array((L1_monster, bearing_monster))
        exit_signal = np.array((L1_exit, bearing_exit))
        result.append(np.hstack((monster_signal, exit_signal)))
        result = np.hstack((result)).astype(np.float32)

        # result = np.array(result)
        # print(result)
        # print(type (result))
        # print(f"result.shape: {result.shape}")
        
        return result
    
    def get_L1_and_bearing(self, start, end):
        y1, x1 = start
        y2, x2 = end

        dy = y2-y1
        dx = x2-x1

        L1_distance = abs(dy) + abs(dx) 

        bearing = ((np.degrees(np.arctan2(dx, -dy)) + 360) % 360) / 360

        return L1_distance, bearing
    
    def get_monster_distance_and_bearing(self, monster_pos):
        if not self.monster_positions:
            return 0, 0
        return self.get_L1_and_bearing(monster_pos, self.monster_positions[0])
    
    def get_exit_distance_and_bearing(self, exit_pos):
        if not self.exit_positions:
            return 0, 0
        return self.get_L1_and_bearing(exit_pos, self.exit_positions[0])
         
    def _shortest_distance(self, start, goal, agent_type):
        """BFS shortest path length from start->goal using legal moves for agent_type.
        Returns an int distance, or None if unreachable."""
        if start == self.dead_cell or goal is None or goal == self.dead_cell:
            return None
        sy, sx = start; gy, gx = goal
        if not (0 <= gy < self.grid_height and 0 <= gx < self.grid_width):
            return None

        H, W = self.grid_height, self.grid_width
        visited = np.zeros((H, W), dtype=bool)
        q = deque()
        q.append((sy, sx, 0))
        visited[sy, sx] = True

        moveset = self.get_moveset(agent_type)
        collisionset = self.get_collisionset(agent_type)

        while q:
            y, x, d = q.popleft()
            if (y, x) == (gy, gx):
                return d
            for dy, dx in moveset:
                ny, nx = y + dy, x + dx
                if 0 <= ny < H and 0 <= nx < W and not visited[ny, nx]:
                    if self.grid[ny, nx] not in collisionset:
                        visited[ny, nx] = True
                        q.append((ny, nx, d + 1))
        return None
    
    def _nearest_live_raider_pos(self):
        """Return the current position of the nearest *live* raider by Manhattan distance.
        If none, return None."""
        best = None
        best_d = None
        for i, pos in enumerate(self.raider_positions):
            if pos == self.dead_cell:
                continue
            if i < len(self.live_raiders) and not self.live_raiders[i]:
                continue
            d = 0  # prefer actual nearest by Manhattan as a quick pre-filter
            # (Manhattan here is just to break ties earlier; BFS decides the move)
            # If you want, set d = abs(pos[0]-my) + abs(pos[1]-mx) later per monster.
            if best is None or d < best_d:
                best = pos
                best_d = d
        return best

    def _choose_hunt_action(self, m_idx, m_pos):
        """Choose a deterministic action index that greedily follows a BFS shortest path
        toward the *current* nearest raider position. Falls back to a deterministic
        valid move if no path exists."""
        enemy_moveset = list(ACTIONS.values())
        target = self._nearest_live_raider_pos()
        if target is None:
            # No live raiders? Stand still (or first valid move).
            for di, d in enumerate(enemy_moveset):
                ok, _ = self._valid_move(m_pos, d, MONSTER)
                if ok:
                    return di
            return -1

        # Evaluate each *valid* neighbor move; pick the one with smallest BFS distance to target.
        best_di = -1
        best_dist = None
        for di, d in enumerate(enemy_moveset):
            ok, np = self._valid_move(m_pos, d, MONSTER)
            if not ok:
                continue
            dist = self._shortest_distance(np, target, MONSTER)
            if dist is None:
                continue

            better = False
            if best_dist is None or dist < best_dist:
                better = True
            elif dist == best_dist:
                # optional inertia: prefer continuing the last direction if tied
                if self._last_action[m_idx] is not None and enemy_moveset[self._last_action[m_idx]] == d:
                    better = True

            if better:
                best_dist = dist
                best_di = di

        if best_di != -1:
            return best_di

        # If every neighbor leads nowhere (boxed by walls/exits/monsters), choose first valid move deterministically.
        for di, d in enumerate(enemy_moveset):
            ok, _ = self._valid_move(m_pos, d, MONSTER)
            if ok:
                return di
        return -1

    def update_full_observation(self):
        H, W, C = self.grid_height, self.grid_width, self.channels
        obs = np.zeros((H, W, C), dtype=np.uint8)

        # walls
        obs[..., 0] = (self.grid == WALL).astype(np.uint8)

        # raider (first live one if any)
        if len(self.raider_positions) > 0 and self.raider_positions[0] != self.dead_cell:
            ry, rx = self.raider_positions[0]
            if 0 <= ry < H and 0 <= rx < W:
                obs[ry, rx, 1] = 1

        # monster (first live one if any)
        if len(self.monster_positions) > 0 and self.monster_positions[0] != self.dead_cell:
            my, mx = self.monster_positions[0]
            if 0 <= my < H and 0 <= mx < W:
                obs[my, mx, 2] = 1

        # exit (first one if any)
        if len(self.exit_positions) > 0:
            ey, ex = self.exit_positions[0]
            if 0 <= ey < H and 0 <= ex < W:
                obs[ey, ex, 3] = 1

        # weapon on the floor
        obs[..., 4] = (self.grid == WEAPON).astype(np.uint8)

        # has-weapon flag: broadcast the raider's weapon status everywhere
        has_weapon_flag = 0
        if self.number_of_raiders > 0 and len(self.raider_has_weapon) > 0:
            has_weapon_flag = int(self.raider_has_weapon[0])
        obs[..., 5] = has_weapon_flag

        return obs
   
