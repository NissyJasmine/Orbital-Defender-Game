import math
import random
import numpy as np
# from stable_baselines3 import PPO, DQN # Example DRL library imports
# from stable_baselines3.common.env_util import make_vec_env
# from stable_baselines3.common.env_checker import check_env
# import gym # For creating a custom Gym environment

# --- Game Constants (mirroring frontend for consistency) ---
WIDTH, HEIGHT = 1000, 700
PLANET_RADIUS = 50
SATELLITE_RADIUS = 10
ASTEROID_RADIUS = 15
MAX_FUEL = 1000

class Satellite:
    def __init__(self, x, y, vx, vy):
        self.x, self.y = x, y
        self.vx, self.vy = vx, vy
        self.fuel = MAX_FUEL
        self.shield_active = False
        self.shield_timer = 0
        self.score = 0
        self.is_alive = True # For episode termination

    def apply_thrust(self, thrust_x, thrust_y, dt):
        # Apply a simple force based on thrust
        # thrust_x, thrust_y are expected to be in [-1, 1] range
        force_magnitude = 0.5 # How strong the thrusters are
        self.vx += thrust_x * force_magnitude * dt
        self.vy += thrust_y * force_magnitude * dt
        self.fuel = max(0, self.fuel - (abs(thrust_x) + abs(thrust_y)) * 0.05) # Fuel consumption

    def apply_gravity(self, planet_center_x, planet_center_y, dt):
        dx_planet = planet_center_x - self.x
        dy_planet = planet_center_y - self.y
        dist_to_planet_sq = dx_planet**2 + dy_planet**2
        if dist_to_planet_sq > 100:
            grav_force_magnitude = 5000 / dist_to_planet_sq
            grav_fx = grav_force_magnitude * (dx_planet / math.sqrt(dist_to_planet_sq))
            grav_fy = grav_force_magnitude * (dy_planet / math.sqrt(dist_to_planet_sq))
            self.vx += grav_fx * dt * 0.01
            self.vy += grav_fy * dt * 0.01

    def update_position(self, dt):
        self.x += self.vx * dt
        self.y += self.vy * dt

    def activate_shield(self, duration_frames):
        if not self.shield_active and self.fuel >= 50: # Cost to activate shield
            self.shield_active = True
            self.shield_timer = duration_frames
            self.fuel -= 50

    def update_shield(self):
        if self.shield_active:
            self.shield_timer -= 1
            if self.shield_timer <= 0:
                self.shield_active = False

class Asteroid:
    def __init__(self, start_pos, target_pos):
        self.x, self.y = start_pos
        self.radius = ASTEROID_RADIUS
        self.target_x, self.target_y = target_pos
        self.speed = random.uniform(1.0, 2.5) # Asteroid speed

        dx = self.target_x - self.x
        dy = self.target_y - self.y
        dist = math.hypot(dx, dy)
        if dist == 0:
            self.vx, self.vy = 0, 0
        else:
            self.vx = (dx / dist) * self.speed
            self.vy = (dy / dist) * self.speed
        self.active = True

    def update(self, dt):
        self.x += self.vx * dt
        self.y += self.vy * dt

# --- Game Environment Class for DRL (Simplified) ---
# In a real DRL setup, this would inherit from gym.Env
class OrbitalDefenderEnv:
    def __init__(self, solar_flare_prob=0.1, solar_flare_noise_scale=0.1):
        self.satellite = None
        self.asteroids = []
        self.planet_center_x = WIDTH // 2
        self.planet_center_y = HEIGHT // 2
        self.dt = 1/60.0 # Time step (corresponds to FPS)

        self.asteroid_spawn_timer = 0
        self.asteroid_spawn_interval = 90
        self.solar_flare_timer = 0
        self.solar_flare_interval = 300
        self.solar_flare_active = False
        self.solar_flare_duration = 60
        self.solar_flare_prob = solar_flare_prob # Probability of a solar flare in a given step
        self.solar_flare_noise_scale = solar_flare_noise_scale # How much noise solar flares add

        # DRL action space (simplified)
        # Discrete: 0=No Op, 1=Fire Laser, 2=Activate Shield
        # Continuous: [Thrust_X, Thrust_Y]
        self.action_space_discrete_n = 3
        self.action_space_continuous_n = 2 # X and Y thrust

        # DRL observation space (simplified)
        # This needs to match `get_state` from frontend exactly for consistent observation
        self.observation_space_size = 9 # x,y,vx,vy,fuel,shield_active,nearest_dist,nearest_dx,nearest_dy,solar_flare_indicator

        # Example observation space definition if using Gym:
        # self.observation_space = gym.spaces.Box(low=-np.inf, high=np.inf, shape=(self.observation_space_size,), dtype=np.float32)
        # self.action_space = gym.spaces.Dict({
        #     "discrete": gym.spaces.Discrete(self.action_space_discrete_n),
        #     "continuous": gym.spaces.Box(low=-1.0, high=1.0, shape=(self.action_space_continuous_n,), dtype=np.float32)
        # })


    def reset(self):
        self.satellite = Satellite(WIDTH // 2 + 150, HEIGHT // 2, 0, 1.5)
        self.asteroids = []
        self.asteroid_spawn_timer = 0
        self.asteroid_spawn_interval = 90
        self.solar_flare_timer = 0
        self.solar_flare_active = False
        self.solar_flare_duration = 60
        return self._get_observation()

    def _get_observation(self, apply_adversarial_noise=False):
        # This should mirror the `get_state` function in the frontend
        state = [
            self.satellite.x / WIDTH,
            self.satellite.y / HEIGHT,
            self.satellite.vx,
            self.satellite.vy,
            self.satellite.fuel / MAX_FUEL,
            1 if self.satellite.shield_active else 0
        ]

        nearest_dist = float('inf')
        nearest_dx, nearest_dy = 0, 0
        active_asteroids = [a for a in self.asteroids if a.active]
        if active_asteroids:
            for ast in active_asteroids:
                dist = math.hypot(ast.x - self.satellite.x, ast.y - self.satellite.y)
                if dist < nearest_dist:
                    nearest_dist = dist
                    nearest_dx = ast.x - self.satellite.x
                    nearest_dy = ast.y - self.satellite.y

        state.extend([nearest_dist / max(WIDTH, HEIGHT), nearest_dx / WIDTH, nearest_dy / HEIGHT])

        # Simulate solar flare noise on the observed state if `apply_adversarial_noise` is True
        # In actual OADRL, the adversarial network would generate these perturbations
        solar_flare_indicator = 0
        if self.solar_flare_active:
            solar_flare_indicator = 1
            if apply_adversarial_noise:
                # Apply small noise to key observations
                state[0] += random.uniform(-self.solar_flare_noise_scale, self.solar_flare_noise_scale) # x
                state[1] += random.uniform(-self.solar_flare_noise_scale, self.solar_flare_noise_scale) # y
                state[6] += random.uniform(-self.solar_flare_noise_scale, self.solar_flare_noise_scale) # nearest_dist
                state[7] += random.uniform(-self.solar_flare_noise_scale, self.solar_flare_noise_scale) # nearest_dx
                state[8] += random.uniform(-self.solar_flare_noise_scale, self.solar_flare_noise_scale) # nearest_dy
                # Clamp values to reasonable ranges if needed
                state[0] = np.clip(state[0], 0, 1)
                state[1] = np.clip(state[1], 0, 1)
                state[6] = np.clip(state[6], 0, 1)


        state.append(solar_flare_indicator) # Add the solar flare indicator to the state

        return np.array(state, dtype=np.float32)

    def step(self, discrete_action, continuous_action_xy):
        reward = 0
        done = False

        # --- Apply Discrete Actions ---
        if discrete_action == 1: # Fire Laser
            # Find closest asteroid to "hit"
            closest_asteroid = None
            min_dist = float('inf')
            for ast in [a for a in self.asteroids if a.active]:
                dist = math.hypot(ast.x - self.satellite.x, ast.y - self.satellite.y)
                if dist < min_dist:
                    min_dist = dist
                    closest_asteroid = ast
            if closest_asteroid and min_dist < 200: # Asteroid must be somewhat close to be hit
                closest_asteroid.active = False
                self.satellite.score += 10
                reward += 10
            else:
                reward -= 1 # Penalty for wasting shot

        elif discrete_action == 2: # Activate Shield
            if not self.satellite.shield_active and self.satellite.fuel >= 50:
                self.satellite.activate_shield(120) # 2 seconds
                reward -= 1 # Cost for shield
            else:
                reward -= 0.5 # Penalty for trying to activate shield when not possible/needed

        # --- Apply Continuous Actions (Thrust) ---
        thrust_x, thrust_y = continuous_action_xy
        thrust_x = np.clip(thrust_x, -1.0, 1.0) # Ensure in range
        thrust_y = np.clip(thrust_y, -1.0, 1.0) # Ensure in range
        self.satellite.apply_thrust(thrust_x, thrust_y, self.dt)
        if self.satellite.fuel <= 0:
            reward -= 5
            # done = True # Could end game on no fuel

        # --- Game Logic Updates ---
        self.satellite.apply_gravity(self.planet_center_x, self.planet_center_y, self.dt)
        self.satellite.update_position(self.dt)
        self.satellite.update_shield()

        # Asteroid Spawning
        self.asteroid_spawn_timer += 1
        if self.asteroid_spawn_timer >= self.asteroid_spawn_interval:
            spawn_pos = self._get_random_spawn_pos()
            self.asteroids.append(Asteroid(spawn_pos, (self.planet_center_x, self.planet_center_y)))
            self.asteroid_spawn_timer = 0
            self.asteroid_spawn_interval = max(30, self.asteroid_spawn_interval - 1)

        # Solar Flare (Adversarial Simulation Trigger)
        self.solar_flare_timer += 1
        if self.solar_flare_timer >= self.solar_flare_interval:
            self.solar_flare_active = True
            self.solar_flare_timer = 0
        if self.solar_flare_active:
            self.solar_flare_duration -= 1
            if self.solar_flare_duration <= 0:
                self.solar_flare_active = False
                self.solar_flare_duration = 60
                self.solar_flare_interval = random.randint(200, 400)


        # Update Asteroids
        for asteroid in self.asteroids:
            asteroid.update(self.dt)

        # Collision Detection: Asteroid-Planet
        for asteroid in [a for a in self.asteroids if a.active]:
            dist_to_planet = math.hypot(asteroid.x - self.planet_center_x, asteroid.y - self.planet_center_y)
            if dist_to_planet < PLANET_RADIUS + asteroid.radius:
                asteroid.active = False
                self.satellite.score -= 5
                reward -= 5 # Penalty for hitting planet

        # Collision Detection: Asteroid-Satellite
        for asteroid in [a for a in self.asteroids if a.active]:
            dist_to_satellite = math.hypot(asteroid.x - self.satellite.x, asteroid.y - self.satellite.y)
            if dist_to_satellite < SATELLITE_RADIUS + asteroid.radius:
                if self.satellite.shield_active:
                    asteroid.active = False
                    self.satellite.shield_active = False # Shield deactivates
                    reward += 2 # Reward for successful shield use
                else:
                    self.satellite.is_alive = False
                    done = True
                    reward -= 100 # Huge penalty for game over

        # Orbital Stability Reward
        # Reward for staying within a reasonable orbital band around the planet
        dist_from_planet = math.hypot(self.satellite.x - self.planet_center_x, self.satellite.y - self.planet_center_y)
        if 100 < dist_from_planet < 300: # Ideal orbital band
            reward += 0.1
        else:
            reward -= 0.2 # Penalty for drifting too far or too close

        # Remove inactive asteroids and asteroids off-screen
        self.asteroids = [a for a in self.asteroids if a.active and
                          -100 < a.x < WIDTH + 100 and
                          -100 < a.y < HEIGHT + 100]

        # Episode termination conditions
        if not self.satellite.is_alive or self.satellite.fuel <= 0:
            done = True

        # Get observation for the next step (potentially with adversarial noise)
        # This is where the DRL agent would get its input state.
        # For OADRL, this observation might be perturbed by the adversarial component
        # during the training process, not during actual gameplay simulation normally.
        # Here we simulate for demonstration.
        observation = self._get_observation(apply_adversarial_noise=self.solar_flare_active)

        return observation, reward, done, {} # Info dict typically empty for basic envs

    def _get_random_spawn_pos(self):
        side = random.choice(['top', 'bottom', 'left', 'right'])
        if side == 'top': return random.randint(0, WIDTH), 0
        if side == 'bottom': return random.randint(0, WIDTH), HEIGHT
        if side == 'left': return 0, random.randint(0, HEIGHT)
        if side == 'right': return WIDTH, random.randint(0, HEIGHT)

# --- DRL Agent Placeholder (Conceptual) ---
class OrbitalDefenderAgent:
    def __init__(self, observation_space_size, discrete_action_n, continuous_action_n):
        # In a real OADRL setup, you'd define your actor, critic, and adversary networks here.
        # You'd use frameworks like PyTorch or TensorFlow.

        print("OrbitalDefenderAgent initialized (DRL placeholder).")
        print(f"Observation Space Size: {observation_space_size}")
        print(f"Discrete Actions: {discrete_action_n}")
        print(f"Continuous Actions: {continuous_action_n}")

        # Example: Simple random policy for demonstration
        self.discrete_action_n = discrete_action_n
        self.continuous_action_n = continuous_action_n

        # --- OADRL Specifics (Conceptual) ---
        # Actor Network (for continuous actions like thrust)
        # Critic Network (for evaluating states/actions)
        # Adversary Network (for generating state perturbations)
        # The 'orthogonal' regularization would be applied in the loss functions
        # during the training process.

    def choose_actions(self, observation):
        # This method would contain the logic for the DRL agent to select actions
        # based on the given observation.
        # In a trained agent, this would involve running the observation through
        # your neural network policies.

        # For this placeholder, we'll return random actions
        discrete_action = random.randint(0, self.discrete_action_n - 1) # 0=No Op, 1=Fire, 2=Shield
        continuous_action = [random.uniform(-1, 1) for _ in range(self.continuous_action_n)]

        return discrete_action, continuous_action

    def train(self, env, num_episodes=1000):
        # This is where the core OADRL training loop would reside.
        # It's a complex process involving:
        # 1. Collecting experiences (state, action, reward, next_state, done)
        # 2. Training the actor network to output continuous actions
        # 3. Training the critic network to estimate Q-values/V-values
        # 4. Training the adversary network to generate "smart" perturbations to states
        # 5. Applying the orthogonal regularization to the actor/critic loss
        # 6. Iterative updates and policy optimization (e.g., PPO, SAC algorithms)

        print(f"Starting DRL training for {num_episodes} episodes (conceptual)...")
        for episode in range(num_episodes):
            observation = env.reset()
            done = False
            total_reward = 0
            steps = 0

            while not done:
                # In a real OADRL training, the adversary would generate perturbations
                # here to create an 'adversarial observation' for the agent.
                # For this placeholder, we'll just use the regular observation from the environment.

                discrete_action, continuous_action = self.choose_actions(observation)

                # Step the environment
                next_observation, reward, done, _ = env.step(discrete_action, continuous_action)

                # Here you would typically store the experience (s, a, r, s', done)
                # in a replay buffer or trajectory for batch updates.
                # Then perform policy and value network updates, including OADRL loss.

                observation = next_observation
                total_reward += reward
                steps += 1

            print(f"Episode {episode + 1}: Total Reward = {total_reward}, Steps = {steps}, Score = {env.satellite.score}")
            # Save model checkpoint periodically if needed

        print("DRL Training finished (conceptual).")

# --- Main execution for the backend (for DRL training simulation) ---
if __name__ == "__main__":
    env = OrbitalDefenderEnv()
    # Check if the environment is compatible with Gym interface (if implemented)
    # check_env(env) # Uncomment if you make OrbitalDefenderEnv inherit from gym.Env

    agent = OrbitalDefenderAgent(env.observation_space_size,
                                 env.action_space_discrete_n,
                                 env.action_space_continuous_n)

    # --- Simulated Training ---
    print("\n--- Starting Simulated DRL Training ---")
    agent.train(env, num_episodes=100) # Run for a few episodes conceptually
    print("--- Simulated DRL Training Complete ---\n")

    # --- Simulated Play with Trained Agent (Conceptual) ---
    print("--- Starting Simulated Gameplay with Trained Agent ---")
    observation = env.reset()
    done = False
    game_score = 0
    while not done:
        # In a real deployment, the agent would use its trained policy
        # to pick actions. No adversarial noise applied during play.
        discrete_action, continuous_action = agent.choose_actions(observation) # Agent makes decisions

        observation, reward, done, _ = env.step(discrete_action, continuous_action)
        game_score += reward
        # In a real setup, you'd send `observation` and `satellite.score` to the frontend

        if done:
            print(f"Simulated Game Over! Final Score: {env.satellite.score}")
            break