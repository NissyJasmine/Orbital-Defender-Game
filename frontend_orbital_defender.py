import pygame
import math
import random

# --- Game Constants ---
WIDTH, HEIGHT = 1000, 700
PLANET_RADIUS = 50
SATELLITE_RADIUS = 10
ASTEROID_RADIUS = 15
LASER_WIDTH = 5
LASER_HEIGHT = 20
SHIELD_RADIUS_OFFSET = 15 # How far shield extends beyond satellite
FPS = 60

# Colors
WHITE = (255, 255, 255)
BLUE = (0, 0, 255)
RED = (255, 0, 0)
GREEN = (0, 255, 0)
YELLOW = (255, 255, 0)
ORANGE = (255, 165, 0)
BLACK = (0, 0, 0)
GRAY = (100, 100, 100)

class Satellite:
    def __init__(self):
        self.x, self.y = WIDTH // 2 + 150, HEIGHT // 2 # Initial position
        self.vx, self.vy = 0, 1.5 # Initial velocity for orbit
        self.radius = SATELLITE_RADIUS
        self.shield_active = False
        self.shield_timer = 0
        self.score = 0
        self.fuel = 1000 # For continuous actions

    def update_position(self, dt):
        self.x += self.vx * dt
        self.y += self.vy * dt

    def apply_force(self, fx, fy, dt):
        # Very simple physics: just adds force to velocity
        self.vx += fx * dt * 0.01 # Smaller multiplier for subtle control
        self.vy += fy * dt * 0.01
        self.fuel = max(0, self.fuel - (abs(fx) + abs(fy)) * 0.01) # Consume fuel

    def draw(self, screen):
        pygame.draw.circle(screen, BLUE, (int(self.x), int(self.y)), self.radius)
        if self.shield_active:
            pygame.draw.circle(screen, YELLOW, (int(self.x), int(self.y)), self.radius + SHIELD_RADIUS_OFFSET, 2)

class Asteroid:
    def __init__(self, start_pos, target_pos):
        self.x, self.y = start_pos
        self.radius = ASTEROID_RADIUS
        self.target_x, self.target_y = target_pos
        self.speed = random.uniform(1.0, 2.5) # Asteroid speed

        # Calculate direction vector
        dx = self.target_x - self.x
        dy = self.target_y - self.y
        dist = math.hypot(dx, dy)
        if dist == 0: # Avoid division by zero
            self.vx, self.vy = 0, 0
        else:
            self.vx = (dx / dist) * self.speed
            self.vy = (dy / dist) * self.speed
        self.active = True

    def update(self, dt):
        self.x += self.vx * dt
        self.y += self.vy * dt

    def draw(self, screen):
        if self.active:
            pygame.draw.circle(screen, GRAY, (int(self.x), int(self.y)), self.radius)

class Laser:
    def __init__(self, start_x, start_y, target_x, target_y):
        self.x = start_x
        self.y = start_y
        self.width = LASER_WIDTH
        self.height = LASER_HEIGHT
        self.color = ORANGE
        self.active = True
        self.lifetime = 30 # Frames
        self.angle = math.atan2(target_y - start_y, target_x - start_x)

    def update(self):
        self.lifetime -= 1
        if self.lifetime <= 0:
            self.active = False

    def draw(self, screen):
        if self.active:
            # Rotate the laser rectangle around its center
            surf = pygame.Surface((self.width, self.height), pygame.SRCALPHA)
            pygame.draw.rect(surf, self.color, (0, 0, self.width, self.height))
            rotated_surf = pygame.transform.rotate(surf, -math.degrees(self.angle) + 90) # Adjust for Pygame's angle system
            rect = rotated_surf.get_rect(center=(int(self.x), int(self.y)))
            screen.blit(rotated_surf, rect)

def get_random_spawn_pos():
    side = random.choice(['top', 'bottom', 'left', 'right'])
    if side == 'top': return random.randint(0, WIDTH), 0
    if side == 'bottom': return random.randint(0, WIDTH), HEIGHT
    if side == 'left': return 0, random.randint(0, HEIGHT)
    if side == 'right': return WIDTH, random.randint(0, HEIGHT)

def get_state(satellite, asteroids, planet_pos, solar_flare_active):
    # This is a very simplified state for the DRL agent
    # In a real DRL setup, you'd normalize these values.
    state = [
        satellite.x / WIDTH,
        satellite.y / HEIGHT,
        satellite.vx,
        satellite.vy,
        satellite.fuel / 1000,
        1 if satellite.shield_active else 0
    ]

    # Find nearest asteroid
    nearest_dist = float('inf')
    nearest_dx, nearest_dy = 0, 0
    if asteroids:
        for ast in [a for a in asteroids if a.active]:
            dist = math.hypot(ast.x - satellite.x, ast.y - satellite.y)
            if dist < nearest_dist:
                nearest_dist = dist
                nearest_dx = ast.x - satellite.x
                nearest_dy = ast.y - satellite.y

    state.extend([nearest_dist / max(WIDTH, HEIGHT), nearest_dx / WIDTH, nearest_dy / HEIGHT])

    # Add a "solar flare" indicator to the state (simulated noise)
    # This is where the adversarial part of OADRL would influence the perceived state
    state.append(1 if solar_flare_active else 0)

    # Convert to a tuple or array if needed by a DRL library
    return tuple(state)

def main():
    pygame.init()
    screen = pygame.display.set_mode((WIDTH, HEIGHT))
    pygame.display.set_caption("Orbital Defender")
    clock = pygame.time.Clock()

    satellite = Satellite()
    planet_center_x, planet_center_y = WIDTH // 2, HEIGHT // 2
    asteroids = []
    lasers = []

    asteroid_spawn_timer = 0
    asteroid_spawn_interval = 90 # frames
    solar_flare_timer = 0
    solar_flare_interval = 300 # frames
    solar_flare_active = False
    solar_flare_duration = 60 # frames

    running = True
    while running:
        dt = clock.tick(FPS) / 1000.0 # Delta time in seconds

        # --- Event Handling (Player Controls for Demo) ---
        # In a DRL scenario, this would be replaced by agent actions
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_SPACE: # Discrete Action: Fire Laser
                    if asteroids:
                        # Find closest active asteroid
                        closest_asteroid = None
                        min_dist = float('inf')
                        for ast in [a for a in asteroids if a.active]:
                            dist = math.hypot(ast.x - satellite.x, ast.y - satellite.y)
                            if dist < min_dist:
                                min_dist = dist
                                closest_asteroid = ast
                        if closest_asteroid:
                            lasers.append(Laser(satellite.x, satellite.y, closest_asteroid.x, closest_asteroid.y))
                elif event.key == pygame.K_s: # Discrete Action: Activate Shield
                    if not satellite.shield_active:
                        satellite.shield_active = True
                        satellite.shield_timer = 120 # Shield lasts for 2 seconds

        keys = pygame.key.get_pressed()
        fx, fy = 0, 0
        if keys[pygame.K_LEFT]:  fx -= 1 # Continuous Action: Thrust Left
        if keys[pygame.K_RIGHT]: fx += 1 # Continuous Action: Thrust Right
        if keys[pygame.K_UP]:    fy -= 1 # Continuous Action: Thrust Up
        if keys[pygame.K_DOWN]:  fy += 1 # Continuous Action: Thrust Down
        satellite.apply_force(fx, fy, dt)


        # --- Game Logic Updates ---

        # Solar Flare (Adversarial Simulation)
        solar_flare_timer += 1
        if solar_flare_timer >= solar_flare_interval:
            solar_flare_active = True
            solar_flare_timer = 0 # Reset for next flare
        if solar_flare_active:
            solar_flare_duration -= 1
            if solar_flare_duration <= 0:
                solar_flare_active = False
                solar_flare_duration = 60 # Reset duration
                solar_flare_interval = random.randint(200, 400) # Next flare interval

        # Shield timer
        if satellite.shield_active:
            satellite.shield_timer -= 1
            if satellite.shield_timer <= 0:
                satellite.shield_active = False

        # Apply gravity from planet
        dx_planet = planet_center_x - satellite.x
        dy_planet = planet_center_y - satellite.y
        dist_to_planet_sq = dx_planet**2 + dy_planet**2
        if dist_to_planet_sq > 100: # Avoid division by zero close to planet
            grav_force_magnitude = 5000 / dist_to_planet_sq # Inverse square law
            grav_fx = grav_force_magnitude * (dx_planet / math.sqrt(dist_to_planet_sq))
            grav_fy = grav_force_magnitude * (dy_planet / math.sqrt(dist_to_planet_sq))
            satellite.apply_force(grav_fx, grav_fy, dt)

        satellite.update_position(dt)

        # Spawn Asteroids
        asteroid_spawn_timer += 1
        if asteroid_spawn_timer >= asteroid_spawn_interval:
            spawn_pos = get_random_spawn_pos()
            asteroids.append(Asteroid(spawn_pos, (planet_center_x, planet_center_y)))
            asteroid_spawn_timer = 0
            asteroid_spawn_interval = max(30, asteroid_spawn_interval - 1) # Increase difficulty

        for asteroid in asteroids:
            asteroid.update(dt)

        for laser in lasers:
            laser.update()

        # Collision Detection: Laser-Asteroid
        for laser in [l for l in lasers if l.active]:
            for asteroid in [a for a in asteroids if a.active]:
                laser_rect = pygame.Rect(laser.x - laser.width / 2, laser.y - laser.height / 2, laser.width, laser.height)
                # Simple circle-rect collision for demo, actual rotation is complex
                # For simplicity, check distance from laser center to asteroid center
                dist = math.hypot(laser.x - asteroid.x, laser.y - asteroid.y)
                if dist < laser.height/2 + asteroid.radius: # Approximate collision
                    asteroid.active = False
                    laser.active = False
                    satellite.score += 10

        # Collision Detection: Asteroid-Planet
        for asteroid in [a for a in asteroids if a.active]:
            dist_to_planet = math.hypot(asteroid.x - planet_center_x, asteroid.y - planet_center_y)
            if dist_to_planet < PLANET_RADIUS + asteroid.radius:
                asteroid.active = False
                satellite.score -= 5 # Penalty for hitting planet

        # Collision Detection: Asteroid-Satellite
        for asteroid in [a for a in asteroids if a.active]:
            dist_to_satellite = math.hypot(asteroid.x - satellite.x, asteroid.y - satellite.y)
            if dist_to_satellite < satellite.radius + asteroid.radius:
                if satellite.shield_active:
                    asteroid.active = False # Shield absorbs hit
                    satellite.shield_active = False # Shield deactivates
                else:
                    print("Game Over! Satellite hit by asteroid.")
                    running = False # Game over on hit without shield

        # Remove inactive objects
        asteroids = [a for a in asteroids if a.active and a.x > -100 and a.x < WIDTH + 100 and a.y > -100 and a.y < HEIGHT + 100]
        lasers = [l for l in lasers if l.active]

        # --- Drawing ---
        screen.fill(BLACK) # Clear screen

        # Draw Planet
        pygame.draw.circle(screen, GREEN, (planet_center_x, planet_center_y), PLANET_RADIUS)

        # Draw Satellite
        satellite.draw(screen)

        # Draw Asteroids
        for asteroid in asteroids:
            asteroid.draw(screen)

        # Draw Lasers
        for laser in lasers:
            laser.draw(screen)

        # Draw UI
        font = pygame.font.Font(None, 36)
        score_text = font.render(f"Score: {satellite.score}", True, WHITE)
        fuel_text = font.render(f"Fuel: {int(satellite.fuel)}", True, WHITE)
        shield_text = font.render(f"Shield: {'ACTIVE' if satellite.shield_active else 'OFF'}", True, YELLOW)
        screen.blit(score_text, (10, 10))
        screen.blit(fuel_text, (10, 50))
        screen.blit(shield_text, (10, 90))

        # Indicate Solar Flare (for visual effect)
        if solar_flare_active:
            flare_text = font.render("SOLAR FLARE!", True, RED)
            screen.blit(flare_text, (WIDTH // 2 - flare_text.get_width() // 2, 10))
            # Add subtle screen shake or flicker for effect
            if random.random() < 0.2: # Small chance to shake
                offset_x = random.randint(-2, 2)
                offset_y = random.randint(-2, 2)
                pygame.display.get_surface().scroll(offset_x, offset_y)


        pygame.display.flip()

    pygame.quit()
    print("Game Finished. Final Score:", satellite.score)

if __name__ == "__main__":
    main()