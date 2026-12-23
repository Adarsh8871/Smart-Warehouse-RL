
import pygame
import numpy as np

from environment.warehouse_map import WarehouseMap
from agents.q_learning import QLearningAgent


# Pygame setup
pygame.init()

CELL_SIZE = 40
GRID_SIZE = 15
PANEL_WIDTH = 220

WIDTH = GRID_SIZE * CELL_SIZE + PANEL_WIDTH
HEIGHT = GRID_SIZE * CELL_SIZE

screen = pygame.display.set_mode((WIDTH, HEIGHT))
pygame.display.set_caption("Smart Warehouse - AI Robot")

clock = pygame.time.Clock()
font = pygame.font.SysFont("Arial", 22)
small_font = pygame.font.SysFont("Arial", 17)


# Colors
WHITE = (255, 255, 255)
BLACK = (30, 30, 30)
GREY = (210, 210, 210)
GREEN = (70, 180, 90)
BLUE = (70, 130, 220)
RED = (220, 70, 70)
YELLOW = (245, 200, 60)
ORANGE = (240, 140, 50)


# Load trained AI
warehouse = WarehouseMap()

agent = QLearningAgent()
agent.q_table = np.load("agents/q_table.npy")
agent.epsilon = 0

state = warehouse.reset()

steps = 0
total_reward = 0
done = False
message = "AI Robot is working..."

running = True
last_move_time = 0


def draw_warehouse():

    screen.fill(WHITE)

    for row in range(GRID_SIZE):
        for col in range(GRID_SIZE):

            x = col * CELL_SIZE
            y = row * CELL_SIZE

            tile = warehouse.grid[row, col]

            color = WHITE

            if tile == 1:
                color = GREY

            elif tile == 2:
                color = BLACK

            elif tile == 4:
                color = YELLOW

            elif tile == 5:
                color = GREEN

            pygame.draw.rect(
                screen,
                color,
                (x, y, CELL_SIZE, CELL_SIZE)
            )

            pygame.draw.rect(
                screen,
                (180, 180, 180),
                (x, y, CELL_SIZE, CELL_SIZE),
                1
            )

    # Draw robot
    robot_row, robot_col = warehouse.robot_position

    robot_x = robot_col * CELL_SIZE + CELL_SIZE // 2
    robot_y = robot_row * CELL_SIZE + CELL_SIZE // 2

    pygame.draw.circle(
        screen,
        BLUE,
        (robot_x, robot_y),
        14
    )

    # Information panel
    panel_x = GRID_SIZE * CELL_SIZE

    pygame.draw.rect(
        screen,
        (235, 240, 245),
        (panel_x, 0, PANEL_WIDTH, HEIGHT)
    )

    screen.blit(
        font.render("SMART WAREHOUSE", True, BLACK),
        (panel_x + 12, 30)
    )

    screen.blit(
        small_font.render(f"Steps: {steps}", True, BLACK),
        (panel_x + 12, 100)
    )

    screen.blit(
        small_font.render(f"Reward: {total_reward}", True, BLACK),
        (panel_x + 12, 135)
    )

    screen.blit(
        small_font.render(
            f"Package: {'Picked' if warehouse.has_package else 'Not picked'}",
            True,
            BLACK
        ),
        (panel_x + 12, 170)
    )

    screen.blit(
        small_font.render("Blue: Robot", True, BLUE),
        (panel_x + 12, 240)
    )

    screen.blit(
        small_font.render("Yellow: Pickup", True, ORANGE),
        (panel_x + 12, 270)
    )

    screen.blit(
        small_font.render("Green: Delivery", True, GREEN),
        (panel_x + 12, 300)
    )

    screen.blit(
        small_font.render("Grey: Shelves", True, BLACK),
        (panel_x + 12, 330)
    )

    screen.blit(
        small_font.render("Black: Obstacles", True, BLACK),
        (panel_x + 12, 360)
    )

    status_text = small_font.render(message, True, BLACK)
    screen.blit(status_text, (panel_x + 12, 430))

    pygame.display.update()


# Main game loop
while running:

    for event in pygame.event.get():

        if event.type == pygame.QUIT:
            running = False

    current_time = pygame.time.get_ticks()

    if not done and steps < 500:

        if current_time - last_move_time >= 300:

            action = agent.choose_action(state)

            next_state, reward, done, info = warehouse.step(action)

            state = next_state

            total_reward += reward
            steps += 1

            last_move_time = current_time

            if done:
                message = "Delivery Completed!"

    elif not done and steps >= 500:
        message = "Step limit reached!"

    draw_warehouse()

    clock.tick(60)


pygame.quit()

print("\n===== SMART WAREHOUSE AI REPORT =====")
print("Total Steps:", steps)
print("Total Reward:", total_reward)
print("Package Picked:", warehouse.has_package)
print("Delivery Status:", "Successful" if done else "Not Completed")
print("=====================================")
