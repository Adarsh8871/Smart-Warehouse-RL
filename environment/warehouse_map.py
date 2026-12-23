
import numpy as np


class WarehouseMap:

    def __init__(self):
        self.rows = 15
        self.cols = 15

        self.grid = np.zeros((self.rows, self.cols), dtype=int)

        self.robot_position = [0, 0]
        self.has_package = False
        self.task_completed = False

        self.total_reward = 0

        self.create_warehouse()

    def get_state(self):

        return np.array([
            self.robot_position[0],
            self.robot_position[1],
            int(self.has_package)
        ])

    def reset(self):

        self.robot_position = [0, 0]
        self.has_package = False
        self.task_completed = False
        self.total_reward = 0

        print("Environment Reset!")

        return self.get_state()

    def step(self, direction):

        previous_reward = self.total_reward

        self.move_robot(direction)

        reward = self.total_reward - previous_reward

        next_state = self.get_state()

        done = self.task_completed

        info = {
            "position": self.robot_position,
            "has_package": self.has_package
        }

        return next_state, reward, done, info

    def create_warehouse(self):

        # Shelves
        self.grid[2:5, 2] = 1
        self.grid[2:5, 5] = 1
        self.grid[7:10, 3] = 1
        self.grid[7:10, 7] = 1

        # Obstacles
        self.grid[5, 8] = 2
        self.grid[9, 10] = 2

        # Pickup Location
        self.grid[1, 1] = 4

        # Delivery Location
        self.grid[13, 13] = 5

    def move_robot(self, direction):

        movements = {
            "up": (-1, 0),
            "down": (1, 0),
            "left": (0, -1),
            "right": (0, 1)
        }

        if direction not in movements:
            print("Invalid direction!")
            self.total_reward -= 5
            return

        row_change, col_change = movements[direction]

        new_row = self.robot_position[0] + row_change
        new_col = self.robot_position[1] + col_change

        # Boundary Check
        if not (0 <= new_row < self.rows and
                0 <= new_col < self.cols):

            print("Cannot move outside warehouse!")
            self.total_reward -= 5
            return

        # Shelf and Obstacle Check
        if self.grid[new_row, new_col] in [1, 2, 6]:

            print("Path blocked!")
            self.total_reward -= 20
            return

        # Update Robot Position
        self.robot_position = [new_row, new_col]

        # Normal Movement Reward
        self.total_reward -= 1

        print("Robot moved:", direction)

        # Pickup Check
        if self.grid[new_row, new_col] == 4:

            if not self.has_package:
                self.has_package = True
                self.total_reward += 50
                print("Package picked up!")

        # Delivery Check
        elif self.grid[new_row, new_col] == 5:

            if self.has_package and not self.task_completed:
                self.task_completed = True
                self.total_reward += 100
                print("Delivery completed!")

            elif not self.has_package:
                print("Pickup the package first!")

        print("Robot Position:", self.robot_position)

    def display_map(self):

        display_grid = self.grid.copy()

        row, col = self.robot_position

        display_grid[row, col] = 3

        print("\nWarehouse Map:")
        print(display_grid)


if __name__ == "__main__":

    warehouse = WarehouseMap()

    # Robot Pickup Test
    warehouse.move_robot("right")
    warehouse.move_robot("down")

    print("\nPickup Status:", warehouse.has_package)

    # Robot Delivery Test
    for _ in range(12):
        warehouse.move_robot("down")

    for _ in range(12):
        warehouse.move_robot("right")

    # Final Results
    print("\n========== FINAL RESULTS ==========")

    print("Robot Position:", warehouse.robot_position)
    print("Pickup Status:", warehouse.has_package)
    print("Delivery Status:", warehouse.task_completed)
    print("Total Reward:", warehouse.total_reward)

    warehouse.display_map()

    # RL Environment Testing

    print("\n========== RL TESTING ==========")

    state = warehouse.reset()
    print("Initial State:", state)

    result = warehouse.step("right")

    next_state, reward, done, info = result

    print("Next State:", next_state)
    print("Reward:", reward)
    print("Done:", done)
    print("Info:", info)

