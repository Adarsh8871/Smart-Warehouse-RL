```python

import numpy as np

from environment.warehouse_map import WarehouseMap
from agents.q_learning import QLearningAgent


agent = QLearningAgent()

agent.q_table = np.load("agents/q_table.npy")

agent.epsilon = 0

episodes = 10
successful_deliveries = 0
total_steps = 0
total_rewards = 0

print("\n========== AI ROBOT EVALUATION ==========")

for episode in range(episodes):

    warehouse = WarehouseMap()
    state = warehouse.reset()

    for step in range(500):

        action = agent.choose_action(state)

        next_state, reward, done, info = warehouse.step(action)

        state = next_state

        if done:
            successful_deliveries += 1
            break

    total_steps += step + 1
    total_rewards += warehouse.total_reward

    print("\nEpisode:", episode + 1)
    print("Delivery Status:", warehouse.task_completed)
    print("Steps:", step + 1)
    print("Reward:", warehouse.total_reward)


success_rate = (successful_deliveries / episodes) * 100

print("\n========== FINAL EVALUATION ==========")

print("Total Episodes:", episodes)
print("Successful Deliveries:", successful_deliveries)
print("Success Rate:", success_rate, "%")
print("Average Steps:", total_steps / episodes)
print("Average Reward:", total_rewards / episodes)

```