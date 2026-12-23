
from environment.warehouse_map import WarehouseMap
from agents.q_learning import QLearningAgent

import numpy as np
import matplotlib.pyplot as plt


# Create Environment and Agent
warehouse = WarehouseMap()
agent = QLearningAgent()

episodes = 1000
max_steps = 500

# Store rewards
rewards = []
success_history = []

for episode in range(episodes):

    state = warehouse.reset()

    total_reward = 0
    done = False

    for step in range(max_steps):

        action = agent.choose_action(state)

        next_state, reward, done, info = warehouse.step(action)

        agent.learn(state, action, reward, next_state, done)

        state = next_state
        total_reward += reward

        if done:
            break

    rewards.append(total_reward)
    success_history.append(1 if done else 0)
    agent.reduce_epsilon()

    if (episode + 1) % 100 == 0:

        print(
            f"Episode: {episode + 1}, "
            f"Reward: {total_reward}, "
            f"Epsilon: {agent.epsilon:.3f}, "
            f"Completed: {done}"
        )


# Save trained Q-Table
np.save("agents/q_table.npy", agent.q_table)

print("\nTraining Completed!")
print("Q-Table Saved Successfully!")


# Plot Training Performance
plt.figure(figsize=(10, 5))

plt.plot(rewards, label="Episode Reward")

plt.xlabel("Episodes")
plt.ylabel("Total Reward")
plt.title("Q-Learning Training Performance")

plt.legend()
plt.grid(True)

plt.savefig("training_performance.png")

plt.show()

print("Training Graph Saved Successfully!")
# Success Rate Graph

success_rates = []

for i in range(episodes):
    rate = sum(success_history[:i+1]) / (i+1) * 100
    success_rates.append(rate)

plt.figure(figsize=(10, 5))

plt.plot(success_rates, label="Success Rate")

plt.xlabel("Episodes")
plt.ylabel("Success Rate (%)")
plt.title("Q-Learning Success Rate")

plt.legend()
plt.grid(True)

plt.savefig("success_rate.png")

plt.show()

print("Success Rate Graph Saved Successfully!")
