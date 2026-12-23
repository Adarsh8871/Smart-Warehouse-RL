import numpy as np
import matplotlib.pyplot as plt

from environment.warehouse_map import WarehouseMap
from agents.q_learning import QLearningAgent


agent = QLearningAgent()
agent.q_table = np.load("agents/q_table.npy")
agent.epsilon = 0

episodes = 10

successful_deliveries = 0

success_list = []
steps_list = []
rewards_list = []

print("\n========== AI ROBOT EVALUATION ==========")

for episode in range(episodes):

    warehouse = WarehouseMap()
    state = warehouse.reset()

    for step in range(500):

        action = agent.choose_action(state)

        next_state, reward, done, info = warehouse.step(action)

        state = next_state

        if done:
            break

    # Save actual episode results
    success = 1 if warehouse.task_completed else 0

    if success == 1:
        successful_deliveries += 1

    success_list.append(success)
    steps_list.append(step + 1)
    rewards_list.append(warehouse.total_reward)

    print("\nEpisode:", episode + 1)
    print("Delivery Status:", warehouse.task_completed)
    print("Steps:", step + 1)
    print("Reward:", warehouse.total_reward)


# Final Evaluation
success_rate = (successful_deliveries / episodes) * 100

print("\n========== FINAL EVALUATION ==========")

print("Total Episodes:", episodes)
print("Successful Deliveries:", successful_deliveries)
print("Success Rate:", success_rate, "%")
print("Average Steps:", sum(steps_list) / episodes)
print("Average Reward:", sum(rewards_list) / episodes)

with open("evaluation_report.txt", "w") as file:

    file.write("SMART WAREHOUSE ROBOT - EVALUATION REPORT\n")
    file.write("-----------------------------------------\n")

    file.write(f"Total Episodes: {episodes}\n")
    file.write(f"Successful Deliveries: {sum(success_list)}\n")
    file.write(f"Success Rate: {success_rate}%\n")
    file.write(f"Average Steps: {np.mean(steps_list)}\n")
    file.write(f"Average Reward: {np.mean(rewards_list)}\n")

print("Evaluation report saved successfully!")

# Success Rate Graph
plt.figure(figsize=(8, 5))
plt.plot(range(1, episodes + 1), success_list, marker='o')
plt.title("Warehouse Robot Success Rate")
plt.xlabel("Episodes")
plt.ylabel("Success (1 = Yes)")
plt.xticks(range(1, episodes + 1))
plt.grid()
plt.savefig("success_rate.png")
plt.close()


# Steps Graph
plt.figure(figsize=(8, 5))
plt.plot(range(1, episodes + 1), steps_list, marker='o')
plt.title("Robot Steps per Episode")
plt.xlabel("Episodes")
plt.ylabel("Total Steps")
plt.xticks(range(1, episodes + 1))
plt.grid()
plt.savefig("steps_graph.png")
plt.close()


# Reward Graph
plt.figure(figsize=(8, 5))
plt.plot(range(1, episodes + 1), rewards_list, marker='o')
plt.title("Robot Reward per Episode")
plt.xlabel("Episodes")
plt.ylabel("Total Reward")
plt.xticks(range(1, episodes + 1))
plt.grid()
plt.savefig("reward_graph.png")
plt.close()


print("\nAll performance graphs generated successfully!")