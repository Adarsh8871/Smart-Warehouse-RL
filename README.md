
# Smart Warehouse RL

## 1. Project Introduction

Smart Warehouse RL is a Reinforcement Learning based project.
In this project, an AI robot learns to collect a package from
a pickup location and deliver it to a destination inside a warehouse.

## 2. Project Objective

The main objective is to train an intelligent robot that can:

- Navigate inside a warehouse.
- Avoid shelves and obstacles.
- Pick up a package.
- Reach the delivery location.
- Learn an efficient path using Q-Learning.

## 3. Technologies Used

- Python
- NumPy
- Pygame
- Reinforcement Learning
- Q-Learning

## 4. Algorithm Used

Q-Learning is a model-free Reinforcement Learning algorithm.

The agent learns by interacting with the warehouse environment
and updating its Q-Table based on rewards.

## 5. Project Structure

```text
Smart-Warehouse-RL/
│
├── agents/
│   ├── q_learning.py
│   ├── train.py
│   ├── test_agent.py
│   └── q_table.npy
│
├── environment/
│   └── warehouse_map.py
│
├── visualization.py
└── README.md
```

## 6. How to Run

Install required libraries:

```bash
python -m pip install numpy pygame
```

Train the AI:

```bash
python -m agents.train
```

Test the trained AI:

```bash
python -m agents.test_agent
```

Run graphical simulation:

```bash
python visualization.py
```
## 7. Final Evaluation Results

- Total Episodes: 10
- Successful Deliveries: 10
- Success Rate: 100%
- Average Steps: 26
- Average Reward: 124
- Delivery Status: Successful

## 8. Performance Graphs

The project generates three performance graphs:

- success_rate.png
- steps_graph.png
- reward_graph.png
- training_performance.png
  
- ## Project Performance Graphs

### Training Performance
![Training Performance](training_performance.png)

### Success Rate
![Success Rate](success_rate.png)

### Steps Graph
![Steps Graph](steps_graph.png)

### Reward Graph
![Reward Graph](reward_graph.png)
