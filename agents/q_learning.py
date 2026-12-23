
import numpy as np
import random


class QLearningAgent:

    def __init__(self):

        self.actions = ["up", "down", "left", "right"]

        # Q-Table
        self.q_table = np.zeros((15, 15, 2, 4))

        # Learning Parameters
        self.learning_rate = 0.1
        self.discount_factor = 0.95

        self.epsilon = 1.0
        self.epsilon_decay = 0.995
        self.min_epsilon = 0.01

    # Choose Action
    def choose_action(self, state):

        row, col, package = state

        if random.random() < self.epsilon:

            action = random.choice(self.actions)

        else:

            action_index = np.argmax(self.q_table[row, col, package])

            action = self.actions[action_index]

        return action

    # Learn From Experience
    def learn(self, state, action, reward, next_state, done):

        row, col, package = state

        next_row, next_col, next_package = next_state

        action_index = self.actions.index(action)

        current_q = self.q_table[row, col, package, action_index]

        if done:

            target = reward

        else:

            future_q = np.max(self.q_table[next_row, next_col, next_package])

            target = reward + self.discount_factor * future_q

        # Q-Learning Formula
        self.q_table[row, col, package, action_index] += self.learning_rate * (target - current_q)

    # Reduce Exploration
    def reduce_epsilon(self):

        self.epsilon = max(self.min_epsilon,self.epsilon * self.epsilon_decay)
