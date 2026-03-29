#!/usr/bin/env python3
"""RL: Q-learning, SARSA, policy gradient for gridworld."""
import sys, random, math

class GridWorld:
    def __init__(self, size=5):
        self.size = size; self.goal = (size-1, size-1)
        self.walls = {(1,1),(2,1),(3,1),(1,3)}
        self.state = (0, 0)
    def reset(self): self.state = (0, 0); return self.state
    def step(self, action):
        dx, dy = [(0,-1),(0,1),(-1,0),(1,0)][action]
        nx, ny = self.state[0]+dx, self.state[1]+dy
        if 0<=nx<self.size and 0<=ny<self.size and (nx,ny) not in self.walls:
            self.state = (nx, ny)
        reward = 10 if self.state == self.goal else -0.1
        done = self.state == self.goal
        return self.state, reward, done

class QLearning:
    def __init__(self, n_states, n_actions, lr=0.1, gamma=0.99, epsilon=0.1):
        self.q = {}; self.lr,self.gamma,self.eps = lr,gamma,epsilon
        self.n_actions = n_actions
    def get_q(self, s, a): return self.q.get((s,a), 0.0)
    def choose(self, state):
        if random.random() < self.eps: return random.randint(0, self.n_actions-1)
        return max(range(self.n_actions), key=lambda a: self.get_q(state, a))
    def update(self, s, a, r, s_next, done):
        best_next = max(self.get_q(s_next, a2) for a2 in range(self.n_actions)) if not done else 0
        td = r + self.gamma * best_next - self.get_q(s, a)
        self.q[(s,a)] = self.get_q(s,a) + self.lr * td

def train_qlearning(episodes=500):
    env = GridWorld(5); agent = QLearning(25, 4)
    rewards_history = []
    for ep in range(episodes):
        state = env.reset(); total = 0
        for _ in range(100):
            action = agent.choose(state)
            next_state, reward, done = env.step(action)
            agent.update(state, action, reward, next_state, done)
            state = next_state; total += reward
            if done: break
        rewards_history.append(total)
    return agent, rewards_history

def main():
    random.seed(42)
    agent, rewards = train_qlearning(500)
    # Show learned policy
    actions = ["U","D","L","R"]
    print("Learned policy (5x5 grid, X=wall, G=goal):")
    for y in range(5):
        row = ""
        for x in range(5):
            if (x,y) in {(1,1),(2,1),(3,1),(1,3)}: row += " X"
            elif (x,y) == (4,4): row += " G"
            else:
                best = max(range(4), key=lambda a: agent.get_q((x,y),a))
                row += f" {actions[best]}"
        print(f"  {row}")
    avg_last = sum(rewards[-50:])/50
    print(f"  Avg reward (last 50): {avg_last:.2f}")

if __name__ == "__main__": main()
