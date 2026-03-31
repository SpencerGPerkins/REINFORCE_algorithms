# Spring 2026, 535510 Reinforcement Learning
# HW1: Problem 4 (c)
# Implement Reinforce with GAE for solving LunerLander-v3

import os
import gymnasium as gym
from itertools import count
from collections import namedtuple
import numpy as np
import argparse

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.distributions import Categorical
import torch.optim.lr_scheduler as Scheduler
from torch.utils.tensorboard import SummaryWriter

# Set CUDA or CPU
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Define a useful tuple (optional)
SavedAction = namedtuple('SavedAction', ['log_prob', 'value'])

class Policy(nn.Module):
    """
        Implement both policy network and the value network in one model
        - Note that here we let the actor and value networks share the first layer
        - Feel free to change the architecture (e.g. number of hidden layers and the width of each hidden layer) as you like
        - Feel free to add any member variables/functions whenever needed
        TODO:
            1. Initialize the network (including the GAE parameters, shared layer(s), the action layer(s), and the value layer(s))
            2. Random weight initialization of each layer
    """
    def __init__(self):
        super(Policy, self).__init__()
        
        # Extract the dimensionality of state and action spaces
        self.discrete = isinstance(env.action_space, gym.spaces.Discrete)
        self.observation_dim = env.observation_space.shape[0]
        self.action_dim = env.action_space.n if self.discrete else env.action_space.shape[0]
        self.hidden_size = 128
        self.double()
        
        ########## YOUR CODE HERE (5~10 lines) ##########
        self.in_layer = nn.Sequential(nn.Linear(self.observation_dim, self.hidden_size), nn.ReLU())

        self.policy_layers = nn.Sequential(     # Policy (action) Layers with activations
            nn.Linear(self.hidden_size, self.hidden_size), 
            nn.ReLU(),
            nn.Linear(self.hidden_size, self.action_dim)
        )

        self.value_layers = nn.Sequential(      # Value Layers
            nn.Linear(self.hidden_size, self.hidden_size),
            nn.ReLU(),
            nn.Linear(self.hidden_size, 1)
        )
        
        ########## END OF YOUR CODE ##########
        
        # action & reward memory
        self.saved_actions = []
        self.rewards = []

    def forward(self, state):
        """
            Forward pass of both policy and value networks
            - The input is the state, and the outputs are the corresponding 
              action probability distirbution and the state value
            TODO:
                1. Implement the forward pass for both the action and the state value
        """
        
        ########## YOUR CODE HERE (3~5 lines) ##########
        # Policy Layers \ Action
        x = self.in_layer(state)
        action_out = self.policy_layers(x)
        action_prob = F.softmax(action_out, dim=-1)

        # Value Layers \ Baseline
        state_value = self.value_layers(x)


        ########## END OF YOUR CODE ##########

        return action_prob, state_value


    def select_action(self, state):
        """
            Select the action given the current state
            - The input is the state, and the output is the action to apply 
            (based on the learned stochastic policy)
            TODO:
                1. Implement the forward pass for both the action and the state value
        """
        
        ########## YOUR CODE HERE (3~5 lines) ##########
        state = torch.tensor(state).float().to(device) 
        action_prob, state_value = self.forward(state) # Probabilities over actions \pi(. | s), V^\pi_\theta(s)
        action_dist = Categorical(action_prob) # Probabilities -> torch distribution object
        action = action_dist.sample() # Sample from distribution 

        ########## END OF YOUR CODE ##########
        
        # save to action buffer
        self.saved_actions.append(SavedAction(action_dist.log_prob(action), state_value))

        return action.item()


    def calculate_loss(self, gamma=0.999, lamda=0.95):
        """
            Calculate the loss (= policy loss + value loss) to perform backprop later
            TODO:
                1. Calculate rewards-to-go required by REINFORCE with the help of self.rewards
                2. Calculate the policy loss using the policy gradient
                3. Calculate the value loss using either MSE loss or smooth L1 loss
        """
        
        # Initialize the lists and variables
        R = 0
        saved_actions = self.saved_actions
        policy_losses = [] 
        value_losses = [] 
        returns = []
        baseline_list = []
        mag_terms = []
        log_probs = []

        ########## YOUR CODE HERE (8-15 lines) ##########
        # Compute G_t 
        for i, r in enumerate(reversed(self.rewards)):
            R = r + gamma * R
            returns.insert(0, R)
            # import pdb;pdb.set_trace()
            b_s = saved_actions[i].value
            baseline_list.append(b_s) # Store current state value (B(s_t)))
            mag_terms.insert(0, R - b_s) # Magintude terms (aka Advantage function) (i.e. \sum(\gamma(G_t(\tau)-B(s_t_))))
        mag_terms = torch.tensor(mag_terms)
        norm_mag_terms = (mag_terms - mag_terms.mean()) / (mag_terms.std() + 1e-9)

        gae = GAE(gamma=gamma, lam=lamda, num_steps=len(self.rewards))
        est_adv = gae(self.rewards, baseline_list)

        for a in range(len(saved_actions)):
            log_probs.append(saved_actions[a].log_prob) # Save current log probability for chosen action
        log_probs = torch.stack(log_probs)
        policy_losses = -log_probs * est_adv # -log\pi(a_t | s_t) * normalized advantage function

        baseline_loss = F.mse_loss(torch.tensor(baseline_list), torch.tensor(returns))
        policy_loss = policy_losses.sum()
        loss = baseline_loss + policy_loss

        ########## END OF YOUR CODE ##########
        
        return loss

    def clear_memory(self):
        # reset rewards and action buffer
        del self.rewards[:]
        del self.saved_actions[:]

class GAE:
    def __init__(self, gamma, lam, num_steps):
        self.gamma = gamma
        self.lam = lam
        self.num_steps = num_steps          # set num_steps = None to adapt full batch

    def __call__(self, rewards, values):
        """
            Implement Generalized Advantage Estimation (GAE) for your value prediction
            TODO (1): Pass correct corresponding inputs (rewards, values, and done) into the function arguments
            TODO (2): Calculate the Generalized Advantage Estimation and return the obtained value
        """

        ########## YOUR CODE HERE (8-15 lines) ##########
        adv_list = []
        adv = 0
        next_val = 0
        for s in reversed(range(self.num_steps)):
            r = rewards[s]
            value = values[s]
            td_error = r + self.gamma * next_val - value # d_t = r_t+1 + \gamma * V_k(s_t+1) - V_k(s_t)
            adv = td_error + self.gamma * self.lam * adv # Ahat_t = d_t + \gamma * \lambda * Ahat_t+1
            adv_list.insert(0, adv)
        

        return torch.tensor(adv_list)
        
        ########## END OF YOUR CODE ##########

def train(lr, writer, experiment, gamma, lamda):
    """
        Train the model using SGD (via backpropagation)
        TODO (1): In each episode, 
        1. run the policy till the end of the episode and keep the sampled trajectory
        2. update both the policy and the value network at the end of episode

        TODO (2): In each episode, 
        1. record all the value you aim to visualize on tensorboard (lr, reward, length, ...)
    """
    
    # Instantiate the policy model and the optimizer
    model = Policy()
    optimizer = optim.Adam(model.parameters(), lr=lr)
    
    # Learning rate scheduler (optional)
    # scheduler = Scheduler.StepLR(optimizer, step_size=100, gamma=0.9)
    
    # EWMA reward for tracking the learning progress
    ewma_reward = 0
    
    # run inifinitely many episodes
    for i_episode in count(1):
        # reset environment and episode reward
        state, _ = env.reset()
        ep_reward = 0
        trajectory = []

        # Uncomment the following line to use learning rate scheduler
        # scheduler.step()
        
       # For each episode, only run 9999 steps to avoid entering infinite loop during the learning process
        steps = 9999
        ########## YOUR CODE HERE (10-15 lines) ##########
        done = False
        for t in range(steps):
            action = model.select_action(state=state)
            next_state, reward, term, trunc, _ = env.step(action) # s_t+1, r_t, term or trunc (bool), env_info (dict)
            model.rewards.append(reward)
            # Save the full trajectory tuple for this timestep
            trajectory.append((state, action, model.saved_actions[-1], reward)) # Sampled trajectory(s_t, a_t, log\pi(a_t | s_t), r_t)
            state = next_state
            ep_reward += reward
            if term or trunc:
                break
        
        loss = model.calculate_loss(gamma=gamma, lamda=lamda)
                
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        # scheduler.step()

        model.clear_memory()
        ########## END OF YOUR CODE ##########
            
        # update EWMA reward and log the results
        ewma_reward = 0.05 * ep_reward + (1 - 0.05) * ewma_reward
        print('Episode {}\tlength: {}\treward: {}\t ewma reward: {}'.format(i_episode, t, ep_reward, ewma_reward))

        #Try to use Tensorboard to record the behavior of your implementation 
        ########## YOUR CODE HERE (4-5 lines) ##########
        writer.add_scalar("Reward/Episode", ep_reward, i_episode)
        writer.add_scalar("EWMA Reward", ewma_reward, i_episode)
        writer.add_scalar("Loss/Episode", loss.item(), i_episode)
        ########## END OF YOUR CODE ##########

        # check if we have "solved" the cart pole problem, use 120 as the threshold in LunarLander-v2
        if ewma_reward > env.spec.reward_threshold:
            if not os.path.isdir("./preTrained"):
                os.mkdir("./preTrained")
            torch.save(model.state_dict(), './preTrained/LunarLander_GAE_{}.pth'.format(experiment))
            print("Solved! Running reward is now {} and "
                  "the last episode runs to {} time steps!".format(ewma_reward, t))
            break


def test(name, env_name, n_episodes=10):
    """
        Test the learned model (no change needed)
    """     
    model = Policy()
    model.load_state_dict(torch.load('./preTrained/{}'.format(name)))
    env = gym.make(env_name, render_mode='human')
    max_episode_len = 10000
    
    for i_episode in range(1, n_episodes+1):
        state, _ = env.reset()
        running_reward = 0
        for t in range(max_episode_len+1):
            action = model.select_action(state)
            state, reward, terminations, truncations, _ = env.step(action)
            done = np.logical_or(terminations, truncations)
            running_reward += reward
            if done:
                break
        print('Episode {}\tReward: {}'.format(i_episode, running_reward))
    env.close()
    

if __name__ == '__main__':
    parser = argparse.ArgumentParser("Reinforce with GAE")
    parser.add_argument("--experiment", type=str, default="1", help="Experiment number")
    parser.add_argument("--lr", type=float, default=0.001, help="Learning rate init")
    parser.add_argument("--gamma", type=float, default=0.999, help="Discount factor")
    parser.add_argument("--gae_lambda", type=float, default=0.99, help="Lambda for GAE")
    args = parser.parse_args()
    lr = args.lr
    experiment = args.experiment
    gamma = args.gamma
    lamda = args.lamda
    # Define a tensorboard writer
    writer = SummaryWriter(f"./tb_records/GAE_{experiment}")
    # For reproducibility, fix the random seed
    random_seed = 10  
    env_name = 'LunarLander-v3'
    env = gym.make(env_name)
    obs, _ = env.reset(seed=random_seed)
    torch.manual_seed(random_seed)  
    train(lr, writer, experiment, gamma, lamda)
    test(f'LunarLander_GAE_{experiment}.pth', env_name)
