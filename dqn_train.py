import numpy as np
import string
import json
import joblib
import os
import random
import math
from collections import defaultdict, deque
from hmmlearn.hmm import CategoricalHMM
from tqdm import tqdm
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F

# --- Configuration ---
CLEAN_CORPUS_FILE = 'corpus_clean.txt'
ALPHABET = list(string.ascii_lowercase)
ACTION_MAP = {i: char for i, char in enumerate(ALPHABET)}
ACTION_MAP_REV = {char: i for i, char in enumerate(ALPHABET)}

# Use GPU if available, otherwise CPU
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {DEVICE}")

# --- 1. Helper Functions ---

def load_clean_corpus(file_path):
    """Loads the cleaned word list from the file."""
    try:
        with open(file_path, 'r') as f:
            words = [line.strip() for line in f if line.strip()]
        print(f"Loaded {len(words)} clean words from '{file_path}'.")
        return words
    except FileNotFoundError:
        print(f"Error: Clean corpus file '{file_path}' not found.")
        return []

def group_words_by_length(words):
    """Groups words into a dictionary based on their length."""
    word_groups = defaultdict(list)
    max_len = 0
    for word in words:
        word_len = len(word)
        word_groups[word_len].append(word)
        if word_len > max_len:
            max_len = word_len
    print(f"Words grouped by length. Max length found: {max_len}")
    return word_groups, max_len

# --- 2. NEW Filter Oracle Class (Improvement 1) ---
class FilterOracle:
    def __init__(self, word_list):
        print("Loading Filter Oracle...")
        self.word_groups, self.max_len = group_words_by_length(word_list)
        self.alphabet = list(string.ascii_lowercase)
        self.char_to_int = {char: i for i, char in enumerate(self.alphabet)}
        self.int_to_char = {i: char for i, char in self.char_to_int.items()}
        
        self.fallback_probs = self._calculate_fallback(word_list)
        print(f"Oracle loaded. Word groups: {len(self.word_groups)}")

    def _calculate_fallback(self, word_list):
        all_text = "".join(word_list)
        total_letters = len(all_text)
        letter_counts = defaultdict(int)
        for char in all_text:
            letter_counts[char] += 1
            
        prob_vector = np.zeros(len(self.alphabet))
        for char, count in letter_counts.items():
            if char in self.char_to_int:
                prob_vector[self.char_to_int[char]] = count / total_letters
        return prob_vector

    def _matches_pattern(self, word, masked_word_tuple, guessed_letters):
        for i, mask_char in enumerate(masked_word_tuple):
            word_char = word[i]
            if mask_char == '_':
                if word_char in guessed_letters:
                    return False
            else:
                if word_char != mask_char:
                    return False
        return True

    def get_letter_probabilities(self, masked_word, guessed_letters):
        word_length = len(masked_word)
        masked_word_tuple = tuple(masked_word)
        
        word_list = self.word_groups.get(word_length, [])
        if not word_list:
            prob_vector = np.copy(self.fallback_probs)
        else:
            candidates = [w for w in word_list if self._matches_pattern(w, masked_word_tuple, guessed_letters)]
            prob_vector = np.zeros(len(self.alphabet))
            
            if candidates:
                blank_indices = [i for i, char in enumerate(masked_word) if char == '_']
                letter_counts = defaultdict(int)
                total_letters_in_blanks = 0
                
                for word in candidates:
                    for i in blank_indices:
                        letter_counts[word[i]] += 1
                        total_letters_in_blanks += 1
                
                if total_letters_in_blanks > 0:
                    for char, count in letter_counts.items():
                        prob_vector[self.char_to_int[char]] = count / total_letters_in_blanks
                else:
                    prob_vector = np.copy(self.fallback_probs) # No info, use fallback
            else:
                prob_vector = np.copy(self.fallback_probs) # No candidates, use fallback

        # Mask out guessed/known letters from the final vector
        for letter in guessed_letters:
            if letter in self.char_to_int:
                prob_vector[self.char_to_int[letter]] = 0.0
        for letter in masked_word:
            if letter in self.char_to_int:
                prob_vector[self.char_to_int[letter]] = 0.0

        # Final normalization
        final_sum = prob_vector.sum()
        if final_sum > 0:
            prob_vector = prob_vector / final_sum
        else:
            for i in range(len(self.alphabet)):
                if self.int_to_char[i] not in guessed_letters and self.int_to_char[i] not in masked_word:
                    prob_vector[i] = 1.0
            final_sum = prob_vector.sum()
            if final_sum > 0:
                prob_vector = prob_vector / final_sum

        return prob_vector

# --- 3. Hangman Environment Class (Refactored for DQN) ---
class HangmanEnv:
    def __init__(self, word_list, oracle, max_wrong_guesses=6):
        self.all_words = word_list
        self.oracle = oracle
        self.max_len = oracle.max_len # Get max_len from oracle
        self.max_wrong_guesses = max_wrong_guesses
        self.action_space_size = 26
        
        # State vector size:
        # 1. Masked word: one-hot, 27 categories (a-z + '_'), padded to max_len
        self.mask_vec_size = (self.max_len * 27)
        # 2. Guessed letters: binary
        self.guessed_vec_size = 26
        # 3. HMM probabilities: float
        self.hmm_vec_size = 26
        # 4. Lives left: float
        self.lives_vec_size = 1
        
        self.state_size = self.mask_vec_size + self.guessed_vec_size + self.hmm_vec_size + self.lives_vec_size
        
        self.char_to_onehot_idx = {char: i for i, char in enumerate(string.ascii_lowercase)}
        self.char_to_onehot_idx['_'] = 26 # '_' is the 27th category
        
        # Game state variables
        self.secret_word = ""
        self.masked_word = []
        self.lives_left = 0
        self.guessed_letters = set()
        self.game_over = False
        self.total_wrong_guesses = 0
        self.total_repeated_guesses = 0

    def _get_state(self):
        """
        Returns the state as a single flat numpy vector.
        """
        # 1. Masked Word Vector (One-Hot)
        mask_vec = np.zeros(self.mask_vec_size)
        for i, char in enumerate(self.masked_word):
            idx = self.char_to_onehot_idx[char]
            mask_vec[(i * 27) + idx] = 1.0
        
        # 2. Guessed Letters Vector (Binary)
        guessed_vec = np.zeros(self.guessed_vec_size)
        for char in self.guessed_letters:
            if char in self.char_to_onehot_idx:
                guessed_vec[self.char_to_onehot_idx[char]] = 1.0
                
        # 3. HMM (Oracle) Probabilities
        hmm_probs = self.oracle.get_letter_probabilities(
            self.masked_word, 
            self.guessed_letters
        )
        
        # 4. Lives Left (Normalized)
        lives_vec = np.array([self.lives_left / self.max_wrong_guesses])
        
        # Concatenate all into one flat state vector
        state_vector = np.concatenate([mask_vec, guessed_vec, hmm_probs, lives_vec])
        
        # The 'info' dict is still useful for the agent's policy
        info = {'hmm_probs': hmm_probs, 'guessed': self.guessed_letters}
        
        return state_vector, info

    def reset(self):
        """Starts a new game."""
        self.secret_word = np.random.choice(self.all_words)
        self.masked_word = ["_"] * len(self.secret_word)
        self.lives_left = self.max_wrong_guesses
        self.guessed_letters = set()
        self.game_over = False
        self.total_wrong_guesses = 0
        self.total_repeated_guesses = 0
        
        return self._get_state()

    def step(self, action_int):
        """Takes an action (guessing a letter) and updates the game."""
        if self.game_over:
            raise Exception("Game is over. Call reset() to start a new game.")

        action_char = ACTION_MAP[action_int]
        reward = 0
        info_status = {}

        if action_char in self.guessed_letters:
            reward = -2
            self.total_repeated_guesses += 1
            info_status = {'status': 'repeated_guess', 'correct': False}
        
        elif action_char in self.secret_word:
            reward = 1
            for i, char in enumerate(self.secret_word):
                if char == action_char:
                    self.masked_word[i] = action_char
            self.guessed_letters.add(action_char)
            info_status = {'status': 'in_progress', 'correct': True}

        else:
            reward = -5
            self.lives_left -= 1
            self.total_wrong_guesses += 1
            self.guessed_letters.add(action_char)
            info_status = {'status': 'in_progress', 'correct': False}

        # Check for game end conditions
        if "_" not in self.masked_word:
            self.game_over = True
            reward = 50 # Large win reward
            info_status['status'] = 'win'

        elif self.lives_left <= 0:
            self.game_over = True
            reward = -50 # Large lose penalty
            info_status['status'] = 'lose'

        next_state, next_info = self._get_state()
        next_info.update(info_status) # Add game status to the info dict
        return next_state, reward, self.game_over, next_info

# --- 4. DQN Model and Replay Memory (Improvement 2) ---

class ReplayMemory:
    """A simple Replay Buffer to store and sample experiences."""
    def __init__(self, capacity):
        self.memory = deque([], maxlen=capacity)

    def push(self, state, action, reward, next_state, done):
        """Save an experience."""
        # Note: action is now an int, not a tensor
        self.memory.append((state, action, reward, next_state, done))

    def sample(self, batch_size):
        """Sample a batch of experiences."""
        return random.sample(self.memory, batch_size)

    def __len__(self):
        return len(self.memory)

class DQN(nn.Module):
    """The Neural Network for approximating Q-values."""
    def __init__(self, n_observations, n_actions):
        super(DQN, self).__init__()
        self.layer1 = nn.Linear(n_observations, 256)
        self.layer2 = nn.Linear(256, 256)
        self.layer3 = nn.Linear(256, n_actions)

    def forward(self, x):
        x = F.relu(self.layer1(x))
        x = F.relu(self.layer2(x))
        return self.layer3(x)

# --- 5. DQN Agent Class (Improvement 2) ---

class DQNAgent:
    def __init__(self, state_size, action_size, hmm_weight=1.0):
        self.state_size = state_size
        self.action_size = action_size
        self.hmm_weight = hmm_weight # How much to trust the Oracle
        
        # Hyperparameters
        self.BATCH_SIZE = 128
        self.GAMMA = 0.99 # Discount factor
        self.EPS_START = 0.9
        self.EPS_END = 0.05
        self.EPS_DECAY = 75000 # Higher = slower decay
        self.TAU = 0.005 # Target network update rate
        self.LR = 1e-4 # Learning rate
        
        self.policy_net = DQN(state_size, action_size).to(DEVICE)
        self.target_net = DQN(state_size, action_size).to(DEVICE)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        
        self.optimizer = optim.AdamW(self.policy_net.parameters(), lr=self.LR, amsgrad=True)
        self.memory = ReplayMemory(10000)
        self.steps_done = 0
        print("DQN Agent initialized.")

    def choose_action(self, state, info):
        """Choose action with epsilon-greedy + HMM heuristic."""
        
        # 1. Get epsilon (exploration rate)
        self.epsilon = self.EPS_END + (self.EPS_START - self.EPS_END) * \
                       math.exp(-1. * self.steps_done / self.EPS_DECAY)
        self.steps_done += 1
        
        # --- Exploration ---
        if random.random() < self.epsilon:
            # Choose a random valid action
            guessed_letters = info['guessed']
            possible_actions = [i for i in range(self.action_size) if ACTION_MAP[i] not in guessed_letters]
            if not possible_actions:
                return torch.tensor([[0]], device=DEVICE, dtype=torch.long) # Failsafe
            action = random.choice(possible_actions)
            return torch.tensor([[action]], device=DEVICE, dtype=torch.long)
        
        # --- Exploitation ---
        else:
            with torch.no_grad():
                # Get learned Q-values from the network
                state_tensor = torch.tensor(state, dtype=torch.float32, device=DEVICE).unsqueeze(0)
                q_values = self.policy_net(state_tensor)
                
                # Get "oracle" probabilities from the HMM
                hmm_probs = torch.tensor(info['hmm_probs'], dtype=torch.float32, device=DEVICE)
                
                # Combine learned strategy + oracle intuition
                action_scores = q_values + (hmm_probs * self.hmm_weight)
                
                # Invalidate any actions that have already been guessed
                for i in range(self.action_size):
                    if ACTION_MAP[i] in info['guessed']:
                        action_scores[0, i] = -float('inf')
                
                # Choose the action with the highest combined score
                return action_scores.max(1).indices.view(1, 1)

    def learn(self):
        """Train the policy network on a batch of experiences."""
        if len(self.memory) < self.BATCH_SIZE:
            return # Not enough memories to train yet

        # Sample a batch from memory
        transitions = self.memory.sample(self.BATCH_SIZE)
        # Transpose the batch
        batch = list(zip(*transitions))

        # Convert to tensors
        state_batch = torch.tensor(np.array(batch[0]), dtype=torch.float32, device=DEVICE)
        
        # *** --- THIS IS THE FIX (Line 372) --- ***
        # batch[1] is now a tuple of ints, e.g., (5, 1, 12, ...)
        # np.array(batch[1]) -> [5, 1, 12, ...] (shape [128])
        # .unsqueeze(1) -> [[5], [1], [12], ...] (shape [128, 1])
        action_batch = torch.tensor(np.array(batch[1]), dtype=torch.long, device=DEVICE).unsqueeze(1)
        # *** --- END OF FIX --- ***
        
        reward_batch = torch.tensor(np.array(batch[2]), dtype=torch.float32, device=DEVICE)
        next_state_batch = torch.tensor(np.array(batch[3]), dtype=torch.float32, device=DEVICE)
        done_batch = torch.tensor(np.array(batch[4]), dtype=torch.float32, device=DEVICE)

        # 1. Get Q(s_t, a)
        #    These are the Q-values the policy_net *predicted* for the actions we *actually took*.
        state_action_values = self.policy_net(state_batch).gather(1, action_batch)

        # 2. Get V(s_{t+1}) = max_a Q(s_{t+1}, a)
        #    These are the *target* values for the next state.
        with torch.no_grad():
            next_state_values = self.target_net(next_state_batch).max(1).values
        
        # Compute the expected Q values (the "target")
        # Q_target = reward + gamma * V(s_{t+1})
        # If the game was 'done', the next_state_value is 0.
        expected_state_action_values = (next_state_values * self.GAMMA * (1.0 - done_batch)) + reward_batch

        # 3. Compute Loss
        # Huber loss is recommended for DQNs
        criterion = nn.SmoothL1Loss()
        loss = criterion(state_action_values, expected_state_action_values.unsqueeze(1))

        # 4. Optimize the model
        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_value_(self.policy_net.parameters(), 100) # Clip gradients
        self.optimizer.step()

        # 5. Soft update the target network
        target_net_state_dict = self.target_net.state_dict()
        policy_net_state_dict = self.policy_net.state_dict()
        for key in policy_net_state_dict:
            target_net_state_dict[key] = policy_net_state_dict[key]*self.TAU + target_net_state_dict[key]*(1-self.TAU)
        self.target_net.load_state_dict(target_net_state_dict)

# --- 6. Main Training Loop ---

if __name__ == "__main__":
    
    # --- Initialization ---
    words = load_clean_corpus(CLEAN_CORPUS_FILE)
    if not words:
        exit()
        
    oracle = FilterOracle(words)
    env = HangmanEnv(words, oracle)
    agent = DQNAgent(state_size=env.state_size, action_size=env.action_space_size, hmm_weight=3.0)

    # --- Training Parameters ---
    NUM_EPISODES = 50000 # 50k is a good start, 100k+ is better
    PRINT_EVERY = 1000
    
    episode_rewards = []
    episode_wins = []
    epsilon_values = []
    
    print(f"\n--- Starting DQN Training for {NUM_EPISODES} Episodes ---")
    
    for episode in tqdm(range(1, NUM_EPISODES + 1)):
        state, info = env.reset()
        done = False
        current_episode_reward = 0
        
        while not done:
            # 1. Agent chooses an action
            action_tensor = agent.choose_action(state, info)
            action = action_tensor.item()
            
            # 2. Environment executes the action
            next_state, reward, done, info = env.step(action)
            
            # 3. Store experience in memory
            
            # *** --- THIS IS THE FIX (Line 446) --- ***
            # Push the scalar `action` instead of the `action_tensor`
            agent.memory.push(state, action, reward, next_state, done)
            # *** --- END OF FIX --- ***
            
            # 4. Move to next state
            state = next_state
            
            # 5. Perform one step of optimization (on the policy network)
            agent.learn()
            
            current_episode_reward += reward

        # Episode finished
        episode_rewards.append(current_episode_reward)
        episode_wins.append(1 if info['status'] == 'win' else 0)
        epsilon_values.append(agent.epsilon)
        
        # Print progress
        if episode % PRINT_EVERY == 0:
            avg_reward = np.mean(episode_rewards[-PRINT_EVERY:])
            win_rate = np.mean(episode_wins[-PRINT_EVERY:]) * 100
            print(f"\nEpisode: {episode}/{NUM_EPISODES}")
            print(f"  Avg. Reward (last {PRINT_EVERY}): {avg_reward:.2f}")
            print(f"  Win Rate (last {PRINT_EVERY}): {win_rate:.1f}%")
            print(f"  Current Epsilon: {agent.epsilon:.4f}")
            print(f"  Memory Size: {len(agent.memory)}")

    print("\n--- Training Finished ---")
    
    # Save the trained agent's "brain"
    torch.save(agent.policy_net.state_dict(), 'dqn_agent.pth')
    print("Saved 'dqn_agent.pth'")
    
    # --- Plotting Results ---
    print("Generating learning plots...")
    
    def moving_average(data, window_size):
        return np.convolve(data, np.ones(window_size), 'valid') / window_size
    window = 1000 # Use 1000-episode moving average

    # Plot 1: Reward
    plt.figure(figsize=(12, 6))
    plt.plot(moving_average(episode_rewards, window))
    plt.title(f'DQN Learning: Moving Avg. Reward (Window={window})')
    plt.xlabel('Episode')
    plt.ylabel('Average Reward')
    plt.savefig('dqn_learning_curve_reward.png')
    print("Saved 'dqn_learning_curve_reward.png'")
    
    # Plot 2: Win Rate
    plt.figure(figsize=(12, 6))
    plt.plot(moving_average(episode_wins, window) * 100)
    plt.title(f'DQN Learning: Moving Avg. Win Rate (Window={window})')
    plt.xlabel('Episode')
    plt.ylabel('Win Rate (%)')
    plt.savefig('dqn_learning_curve_winrate.png')
    print("Saved 'dqn_learning_curve_winrate.png'")
    
    # Plot 3: Epsilon
    plt.figure(figsize=(12, 6))
    plt.plot(epsilon_values)
    plt.title('Epsilon (Exploration Rate) Decay')
    plt.xlabel('Episode')
    plt.ylabel('Epsilon Value')
    plt.savefig('dqn_epsilon_decay.png')
    print("Saved 'dqn_epsilon_decay.png'")

    print("\nScript complete. Ready for evaluation.")