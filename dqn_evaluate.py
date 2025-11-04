import numpy as np
import string
import json
import os
from collections import defaultdict, deque
from tqdm import tqdm
import torch
import torch.nn as nn
import torch.nn.functional as F

# --- Configuration ---
TEST = 'test.txt'
AGENT_MODEL_FILE = 'dqn_agent.pth' # The new agent file
NUM_EVAL_GAMES = 2000

ALPHABET = list(string.ascii_lowercase)
ACTION_MAP = {i: char for i, char in enumerate(ALPHABET)}
ACTION_MAP_REV = {char: i for i, char in enumerate(ALPHABET)}
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# --- 1. Helper Functions ---
def load_clean_corpus(file_path):
    try:
        with open(file_path, 'r') as f:
            words = [line.strip() for line in f if line.strip()]
        return words
    except FileNotFoundError:
        print(f"Error: Clean corpus file '{file_path}' not found.")
        return []

def group_words_by_length(words):
    word_groups = defaultdict(list)
    max_len = 0
    for word in words:
        word_len = len(word)
        word_groups[word_len].append(word)
        if word_len > max_len:
            max_len = word_len
    return word_groups, max_len

# --- 2. Filter Oracle Class ---
# (Identical to the one in dqn_train.py)
class FilterOracle:
    def __init__(self, word_list):
        self.word_groups, self.max_len = group_words_by_length(word_list)
        self.alphabet = list(string.ascii_lowercase)
        self.char_to_int = {char: i for i, char in enumerate(self.alphabet)}
        self.int_to_char = {i: char for i, char in self.char_to_int.items()}
        self.fallback_probs = self._calculate_fallback(word_list)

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
                    prob_vector = np.copy(self.fallback_probs)
            else:
                prob_vector = np.copy(self.fallback_probs)
        for letter in guessed_letters:
            if letter in self.char_to_int:
                prob_vector[self.char_to_int[letter]] = 0.0
        for letter in masked_word:
            if letter in self.char_to_int:
                prob_vector[self.char_to_int[letter]] = 0.0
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

# --- 3. Hangman Environment Class (Refactored) ---
# (Identical to the one in dqn_train.py)
class HangmanEnv:
    def __init__(self, word_list, oracle, max_wrong_guesses=6):
        self.all_words = word_list
        self.oracle = oracle
        self.max_len = oracle.max_len
        self.max_wrong_guesses = max_wrong_guesses
        self.action_space_size = 26
        self.mask_vec_size = (self.max_len * 27)
        self.guessed_vec_size = 26
        self.hmm_vec_size = 26
        self.lives_vec_size = 1
        self.state_size = self.mask_vec_size + self.guessed_vec_size + self.hmm_vec_size + self.lives_vec_size
        self.char_to_onehot_idx = {char: i for i, char in enumerate(string.ascii_lowercase)}
        self.char_to_onehot_idx['_'] = 26
        self.secret_word = ""
        self.masked_word = []
        self.lives_left = 0
        self.guessed_letters = set()
        self.game_over = False
        self.total_wrong_guesses = 0
        self.total_repeated_guesses = 0

    def _get_state(self):
        mask_vec = np.zeros(self.mask_vec_size)
        for i, char in enumerate(self.masked_word):
            idx = self.char_to_onehot_idx[char]
            mask_vec[(i * 27) + idx] = 1.0
        guessed_vec = np.zeros(self.guessed_vec_size)
        for char in self.guessed_letters:
            if char in self.char_to_onehot_idx:
                guessed_vec[self.char_to_onehot_idx[char]] = 1.0
        hmm_probs = self.oracle.get_letter_probabilities(
            self.masked_word, 
            self.guessed_letters
        )
        lives_vec = np.array([self.lives_left / self.max_wrong_guesses])
        state_vector = np.concatenate([mask_vec, guessed_vec, hmm_probs, lives_vec])
        info = {'hmm_probs': hmm_probs, 'guessed': self.guessed_letters}
        return state_vector, info

    def reset(self):
        self.secret_word = np.random.choice(self.all_words)
        self.masked_word = ["_"] * len(self.secret_word)
        self.lives_left = self.max_wrong_guesses
        self.guessed_letters = set()
        self.game_over = False
        self.total_wrong_guesses = 0
        self.total_repeated_guesses = 0
        return self._get_state()

    def step(self, action_int):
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
        if "_" not in self.masked_word:
            self.game_over = True
            reward = 50
            info_status['status'] = 'win'
        elif self.lives_left <= 0:
            self.game_over = True
            reward = -50
            info_status['status'] = 'lose'
        next_state, next_info = self._get_state()
        next_info.update(info_status)
        return next_state, reward, self.game_over, next_info

# --- 4. DQN Model (Needed for loading) ---
class DQN(nn.Module):
    def __init__(self, n_observations, n_actions):
        super(DQN, self).__init__()
        self.layer1 = nn.Linear(n_observations, 256)
        self.layer2 = nn.Linear(256, 256)
        self.layer3 = nn.Linear(256, n_actions)

    def forward(self, x):
        x = F.relu(self.layer1(x))
        x = F.relu(self.layer2(x))
        return self.layer3(x)

# --- 5. Main Evaluation Loop ---
if __name__ == "__main__":
    
    # --- Initialization ---
    words = load_clean_corpus(TEST)
    if not words:
        exit()
        
    print("\n--- Initializing Environment and DQN Agent for EVALUATION ---")
    oracle = FilterOracle(words)
    env = HangmanEnv(words, oracle)
    
    # Load the trained policy network
    try:
        policy_net = DQN(env.state_size, env.action_space_size).to(DEVICE)
        policy_net.load_state_dict(torch.load(AGENT_MODEL_FILE, map_location=DEVICE))
        policy_net.eval() # Set network to evaluation mode (turns off dropout, etc.)
        print(f"Successfully loaded trained DQN model from '{AGENT_MODEL_FILE}'")
    except FileNotFoundError:
        print(f"Error: Could not find agent model at '{AGENT_MODEL_FILE}'")
        exit()

    # --- Evaluation ---
    total_wins = 0
    total_wrong_guesses_overall = 0
    total_repeated_guesses_overall = 0
    
    # HMM/Oracle weight (can be tuned, but 1.0 is a good start)
    hmm_weight = 1.0 
    
    print(f"\n--- Running Final Evaluation for {NUM_EVAL_GAMES} Games ---")
    
    for game in tqdm(range(NUM_EVAL_GAMES)):
        state, info = env.reset()
        done = False
        
        while not done:
            # --- PURE EXPLOITATION (Epsilon = 0) ---
            with torch.no_grad():
                # 1. Get Q-values from the DQN
                state_tensor = torch.tensor(state, dtype=torch.float32, device=DEVICE).unsqueeze(0)
                q_values = policy_net(state_tensor)
                
                # 2. Get "oracle" probabilities
                hmm_probs = torch.tensor(info['hmm_probs'], dtype=torch.float32, device=DEVICE)
                
                # 3. Combine them
                action_scores = q_values + (hmm_probs * hmm_weight)
                
                # 4. Invalidate guessed actions
                for i in range(env.action_space_size):
                    if ACTION_MAP[i] in info['guessed']:
                        action_scores[0, i] = -float('inf')
                
                # 5. Choose the best action
                action = action_scores.max(1).indices.item()
            
            # Environment executes the action
            next_state, reward, done, info = env.step(action)
            
            # No learning
            state = next_state
        
        # Game is finished
        if info['status'] == 'win':
            total_wins += 1
            
        total_wrong_guesses_overall += env.total_wrong_guesses
        total_repeated_guesses_overall += env.total_repeated_guesses

    print("\n--- Evaluation Complete ---")
    
    # --- Calculate Final Score (from Problem_Statement.pdf) ---
    success_rate = total_wins / NUM_EVAL_GAMES
    
    score_from_wins = success_rate * 2000
    penalty_wrong = total_wrong_guesses_overall * 5
    penalty_repeated = total_repeated_guesses_overall * 2
    
    final_score = score_from_wins - penalty_wrong - penalty_repeated
    
    # --- Print Final Report ---
    print("\n\n--- HACKATHON FINAL RESULTS (DQN + Filter Oracle) ---")
    print("---------------------------------")
    print(f"Total Games Played: {NUM_EVAL_GAMES}")
    print(f"Total Wins:         {total_wins}")
    print(f"Success Rate:       {success_rate * 100:.2f}%")
    print("---------------------------------")
    print(f"Total Wrong Guesses:    {total_wrong_guesses_overall}")
    print(f"Avg. Wrong Guesses:   {total_wrong_guesses_overall / NUM_EVAL_GAMES:.2f} (per game)")
    print("---------------------------------")
    print(f"Total Repeated Guesses: {total_repeated_guesses_overall}")
    print(f"Avg. Repeated Guesses:  {total_repeated_guesses_overall / NUM_EVAL_GAMES:.2f} (per game)")
    print("---------------------------------")
    print(f"\n--- SCORING CALCULATION ---")
    print(f"  Score from Wins    (Success Rate * 2000):  +{score_from_wins:.2f}")
    print(f"  Penalty from Wrong (Total Wrong * 5):     -{penalty_wrong:.2f}")
    print(f"  Penalty from Repeats (Total Repeats * 2): -{penalty_repeated:.2f}")
    print("---------------------------------")
    print(f"  FINAL SCORE: {final_score:.2f}")
    print("---------------------------------")