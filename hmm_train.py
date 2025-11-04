import os
import numpy as np
import joblib  # Used for saving/loading models
import json
from collections import defaultdict, Counter
from hmmlearn.hmm import CategoricalHMM # <-- CORRECTED IMPORT

# --- Configuration ---
CLEAN_CORPUS_FILE = 'corpus_clean.txt'
MODEL_DIR = 'hmm_models'
ALPHABET = 'abcdefghijklmnopqrstuvwxyz'
MIN_SAMPLES_FOR_HMM = 100 # Minimum words needed to train a length-specific HMM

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
    for word in words:
        word_groups[len(word)].append(word)
    print("Words grouped by length.")
    return word_groups

def create_char_maps():
    """Creates mappings from characters to integers and vice-versa."""
    char_to_int = {char: i for i, char in enumerate(ALPHABET)}
    int_to_char = {i: char for i, char in enumerate(ALPHABET)}
    return char_to_int, int_to_char

def encode_words(word_list, char_to_int):
    """
    Converts a list of string words into the format required by hmmlearn:
    1. A single concatenated array (X) of all observations (letter indices).
    2. A list (lengths) of the length of each individual sequence.
    """
    sequences = []
    lengths = []
    
    for word in word_list:
        sequence = [char_to_int[char] for char in word if char in char_to_int]
        if sequence:
            sequences.append(sequence)
            lengths.append(len(sequence))
            
    # Concatenate all sequences into a single array
    # The data should be (n_samples, 1) as required by CategoricalHMM
    X = np.concatenate(sequences).reshape(-1, 1)
    
    return X, lengths

def calculate_fallback_model(words):
    """
    Calculates the overall letter frequency.
    This is used for word lengths with too little data to train a full HMM.
    """
    print("\nCalculating fallback frequency model...")
    all_text = "".join(words)
    total_letters = len(all_text)
    letter_counts = Counter(char for char in all_text if char in ALPHABET)
    
    # Store as probabilities
    letter_probabilities = {
        char: count / total_letters 
        for char, count in letter_counts.items()
    }
    
    # Save the fallback model
    fallback_path = os.path.join(MODEL_DIR, 'hmm_model_fallback.json')
    with open(fallback_path, 'w') as f:
        json.dump(letter_probabilities, f, indent=2)
    print(f"Saved fallback letter frequency model to '{fallback_path}'.")


# --- 2. Main Training Function ---

def train_hmms(word_list, word_groups, char_to_int):
    """
    Trains a separate HMM for each word length and saves it to a file.
    """
    if not os.path.exists(MODEL_DIR):
        os.makedirs(MODEL_DIR)
        print(f"Created directory: '{MODEL_DIR}'")

    # Save the character map
    map_path = os.path.join(MODEL_DIR, 'char_map.json')
    with open(map_path, 'w') as f:
        json.dump({'char_to_int': char_to_int}, f)
    print(f"Saved character map to '{map_path}'.")

    # Create the fallback model first
    calculate_fallback_model(word_list)

    print("\nStarting HMM training for data-rich word lengths...")
    n_states = len(ALPHABET) # 26 hidden states, one for each letter
    n_symbols = len(ALPHABET) # 26 possible emissions, 'a'-'z'
    
    for length, words in sorted(word_groups.items()):
        # *** NEW CHECK ***
        # Only train a model if we have enough data
        if len(words) < MIN_SAMPLES_FOR_HMM:
            print(f"Skipping length {length}: Not enough data ({len(words)} words). Will use fallback.")
            continue

        print(f"Training HMM for word length: {length} (using {len(words)} words)...")
        
        X, lengths = encode_words(words, char_to_int)
        
        # *** CORRECTED MODEL ***
        # 1. Use CategoricalHMM
        # 2. Specify n_features (the number of possible emission symbols)
        model = CategoricalHMM(
            n_components=n_states, 
            n_features=n_symbols, # <-- Tell the model there are 26 possible symbols
            random_state=42,
            n_iter=100,
            tol=1e-4,
            verbose=False,
            params="st", # Only train 's' (startprob) and 't' (transmat)
            init_params="st"
        )
        
        # This forces state 'a' (index 0) to emit 'a' (symbol 0), etc.
        # This logic is correct for CategoricalHMM
        model.emissionprob_ = np.identity(n_states)
        
        try:
            model.fit(X, lengths)
            model_filename = os.path.join(MODEL_DIR, f'hmm_model_len_{length}.pkl')
            joblib.dump(model, model_filename)
            print(f"  -> Successfully trained and saved to '{model_filename}'")
            
        except ValueError as e:
            # This might still fail if some letters never appear in a given length
            print(f"  -> FAILED to train model for length {length}. Error: {e}")

    print("\nAll HMM models trained and saved.")

# --- 3. Run the Script ---

if __name__ == "__main__":
    word_list = load_clean_corpus(CLEAN_CORPUS_FILE)
    if word_list:
        word_groups_by_length = group_words_by_length(word_list)
        char_map, int_map = create_char_maps()
        train_hmms(word_list, word_groups_by_length, char_map)