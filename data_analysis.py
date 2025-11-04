import pandas as pd
import matplotlib.pyplot as plt
from collections import Counter
import string
import os

# --- Configuration ---
FILE_PATH = 'corpus.txt'
OUTPUT_DIR = 'analysis_results'
ALPHABET = string.ascii_lowercase

# --- Helper Functions ---

def load_words(file_path):
    """
    Loads words from the corpus file.
    It strips whitespace and converts to lowercase.
    """
    try:
        with open(file_path, 'r') as f:
            # Read all lines, strip whitespace, convert to lower,
            # and filter out any empty strings that might result.
            words = [line.strip().lower() for line in f if line.strip()]
        print(f"Successfully loaded {len(words)} words from {file_path}")
        return words
    except FileNotFoundError:
        print(f"Error: The file '{file_path}' was not found.")
        print("Please make sure 'corpus.txt' is in the same directory as this script.")
        return []

def plot_distribution(data, title, xlabel, ylabel, filename):
    """
    Generic plotting function for bar charts.
    """
    plt.figure(figsize=(12, 7))
    data.plot(kind='bar', color='skyblue', edgecolor='black')
    plt.title(title, fontsize=16)
    plt.xlabel(xlabel, fontsize=12)
    plt.ylabel(ylabel, fontsize=12)
    plt.grid(axis='y', linestyle='--', alpha=0.7)
    plt.tight_layout()
    
    # Save the plot to the output directory
    output_path = os.path.join(OUTPUT_DIR, filename)
    plt.savefig(output_path)
    print(f"Saved plot to '{output_path}'")
    plt.close()

# --- Analysis Functions ---

def analyze_basic_stats(words):
    """
    Prints basic statistics about the corpus.
    """
    print("\n--- 1. Basic Statistics ---")
    total_words = len(words)
    unique_words = len(set(words))
    
    print(f"Total words in corpus:  {total_words}")
    print(f"Unique words in corpus: {unique_words}")
    if total_words != unique_words:
        print(f"Duplicate words found:  {total_words - unique_words}")
    print("-" * 30)

def analyze_character_set(words):
    """
    Analyzes all unique characters present in the corpus.
    """
    print("\n--- 2. Character Set Analysis ---")
    all_text = "".join(words)
    char_counts = Counter(all_text)
    unique_chars = sorted(char_counts.keys())
    
    print(f"Total characters: {len(all_text)}")
    print(f"Unique characters (count: {len(unique_chars)}): {' '.join(unique_chars)}")
    
    # Check for any characters outside of 'a-z'
    non_alpha = [char for char in unique_chars if char not in ALPHABET]
    
    if not non_alpha:
        print("Corpus is clean: Contains only lowercase 'a-z' characters.")
    else:
        print(f"WARNING: Non-alphabetic characters found!")
        for char in non_alpha:
            print(f"  - Character '{char}' appears {char_counts[char]} times.")
    print("-" * 30)

def analyze_word_lengths(words):
    """
    Analyzes and plots the distribution of word lengths.
    """
    print("\n--- 3. Word Length Analysis ---")
    lengths = [len(w) for w in words]
    length_series = pd.Series(lengths)
    
    print("Descriptive Statistics for Word Length:")
    print(length_series.describe().to_string())
    
    # Plot the distribution
    length_dist = length_series.value_counts().sort_index()
    plot_distribution(
        data=length_dist,
        title='Word Length Distribution',
        xlabel='Word Length',
        ylabel='Frequency (Count)',
        filename='word_length_distribution.png'
    )
    print("-" * 30)
    return length_series.max()

def analyze_letter_frequency(words):
    """
    Analyzes and plots the overall frequency of each letter.
    """
    print("\n--- 4. Overall Letter Frequency ---")
    all_text = "".join(words)
    total_letters = len(all_text)
    
    # Count only alphabetic characters
    letter_counts = Counter(char for char in all_text if char in ALPHABET)
    
    print("Letter Frequency (Most to Least Common):")
    sorted_letters = letter_counts.most_common()
    
    for letter, count in sorted_letters:
        percentage = (count / total_letters) * 100
        print(f"  {letter}: {count:<7} ({percentage:.2f}%)")
    
    # Plot the distribution
    plot_data = pd.Series(letter_counts).reindex(list(ALPHABET), fill_value=0)
    plot_distribution(
        data=plot_data,
        title='Overall Letter Frequency',
        xlabel='Letter',
        ylabel='Total Count',
        filename='letter_frequency.png'
    )
    print("-" * 30)

def analyze_positional_frequency(words, max_len):
    """
    Analyzes the frequency of letters based on their position in a word.
    """
    print("\n--- 5. Positional Letter Frequency ---")
    
    # Initialize a dictionary of Counters, one for each position
    positional_freq = {i: Counter() for i in range(max_len)}
    
    for word in words:
        for i, char in enumerate(word):
            if char in ALPHABET:
                positional_freq[i][char] += 1
                
    print("Analysis complete. This data is crucial for an HMM.")
    print("Example: 5 most common letters at position 0 (first letter):")
    print(positional_freq[0].most_common(5))
    
    print("\nExample: 5 most common letters at position 1 (second letter):")
    print(positional_freq[1].most_common(5))
    
    # This data can be saved to a file (e.g., pickle or json) for your models
    # For now, we just print a sample.
    print("-" * 30)


# --- Main execution ---

def main():
    """
    Main function to run the complete corpus analysis.
    """
    print("Starting Hangman Corpus Analysis...")
    
    # Create output directory if it doesn't exist
    if not os.path.exists(OUTPUT_DIR):
        os.makedirs(OUTPUT_DIR)
        print(f"Created directory: '{OUTPUT_DIR}'")
        
    words = load_words(FILE_PATH)
    
    if not words:
        print("Analysis halted as no words were loaded.")
        return

    analyze_basic_stats(words)
    analyze_character_set(words)
    max_len = analyze_word_lengths(words)
    analyze_letter_frequency(words)
    analyze_positional_frequency(words, max_len)
    
    print("\n\nAnalysis complete. Check the 'analysis_results' folder for plots.")

if __name__ == "__main__":
    main()