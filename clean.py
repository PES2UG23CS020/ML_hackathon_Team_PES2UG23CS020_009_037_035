import os

INPUT_FILE = 'corpus.txt'
OUTPUT_FILE = 'corpus_clean.txt'

def clean_corpus(input_path, output_path):
    """
    Reads the corpus, cleans it, and writes to a new file.
    
    Cleaning steps:
    1. Converts all words to lowercase.
    2. Removes leading/trailing whitespace.
    3. Removes any word that contains non-alphabetic characters (e.g., spaces, hyphens).
    4. Removes all duplicate words.
    """
    print(f"Starting to clean '{input_path}'...")
    
    # Using a set will automatically handle duplicates
    # and provides fast lookups.
    clean_words = set()
    
    total_lines_read = 0
    invalid_entries = 0
    
    try:
        with open(input_path, 'r') as f:
            for line in f:
                total_lines_read += 1
                
                # 1. Strip whitespace and convert to lower
                word = line.strip().lower()
                
                # 2. Check if the word is not empty and is purely alphabetic
                #    This .isalpha() check handily filters out:
                #    - Empty strings
                #    - Strings with spaces
                #    - Strings with punctuation or numbers
                if word and word.isalpha():
                    clean_words.add(word)
                else:
                    if word: # Don't count empty lines as "invalid"
                        print(f"    - Removing invalid entry: '{line.strip()}'")
                    invalid_entries += 1

        print(f"\nRead {total_lines_read} total lines.")
        print(f"Removed {invalid_entries} invalid entries (non-alphabetic or empty).")
        
        # The number of duplicates removed will be (total_lines_read - invalid_entries - len(clean_words))
        duplicates_removed = total_lines_read - invalid_entries - len(clean_words)
        print(f"Removed {duplicates_removed} duplicate entries.")
        
        # 3. Write the cleaned, unique words to the output file
        with open(output_path, 'w') as f:
            # Sort the words for a consistent, ordered list
            for word in sorted(list(clean_words)):
                f.write(word + '\n')
                
        print(f"\nSuccessfully saved {len(clean_words)} unique, clean words to '{output_path}'.")
        print("Cleaning complete.")

    except FileNotFoundError:
        print(f"Error: The file '{input_path}' was not found.")
        print("Please make sure 'corpus.txt' is in the correct directory.")

# --- Main execution ---
if __name__ == "__main__":
    clean_corpus(INPUT_FILE, OUTPUT_FILE)