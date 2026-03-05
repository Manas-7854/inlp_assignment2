import nltk
from nltk.corpus import brown
from collections import Counter
import string
import numpy as np
from scipy.sparse import lil_matrix
from scipy.sparse.linalg import svds
import torch

def load_and_process_brown_corpus(min_freq=5):
    """
    Loads the Brown corpus, processes it, and creates vocabulary mappings.

    Args:
        min_freq (int): The minimum frequency for a word to be included in the vocabulary.

    Returns:
        tuple: A tuple containing:
            - word2id (dict): A dictionary mapping words to unique integer IDs.
            - id2word (dict): A dictionary mapping unique integer IDs to words.
            - corpus_ids (list): The processed corpus as a list of integer IDs.
    """
    # Download the Brown corpus if not already present
    try:
        nltk.data.find('corpora/brown')
    except nltk.downloader.DownloadError:
        nltk.download('brown')

    # 1. Load words and preprocess
    print("Loading and preprocessing Brown corpus...")
    # Create a translation table to remove punctuation
    translator = str.maketrans('', '', string.punctuation)
    
    words = brown.words()
    processed_tokens = [word.lower().translate(translator) for word in words]
    # Filter out any empty strings that might result from punctuation removal
    processed_tokens = [token for token in processed_tokens if token]
    print(f"Total tokens in corpus: {len(words)}")
    print(f"Total tokens after processing: {len(processed_tokens)}")

    # 2. Build vocabulary
    print("Building vocabulary...")
    word_counts = Counter(processed_tokens)
    # Keep only words that appear more than min_freq times
    vocabulary = [word for word, count in word_counts.items() if count > min_freq]
    
    # 3. Create word-to-ID and ID-to-word mappings
    word2id = {word: i for i, word in enumerate(vocabulary)}
    id2word = {i: word for i, word in enumerate(vocabulary)}
    
    print(f"Vocabulary size (words appearing > {min_freq} times): {len(vocabulary)}")

    # 4. Map the corpus to integers
    print("Mapping corpus to integer IDs...")
    corpus_ids = [word2id[word] for word in processed_tokens if word in word2id]
    
    print("Processing complete.")
    return word2id, id2word, corpus_ids

def build_cooccurrence_matrix_and_svd(corpus_ids, word2id, window_size=2, k=100):
    """
    Builds a co-occurrence matrix and factorizes it using SVD.

    Args:
        corpus_ids (list): The integer-mapped corpus.
        word2id (dict): A dictionary mapping words to unique integer IDs.
        window_size (int): The size of the sliding window.
        k (int): The dimension of the word embeddings.

    Returns:
        torch.Tensor: A dense word embedding matrix.
    """
    vocab_size = len(word2id)
    co_occurrence_matrix = lil_matrix((vocab_size, vocab_size), dtype=np.float32)

    print("Building co-occurrence matrix...")
    for i, target_word_id in enumerate(corpus_ids):
        for j in range(1, window_size + 1):
            # Context word after the target word
            if i + j < len(corpus_ids):
                context_word_id = corpus_ids[i + j]
                co_occurrence_matrix[target_word_id, context_word_id] += 1.0 / j
                co_occurrence_matrix[context_word_id, target_word_id] += 1.0 / j
    
    print("Factorizing matrix with SVD...")
    # We use the transpose for efficiency as svds works on the smaller dimension
    u, s, _ = svds(co_occurrence_matrix.asfptype(), k=k)
    
    # The word embeddings are in u
    word_embeddings = u * np.sqrt(s) # Or just u, depending on the desired properties
    
    return torch.from_numpy(word_embeddings)


if __name__ == "__main__":
    word_to_id, id_to_word, corpus = load_and_process_brown_corpus()

    print("\n--- Results ---")
    print(f"Vocabulary size: {len(word_to_id)}")
    
    # Print some sample mappings
    print("\nSample word-to-ID mappings:")
    sample_words = list(word_to_id.keys())[:5]
    for word in sample_words:
        print(f"'{word}': {word_to_id[word]}")

    print("\nSample ID-to-word mappings:")
    for i in range(5):
        print(f"{i}: '{id_to_word[i]}'")

    print(f"\nTotal tokens in the final integer-mapped corpus: {len(corpus)}")
    print(f"First 20 tokens of the mapped corpus: {corpus[:20]}")

    # Build co-occurrence matrix and get embeddings
    embeddings = build_cooccurrence_matrix_and_svd(corpus, word_to_id)
    
    # Save the embeddings
    torch.save(embeddings, "svd.pt")
    print("\nWord embeddings saved to svd.pt")
    print(f"Shape of the embedding matrix: {embeddings.shape}")
