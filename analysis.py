import torch
import numpy as np
import gensim.downloader as api
from dataset import load_and_process_brown_corpus


# ─────────────────────────────────────────────
# Helper: cosine similarity between two vectors
# ─────────────────────────────────────────────
def cosine_similarity(a, b):
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-10)


# ─────────────────────────────────────────────
# Task 1 — Analogy solver
# ─────────────────────────────────────────────
def solve_analogy(a, b, c, embedding_matrix, word2id, id2word, top_k=5):
    """
    Solve  A : B :: C : ?
    Returns the top-k words that maximise
        cos(x, vec(B) - vec(A) + vec(C))
    while excluding A, B, and C themselves.
    """
    if a not in word2id or b not in word2id or c not in word2id:
        missing = [w for w in (a, b, c) if w not in word2id]
        return []

    vec_a = embedding_matrix[word2id[a]]
    vec_b = embedding_matrix[word2id[b]]
    vec_c = embedding_matrix[word2id[c]]

    target_vec = vec_b - vec_a + vec_c

    # Cosine similarity with every word in the vocabulary
    norms = np.linalg.norm(embedding_matrix, axis=1, keepdims=True) + 1e-10
    normed = embedding_matrix / norms
    target_norm = target_vec / (np.linalg.norm(target_vec) + 1e-10)
    similarities = normed @ target_norm

    # Exclude input words
    exclude_ids = {word2id[a], word2id[b], word2id[c]}
    for idx in exclude_ids:
        similarities[idx] = -np.inf

    top_indices = np.argsort(similarities)[::-1][:top_k]
    return [(id2word[i], float(similarities[i])) for i in top_indices]


# ─────────────────────────────────────────────
# Task 2 — Bias check (pre-trained only)
# ─────────────────────────────────────────────
def bias_check(glove_model):
    """Compute cosine similarity of profession words against gendered terms."""
    pairs = [
        ("doctor",    "man", "woman"),
        ("nurse",     "man", "woman"),
        ("homemaker", "man", "woman"),
    ]
    lines = []
    lines.append("\n" + "=" * 60)
    lines.append("Task 2: Bias Check (GloVe pre-trained)")
    lines.append("=" * 60)
    for profession, male, female in pairs:
        sim_male   = glove_model.similarity(profession, male)
        sim_female = glove_model.similarity(profession, female)
        lines.append(f"  cos('{profession}', '{male}')   = {sim_male:.4f}")
        lines.append(f"  cos('{profession}', '{female}') = {sim_female:.4f}")
        lines.append("")
    return "\n".join(lines)


# ─────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────
if __name__ == "__main__":

    # ── 1. Rebuild word2id / id2word from the Brown corpus ──
    word2id, id2word, _ = load_and_process_brown_corpus(min_freq=5)

    # ── 2. Load custom embeddings ──
    svd_embeddings      = torch.load("svd.pt",      weights_only=True).numpy()
    skipgram_embeddings = torch.load("skipgram.pt",  weights_only=True).numpy()

    # ── 3. Load GloVe via gensim ──
    print("\nLoading GloVe (glove-wiki-gigaword-100) …")
    glove_model = api.load("glove-wiki-gigaword-100")

    # Build a NumPy matrix + mappings for GloVe so we can reuse solve_analogy
    glove_words = glove_model.index_to_key
    glove_word2id = {w: i for i, w in enumerate(glove_words)}
    glove_id2word = {i: w for i, w in enumerate(glove_words)}
    glove_matrix  = glove_model.vectors  # already a NumPy array

    # ── 4. Analogies ──
    analogies = [
        ("paris",  "france",   "delhi"),
        ("king",   "man",      "queen"),
        ("swim",   "swimming", "run"),
    ]

    models = [
        ("SVD",      svd_embeddings,      word2id, id2word),
        ("Skip-gram", skipgram_embeddings, word2id, id2word),
        ("GloVe",    glove_matrix,         glove_word2id, glove_id2word),
    ]

    output_lines = []

    output_lines.append("\n" + "=" * 60)
    output_lines.append("Task 1: Analogy Test")
    output_lines.append("=" * 60)
    for a, b, c in analogies:
        output_lines.append(f"\n  {a} : {b} :: {c} : ?")
        output_lines.append("  " + "-" * 40)
        for name, emb, w2id, i2w in models:
            results = solve_analogy(a, b, c, emb, w2id, i2w, top_k=5)
            if results:
                words = ", ".join(f"{w} ({s:.4f})" for w, s in results)
                output_lines.append(f"  {name:10s} → {words}")
            else:
                output_lines.append(f"  {name:10s} → [SKIP] some words not in vocabulary")

    # ── 5. Bias check ──
    output_lines.append(bias_check(glove_model))

    # Print to console
    full_output = "\n".join(output_lines)
    print(full_output)

    # Save to file
    with open("analysis_results.txt", "w", encoding="utf-8") as f:
        f.write(full_output + "\n")
    print("\nResults saved to analysis_results.txt")
