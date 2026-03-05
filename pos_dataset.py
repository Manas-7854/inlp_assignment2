import nltk
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import random

# ─────────────────────────────────────────────
# 1. Load tagged sentences
# ─────────────────────────────────────────────
try:
    nltk.data.find('corpora/brown')
except LookupError:
    nltk.download('brown')
try:
    nltk.data.find('taggers/universal_tagset')
except LookupError:
    nltk.download('universal_tagset')

tagged_sents = nltk.corpus.brown.tagged_sents(tagset='universal')

# ─────────────────────────────────────────────
# 2. Build word and tag vocabularies
# ─────────────────────────────────────────────
PAD_TOKEN = "<PAD>"
UNK_TOKEN = "<UNK>"

word_set = set()
tag_set = set()
for sent in tagged_sents:
    for word, tag in sent:
        word_set.add(word.lower())
        tag_set.add(tag)

# Word vocabulary with special tokens
word2id = {PAD_TOKEN: 0, UNK_TOKEN: 1}
for i, word in enumerate(sorted(word_set), start=2):
    word2id[word] = i

# Tag vocabulary (no special tokens needed)
tag2id = {tag: i for i, tag in enumerate(sorted(tag_set))}
id2tag = {i: tag for tag, i in tag2id.items()}

vocab_size = len(word2id)
num_tags = len(tag2id)

print(f"Vocabulary size : {vocab_size}")
print(f"Number of tags  : {num_tags}")
print(f"Tags            : {tag2id}")

# ─────────────────────────────────────────────
# 3. Build sliding-window samples (C = 1)
# ─────────────────────────────────────────────
C = 1  # context window size

samples = []  # list of (input_ids, tag_id)

pad_id = word2id[PAD_TOKEN]

for sent in tagged_sents:
    words = [w.lower() for w, _ in sent]
    tags  = [t for _, t in sent]

    # Map to IDs
    word_ids = [word2id.get(w, word2id[UNK_TOKEN]) for w in words]
    tag_ids  = [tag2id[t] for t in tags]

    # Pad the sentence boundaries
    padded_word_ids = [pad_id] * C + word_ids + [pad_id] * C

    for t in range(len(word_ids)):
        # Window: positions  t  to  t + 2*C  in the padded array
        window = padded_word_ids[t : t + 2 * C + 1]
        samples.append((window, tag_ids[t]))

print(f"Total samples   : {len(samples)}")

# ─────────────────────────────────────────────
# 4. Shuffle and split (80 / 10 / 10)
# ─────────────────────────────────────────────
random.seed(42)
random.shuffle(samples)

n = len(samples)
train_end = int(0.8 * n)
val_end   = int(0.9 * n)

train_samples = samples[:train_end]
val_samples   = samples[train_end:val_end]
test_samples  = samples[val_end:]

print(f"Train : {len(train_samples)}")
print(f"Val   : {len(val_samples)}")
print(f"Test  : {len(test_samples)}")

# ─────────────────────────────────────────────
# 5. PyTorch Dataset / DataLoader
# ─────────────────────────────────────────────
class POSWindowDataset(Dataset):
    def __init__(self, samples):
        self.inputs = torch.tensor([s[0] for s in samples], dtype=torch.long)
        self.labels = torch.tensor([s[1] for s in samples], dtype=torch.long)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return self.inputs[idx], self.labels[idx]


BATCH_SIZE = 2048

train_dataset = POSWindowDataset(train_samples)
val_dataset   = POSWindowDataset(val_samples)
test_dataset  = POSWindowDataset(test_samples)

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True,  pin_memory=True)
val_loader   = DataLoader(val_dataset,   batch_size=BATCH_SIZE, shuffle=False, pin_memory=True)
test_loader  = DataLoader(test_dataset,  batch_size=BATCH_SIZE, shuffle=False, pin_memory=True)


# ─────────────────────────────────────────────
# 6. MLP POS Tagger Model
# ─────────────────────────────────────────────
class POSTaggerMLP(nn.Module):
    def __init__(self, vocab_size, embedding_dim, num_classes=12,
                 pretrained_weights=None, hidden_dim=256):
        super(POSTaggerMLP, self).__init__()

        # Embedding layer
        if pretrained_weights is not None:
            self.embedding = nn.Embedding.from_pretrained(
                pretrained_weights, freeze=False, padding_idx=0
            )
        else:
            self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)

        window_size = 2 * C + 1  # 3 words for C=1
        input_dim = window_size * embedding_dim

        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, num_classes)
        self.relu = nn.ReLU()

    def forward(self, x):
        # x: (batch_size, 3)
        emb = self.embedding(x)          # (batch_size, 3, embedding_dim)
        emb = emb.view(emb.size(0), -1)  # (batch_size, 3 * embedding_dim)
        out = self.relu(self.fc1(emb))
        out = self.relu(self.fc2(out))
        out = self.fc3(out)               # (batch_size, num_classes)
        return out


import numpy as np
import gensim.downloader as api
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt
from dataset import load_and_process_brown_corpus


# ─────────────────────────────────────────────
# 7. Helpers: build aligned weight matrices
# ─────────────────────────────────────────────
def build_pretrained_weight_matrix(pos_word2id, src_word2id, src_embeddings, embedding_dim):
    """
    Create a (pos_vocab_size, embedding_dim) tensor aligned to pos_word2id,
    pulling vectors from a source embedding matrix + its own word2id.
    Words not found in the source get zeros.
    """
    weight = torch.zeros(len(pos_word2id), embedding_dim)
    for word, pos_idx in pos_word2id.items():
        if word in src_word2id:
            weight[pos_idx] = torch.tensor(src_embeddings[src_word2id[word]])
    return weight


def build_glove_weight_matrix(pos_word2id, glove_model, embedding_dim):
    """Same idea but sourced from a gensim KeyedVectors model."""
    weight = torch.zeros(len(pos_word2id), embedding_dim)
    for word, pos_idx in pos_word2id.items():
        if word in glove_model:
            weight[pos_idx] = torch.tensor(glove_model[word])
    return weight


# ─────────────────────────────────────────────
# 8. Training loop
# ─────────────────────────────────────────────
def train_model(model, train_loader, val_loader, device, num_epochs=5, lr=0.001):
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    model.to(device)

    for epoch in range(num_epochs):
        model.train()
        total_loss = 0
        for x, y in train_loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            optimizer.zero_grad()
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        # Validation accuracy
        model.eval()
        correct, total = 0, 0
        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
                preds = model(x).argmax(dim=1)
                correct += (preds == y).sum().item()
                total += y.size(0)

        avg_loss = total_loss / len(train_loader)
        val_acc  = correct / total
        print(f"  Epoch {epoch+1}/{num_epochs}  Loss: {avg_loss:.4f}  Val Acc: {val_acc:.4f}")

    return model


# ─────────────────────────────────────────────
# 9. Evaluation loop
# ─────────────────────────────────────────────
def evaluate_model(model, test_loader, device):
    model.eval()
    all_preds, all_labels = [], []
    with torch.no_grad():
        for x, y in test_loader:
            x = x.to(device, non_blocking=True)
            preds = model(x).argmax(dim=1).cpu().numpy()
            all_preds.extend(preds)
            all_labels.extend(y.numpy())

    acc      = accuracy_score(all_labels, all_preds)
    macro_f1 = f1_score(all_labels, all_preds, average='macro')
    return acc, macro_f1, all_labels, all_preds


# ─────────────────────────────────────────────
# 10. Confusion matrix heatmap
# ─────────────────────────────────────────────
def save_confusion_matrix(labels, preds, tag_names, filename="confusion_matrix.png"):
    cm = confusion_matrix(labels, preds)
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=tag_names, yticklabels=tag_names)
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.title('Confusion Matrix — Best Model')
    plt.tight_layout()
    plt.savefig(filename, dpi=150)
    plt.close()
    print(f"  Confusion matrix saved to {filename}")


# ─────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────
if __name__ == "__main__":
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\nDevice: {device}")

    embedding_dim = 100
    num_epochs = 5
    tag_names = [id2tag[i] for i in range(num_tags)]

    # ── Load source embeddings ──
    # SVD & Skip-gram share the same source vocabulary
    src_word2id, _, _ = load_and_process_brown_corpus(min_freq=5)

    svd_emb      = torch.load("svd.pt",      weights_only=True).float().numpy()
    skipgram_emb = torch.load("skipgram.pt",  weights_only=True).float().numpy()

    print("\nLoading GloVe (glove-wiki-gigaword-100) …")
    glove_model = api.load("glove-wiki-gigaword-100")

    # ── Build aligned weight matrices for the POS vocabulary ──
    svd_weights      = build_pretrained_weight_matrix(word2id, src_word2id, svd_emb,      embedding_dim)
    skipgram_weights = build_pretrained_weight_matrix(word2id, src_word2id, skipgram_emb, embedding_dim)
    glove_weights    = build_glove_weight_matrix(word2id, glove_model, embedding_dim)

    # ── Train & evaluate each variant ──
    variants = [
        ("SVD",       svd_weights),
        ("Skip-gram", skipgram_weights),
        ("GloVe",     glove_weights),
    ]

    best_f1   = -1
    best_name = ""
    best_labels, best_preds = None, None

    for name, weights in variants:
        print(f"\n{'='*50}")
        print(f"Training: {name}")
        print(f"{'='*50}")

        model = POSTaggerMLP(
            vocab_size=vocab_size,
            embedding_dim=embedding_dim,
            num_classes=num_tags,
            pretrained_weights=weights,
        )

        model = train_model(model, train_loader, val_loader, device, num_epochs=num_epochs)

        acc, macro_f1, labels, preds = evaluate_model(model, test_loader, device)
        print(f"  Test Accuracy : {acc:.4f}")
        print(f"  Macro-F1      : {macro_f1:.4f}")

        if macro_f1 > best_f1:
            best_f1     = macro_f1
            best_name   = name
            best_labels = labels
            best_preds  = preds

    # ── Confusion matrix for the best model ──
    print(f"\nBest model: {best_name} (Macro-F1 = {best_f1:.4f})")
    save_confusion_matrix(best_labels, best_preds, tag_names)
