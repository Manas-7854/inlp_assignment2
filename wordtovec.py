import torch
from torch.utils.data import Dataset
from collections import Counter
import numpy as np
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

class SkipGramDataset(Dataset):
    def __init__(self, corpus, word2id, window_size=2, num_negative_samples=5):
        self.corpus = corpus
        self.window_size = window_size
        self.num_negative_samples = num_negative_samples
        self.word2id = word2id
        self.id2word = {i: w for w, i in word2id.items()}
        self.vocab_size = len(word2id)

        # Create target-context pairs
        self.pairs = []
        for i, target_word_id in enumerate(corpus):
            for j in range(max(0, i - window_size), min(len(corpus), i + window_size + 1)):
                if i == j:
                    continue
                context_word_id = corpus[j]
                self.pairs.append((target_word_id, context_word_id))

        # Calculate unigram distribution for negative sampling
        word_counts = Counter(corpus)
        freq = np.array([word_counts[i] for i in range(self.vocab_size)])
        self.sampling_weights = torch.from_numpy(freq**0.75)


    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        target_word_id, context_word_id = self.pairs[idx]

        # Negative sampling
        negative_sample_ids = torch.multinomial(
            self.sampling_weights, self.num_negative_samples, replacement=True
        )

        return (
            torch.tensor(target_word_id, dtype=torch.long),
            torch.tensor(context_word_id, dtype=torch.long),
            negative_sample_ids.clone().detach()
        )

class SkipGramModel(nn.Module):
    def __init__(self, vocab_size, embedding_dim):
        super(SkipGramModel, self).__init__()
        self.target_embeddings = nn.Embedding(vocab_size, embedding_dim)
        self.context_embeddings = nn.Embedding(vocab_size, embedding_dim)

    def forward(self, target, context, neg_context):
        # Get embeddings
        target_emb = self.target_embeddings(target)  # (batch_size, embed_dim)
        context_emb = self.context_embeddings(context) # (batch_size, embed_dim)
        neg_context_emb = self.context_embeddings(neg_context) # (batch_size, num_neg_samples, embed_dim)

        # Positive score
        pos_score = torch.sum(target_emb * context_emb, dim=1)
        pos_loss = nn.functional.logsigmoid(pos_score)

        # Negative score
        # Reshape target_emb for broadcasting: (batch_size, 1, embed_dim)
        target_emb_reshaped = target_emb.unsqueeze(1)
        neg_score = torch.bmm(neg_context_emb, target_emb_reshaped.transpose(1, 2)).squeeze(2)
        neg_loss = torch.sum(nn.functional.logsigmoid(-neg_score), dim=1)
        
        # Total loss
        loss = -(pos_loss + neg_loss).mean()
        return loss

if __name__ == '__main__':
    # Example Usage
    from dataset import load_and_process_brown_corpus
    
    # 1. Load and process data
    word2id, id2word, int_corpus = load_and_process_brown_corpus(min_freq=1)

    # 2. Create Dataset
    window_size = 2
    num_negative_samples = 5
    dataset = SkipGramDataset(int_corpus, word2id, window_size, num_negative_samples)
    dataloader = DataLoader(dataset, batch_size=128, shuffle=True)

    # Model parameters
    embedding_dim = 100
    vocab_size = len(word2id)
    learning_rate = 0.001
    num_epochs = 5

    model = SkipGramModel(vocab_size, embedding_dim)
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)

    print("\nStarting training...")
    for epoch in range(num_epochs):
        total_loss = 0
        for i, (target, context, neg_samples) in enumerate(dataloader):
            # Zero the gradients
            optimizer.zero_grad()

            # Forward pass
            loss = model(target, context, neg_samples)

            # Backward pass and optimization
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

            if (i + 1) % 1000 == 0:
                print(f'Epoch [{epoch+1}/{num_epochs}], Step [{i+1}/{len(dataloader)}], Loss: {loss.item():.4f}')
        
        print(f'Epoch [{epoch+1}/{num_epochs}], Average Loss: {total_loss / len(dataloader):.4f}')

    print("Training finished.")

    # Save the target embeddings
    target_embeddings = model.target_embeddings.weight.data
    torch.save(target_embeddings, 'skipgram.pt')
    print("Target embeddings saved to skipgram.pt")

