import torch
from torch.utils.data import Dataset, DataLoader
from collections import Counter
import numpy as np
import torch.nn as nn
import torch.optim as optim

class SkipGramDataset(Dataset):
    def __init__(self, corpus, word2id, window_size=2):
        self.corpus = corpus
        self.window_size = window_size
        self.word2id = word2id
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
        # Save as tensor, but don't sample here!
        self.sampling_weights = torch.from_numpy(freq**0.75).float()

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        # Only return the raw pairs. Keep this as lightweight as possible.
        target_word_id, context_word_id = self.pairs[idx]
        return target_word_id, context_word_id

class SkipGramModel(nn.Module):
    def __init__(self, vocab_size, embedding_dim):
        super(SkipGramModel, self).__init__()
        self.target_embeddings = nn.Embedding(vocab_size, embedding_dim)
        self.context_embeddings = nn.Embedding(vocab_size, embedding_dim)

    def forward(self, target, context, neg_context):
        # Get embeddings
        target_emb = self.target_embeddings(target)  
        context_emb = self.context_embeddings(context) 
        neg_context_emb = self.context_embeddings(neg_context) 

        # Positive score
        pos_score = torch.sum(target_emb * context_emb, dim=1)
        pos_loss = nn.functional.logsigmoid(pos_score)

        # Negative score
        target_emb_reshaped = target_emb.unsqueeze(1)
        neg_score = torch.bmm(neg_context_emb, target_emb_reshaped.transpose(1, 2)).squeeze(2)
        neg_loss = torch.sum(nn.functional.logsigmoid(-neg_score), dim=1)
        
        # Total loss
        loss = -(pos_loss + neg_loss).mean()
        return loss

if __name__ == '__main__':
    from dataset import load_and_process_brown_corpus # Assuming you have this
    
    # --- DEVICE SETUP ---
    # Automatically detect CUDA. If it falls back to CPU on a cluster, 
    # double-check that your CUDA modules (e.g., u22/cuda/12.4) are loaded properly.
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\nTraining on device: {device}")

    # 1. Load and process data
    word2id, id2word, int_corpus = load_and_process_brown_corpus(min_freq=5) # Increased to 5 per our earlier chat!

    # 2. Create Dataset
    window_size = 2
    num_negative_samples = 5
    dataset = SkipGramDataset(int_corpus, word2id, window_size)
    
    # --- DATALOADER OPTIMIZATIONS ---
    # Increased batch size to saturate the GPU.
    # Added pin_memory=True for much faster CPU-to-GPU memory transfers.
    # Added num_workers to pre-fetch data in the background.
    dataloader = DataLoader(
        dataset, 
        batch_size=2048, 
        shuffle=True, 
        pin_memory=True, 
        num_workers=4 
    )

    # Model parameters
    embedding_dim = 100
    vocab_size = len(word2id)
    learning_rate = 0.001
    num_epochs = 5

    # Initialize model and push to GPU
    model = SkipGramModel(vocab_size, embedding_dim).to(device)
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)

    # Push sampling weights to GPU ONCE before the loop
    sampling_weights_gpu = dataset.sampling_weights.to(device)

    print("Starting training...")
    for epoch in range(num_epochs):
        total_loss = 0
        for i, (target, context) in enumerate(dataloader):
            # Move target and context to GPU (non_blocking=True is faster with pin_memory)
            target = target.to(device, non_blocking=True)
            context = context.to(device, non_blocking=True)

            # --- THE SPEED FIX: BATCHED NEGATIVE SAMPLING ON GPU ---
            batch_size = target.size(0)
            neg_samples = torch.multinomial(
                sampling_weights_gpu, 
                batch_size * num_negative_samples, 
                replacement=True
            ).view(batch_size, num_negative_samples)

            # Zero the gradients
            optimizer.zero_grad()

            # Forward pass
            loss = model(target, context, neg_samples)

            # Backward pass and optimization
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

            if (i + 1) % 100 == 0:
                print(f'Epoch [{epoch+1}/{num_epochs}], Step [{i+1}/{len(dataloader)}], Loss: {loss.item():.4f}')
        
        print(f'Epoch [{epoch+1}/{num_epochs}] Completed. Average Loss: {total_loss / len(dataloader):.4f}')

    print("Training finished.")

    # Save the target embeddings (bring them back to CPU first)
    target_embeddings = model.target_embeddings.weight.data.cpu()
    torch.save(target_embeddings, 'skipgram.pt')
    print("Target embeddings saved to skipgram.pt")