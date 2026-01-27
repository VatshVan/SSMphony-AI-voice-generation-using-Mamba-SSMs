import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from data import tokenizer
from models.generator import SSMphonyGenerator
from data.dataset import SSMphonyDataset
# from configs import base_configs as config
from data.tokenizer import AudioTokenizer

def train():
    # 1. Setup
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = SSMphonyGenerator(config).to(device)
    optimizer = optim.AdamW(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
    criterion = nn.CrossEntropyLoss()
    
    dataset = SSMphonyDataset(root_dir="./data/libri_tts", tokenizer=tokenizer)
    dataloader = DataLoader(dataset, batch_size=config.batch_size, shuffle=True)

    # 2. Loop
    model.train()
    for epoch in range(config.epochs):
        for x, y, spk_id in dataloader:
            x, y, spk_id = x.to(device), y.to(device), spk_id.to(device)
            
            optimizer.zero_grad()
            
            # Predict next token
            logits = model(x, spk_id)
            
            # Loss: (Batch * Seq, Vocab) vs (Batch * Seq)
            loss = criterion(logits.view(-1, config.vocab_size), y.view(-1))
            
            loss.backward()
            optimizer.step()
            
        print(f"Epoch {epoch} | Loss: {loss.item():.4f}")

    # 3. Save model for 'Validation of inference latency'
    torch.save(model.state_dict(), "ssmphony_final.pt")