import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm

def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def train_epochs(model, dataloader, loss_fn, optimizer, epochs=5, device='cpu', desc='train'):
    model.train()
    for epoch in range(1, epochs+1):
        pbar = tqdm(dataloader, desc=f"{desc} epoch {epoch}/{epochs}")
        total = 0.0
        n = 0
        for batch in pbar:
            x = batch[0].to(device)
            y = batch[1].to(device)
            optimizer.zero_grad()
            yhat = model(x)
            loss = loss_fn(yhat, y)
            loss.backward()
            optimizer.step()
            total += loss.item() * x.size(0)
            n += x.size(0)
            pbar.set_postfix(loss=f"{total/n:.4f}")
    return total/max(1,n)
