import math
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader

def load_series_csv(path):
    df = pd.read_csv(path)
    df = df.select_dtypes(include=[np.number])
    df = df.ffill().bfill()
    data = df.values.astype(np.float32)
    mean = data.mean(axis=0, keepdims=True)
    std = data.std(axis=0, keepdims=True) + 1e-6
    data = (data - mean)/std
    return data

def make_windows(arr, seq_len=64, stride=1):
    T, C = arr.shape
    idxs = []
    for start in range(0, T-seq_len-1, stride):
        idxs.append((start, start+seq_len))
    X = np.stack([arr[s:e, :] for (s,e) in idxs])
    y_next = np.stack([arr[e, :] for (s,e) in idxs])
    return X.astype(np.float32), y_next.astype(np.float32)

def random_mask(x, mask_ratio=0.25):
    L, C = x.shape
    num_mask = max(1, int(L*mask_ratio))
    mask_idx = np.random.choice(L, size=num_mask, replace=False)
    mask = np.zeros((L,), dtype=np.float32)
    mask[mask_idx] = 1.0
    x_masked = x.copy()
    x_masked[mask_idx, :] = 0.0
    return x_masked, mask

class PretrainDataset(Dataset):
    def __init__(self, path, seq_len=64, stride=1, mask_ratio=0.25):
        arr = load_series_csv(path)
        X, _ = make_windows(arr, seq_len=seq_len, stride=stride)
        self.X = X
        self.mask_ratio = mask_ratio

    def __len__(self): return self.X.shape[0]
    def __getitem__(self, idx):
        x = self.X[idx]
        x_m, mask = random_mask(x, self.mask_ratio)
        return torch.from_numpy(x_m), torch.from_numpy(x), torch.from_numpy(mask)

class ForecastDataset(Dataset):
    def __init__(self, path, seq_len=64, stride=1):
        arr = load_series_csv(path)
        X, y_next = make_windows(arr, seq_len=seq_len, stride=stride)
        self.X, self.y = X, y_next
    def __len__(self): return self.X.shape[0]
    def __getitem__(self, idx): return torch.from_numpy(self.X[idx]), torch.from_numpy(self.y[idx])

class AnomalyDataset(Dataset):
    def __init__(self, path, seq_len=64, stride=1, contam_prob=0.15):
        arr = load_series_csv(path)
        X, _ = make_windows(arr, seq_len=seq_len, stride=stride)
        self.X = X
        self.contam_prob = contam_prob

    def __len__(self): return self.X.shape[0]
    def __getitem__(self, idx):
        x = self.X[idx]
        label = 0.0
        if np.random.rand() < self.contam_prob:
            L, C = x.shape
            k = np.random.randint(1, max(2, L//8))
            idxs = np.random.choice(L, size=k, replace=False)
            amp = np.random.uniform(2.0, 4.0)
            x[idxs] += amp * np.random.randn(k, C).astype(np.float32)
            label = 1.0
        return torch.from_numpy(x), torch.tensor([label], dtype=torch.float32)

def make_loader(dataset, batch_size=64, shuffle=True, num_workers=0):
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers)
