from __future__ import annotations
import os
import glob
from typing import List, Tuple
import torch
from torch.utils.data import Dataset, DataLoader
from .vocab import CharVocab, BOS, EOS


def read_corpus(dir_path: str) -> str:
    parts: List[str] = []
    for path in sorted(glob.glob(os.path.join(dir_path, '*.txt'))):
        with open(path, 'r', encoding='utf-8') as f:
            parts.append(f.read())
    return "\n".join(parts)


class CharLMDataset(Dataset):
    def __init__(self, text: str, vocab: CharVocab, seq_len: int):
        super().__init__()
        self.vocab = vocab
        self.seq_len = seq_len
        ids = vocab.encode(text)
        # add BOS/EOS at boundaries to help model learn line starts/ends
        self.ids = [vocab.stoi[BOS]] + ids + [vocab.stoi[EOS]]

    def __len__(self) -> int:
        return max(0, len(self.ids) - self.seq_len)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        chunk = self.ids[idx: idx + self.seq_len + 1]
        x = torch.tensor(chunk[:-1], dtype=torch.long)
        y = torch.tensor(chunk[1:], dtype=torch.long)
        return x, y


def create_dataloader(
    text_dir: str,
    seq_len: int,
    batch_size: int,
    num_workers: int = 0,
    vocab: CharVocab | None = None
) -> Tuple[DataLoader, CharVocab]:
    text = read_corpus(text_dir)
    vocab = vocab or CharVocab.from_corpus(text)
    ds = CharLMDataset(text, vocab, seq_len)
    dl = DataLoader(ds, batch_size=batch_size, shuffle=True, num_workers=num_workers, drop_last=True)
    return dl, vocab


def create_train_val_dataloaders(
    text_dir: str, 
    seq_len: int, 
    batch_size: int, 
    num_workers: int = 0,
    train_ratio: float = 0.9,
    existing_vocab: CharVocab | None = None
) -> Tuple[DataLoader, DataLoader, CharVocab]:
    """
    Create train and validation dataloaders with proper data split.
    
    Args:
        text_dir: Directory with text files
        seq_len: Sequence length
        batch_size: Batch size
        num_workers: Number of dataloader workers
        train_ratio: Ratio of training data (default 0.9 = 90% train, 10% val)
    
    Returns:
        train_loader, val_loader, vocab
    """
    text = read_corpus(text_dir)
    vocab = existing_vocab or CharVocab.from_corpus(text)
    
    # Split text into train and validation
    split_idx = int(len(text) * train_ratio)
    train_text = text[:split_idx]
    val_text = text[split_idx:]
    
    train_ds = CharLMDataset(train_text, vocab, seq_len)
    val_ds = CharLMDataset(val_text, vocab, seq_len)
    
    train_dl = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers, drop_last=True)
    val_dl = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, drop_last=False)
    
    return train_dl, val_dl, vocab
