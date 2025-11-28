import argparse
from dataclasses import dataclass


@dataclass
class Config:
    data_dir: str = "data/raw"
    outputs_dir: str = "outputs"
    checkpoints_dir: str = "outputs/checkpoints"
    logs_dir: str = "outputs/logs"

    # data
    seq_len: int = 128
    batch_size: int = 64
    num_workers: int = 0

    # model
    vocab_size: int = 0  # will be set after building vocab
    embed_dim: int = 256
    hidden_dim: int = 512
    num_layers: int = 2
    dropout: float = 0.1

    # generation defaults
    top_k: int = 40
    top_p: float = 0.9

    # train
    epochs: int = 10
    lr: float = 3e-4
    weight_decay: float = 0.01
    max_grad_norm: float = 1.0
    patience: int = 5
    train_ratio: float = 0.9
    resume_from: str = ""
    min_epochs: int = 3
    lr_scheduler: str = "plateau"
    scheduler_factor: float = 0.5
    scheduler_patience: int = 1
    min_lr: float = 1e-5
    seed: int = 42
    device: str = "cuda"  # обучение строго на GPU, будет проверено в train.py
    cuda_device: int = 0   # индекс GPU (по умолчанию 0)


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser()
    # paths
    p.add_argument('--data_dir', type=str, default=Config.data_dir)
    p.add_argument('--outputs_dir', type=str, default=Config.outputs_dir)
    p.add_argument('--checkpoints_dir', type=str, default=Config.checkpoints_dir)
    p.add_argument('--logs_dir', type=str, default=Config.logs_dir)

    # data loading
    p.add_argument('--seq_len', type=int, default=Config.seq_len)
    p.add_argument('--batch_size', type=int, default=Config.batch_size)
    p.add_argument('--num_workers', type=int, default=Config.num_workers)

    # model (primary names)
    p.add_argument('--embed_dim', type=int, default=Config.embed_dim)
    p.add_argument('--hidden_dim', type=int, default=Config.hidden_dim)
    p.add_argument('--num_layers', type=int, default=Config.num_layers)
    p.add_argument('--dropout', type=float, default=Config.dropout)

    # model (synonyms requested by user commands)
    p.add_argument('--n_embd', type=int, default=None, help='Alias for --embed_dim')
    p.add_argument('--n_layer', type=int, default=None, help='Alias for --num_layers')
    p.add_argument('--n_head', type=int, default=None, help='Override number of attention heads (default embed_dim//64)')

    # training (primary names)
    p.add_argument('--epochs', type=int, default=Config.epochs)
    p.add_argument('--lr', type=float, default=Config.lr)
    p.add_argument('--weight_decay', type=float, default=Config.weight_decay)
    p.add_argument('--max_grad_norm', type=float, default=Config.max_grad_norm)
    p.add_argument('--patience', type=int, default=Config.patience)
    p.add_argument('--train_ratio', type=float, default=Config.train_ratio)
    p.add_argument('--resume_from', type=str, default=Config.resume_from)
    p.add_argument('--min_epochs', type=int, default=Config.min_epochs)
    p.add_argument('--lr_scheduler', type=str, default=Config.lr_scheduler, choices=["none", "plateau"])
    p.add_argument('--scheduler_factor', type=float, default=Config.scheduler_factor)
    p.add_argument('--scheduler_patience', type=int, default=Config.scheduler_patience)
    p.add_argument('--min_lr', type=float, default=Config.min_lr)
    p.add_argument('--seed', type=int, default=Config.seed)

    # training (synonyms)
    p.add_argument('--learning_rate', type=float, default=None, help='Alias for --lr')
    p.add_argument('--max_epochs', type=int, default=None, help='Alias for --epochs')

    # device handling: allow cuda:0 style
    p.add_argument('--device', type=str, default=Config.device, help='Device spec (cuda or cuda:<index>)')
    p.add_argument('--cuda_device', type=int, default=Config.cuda_device, help='GPU index (overridden if provided in --device cuda:<idx>)')

    # generation / inference
    p.add_argument('--checkpoint', type=str, default="")
    p.add_argument('--prompt', type=str, default="")
    p.add_argument('--max_new_tokens', type=int, default=200)
    p.add_argument('--temperature', type=float, default=1.0)
    p.add_argument('--top_k', type=int, default=Config.top_k)
    p.add_argument('--top_p', type=float, default=Config.top_p)
    return p
