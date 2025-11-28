from __future__ import annotations
import os
import math
import random
import torch
import torch.nn as nn
from torch.optim import AdamW
from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn, TaskProgressColumn

from .config import build_arg_parser, Config
from .data import create_train_val_dataloaders
from .model_gpt import GPTConfig, GPTModel
from .logger import MetricsLogger
from .vocab import CharVocab
from .visual import (
    print_header, print_training_start, print_epoch_summary,
    print_success, print_warning, print_info, print_early_stopping,
    print_training_complete, console
)


def set_seed(seed: int):
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def save_checkpoint(
    model,
    optimizer,
    epoch: int,
    step: int,
    path: str,
    vocab_size: int,
    vocab_itos: list,
    scheduler=None,
    best_val_loss: float | None = None,
    best: bool = False
):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    payload = {
        'model_state': model.state_dict(),
        'optimizer_state': optimizer.state_dict(),
        'epoch': epoch,
        'step': step,
        'vocab_size': vocab_size,
        'vocab_itos': vocab_itos,
        'best_val_loss': best_val_loss,
        'arch': 'gpt'
    }
    if scheduler is not None:
        payload['scheduler_state'] = scheduler.state_dict()
    torch.save(payload, path)
    if best:
        best_path = os.path.join(os.path.dirname(path), 'best.pt')
        torch.save(payload, best_path)


def validate(model, val_loader, criterion, device):
    model.eval()
    total_loss = 0.0
    total_tokens = 0
    with torch.no_grad():
        for x, y in val_loader:
            x = x.to(device)
            y = y.to(device)
            logits, _ = model(x)
            loss = criterion(logits.reshape(-1, logits.size(-1)), y.reshape(-1))
            total_loss += loss.item() * y.numel()
            total_tokens += y.numel()
    avg_loss = total_loss / max(1, total_tokens)
    return avg_loss


def train():
    args = build_arg_parser().parse_args()
    # --- Normalize alias arguments ---
    if getattr(args, 'n_embd', None) is not None:
        args.embed_dim = args.n_embd
    if getattr(args, 'n_layer', None) is not None:
        args.num_layers = args.n_layer
    if getattr(args, 'learning_rate', None) is not None:
        args.lr = args.learning_rate
    if getattr(args, 'max_epochs', None) is not None:
        args.epochs = args.max_epochs
    # device can be 'cuda:0'
    raw_device = args.device
    if raw_device.startswith('cuda'):
        if ':' in raw_device:
            try:
                args.cuda_device = int(raw_device.split(':', 1)[1])
            except ValueError:
                raise ValueError(f"Неверный формат устройства: {raw_device}. Ожидалось cuda:<index>.")
        args.device = 'cuda'
    else:
        args.device = raw_device
    cfg = Config()
    cfg.data_dir = args.data_dir
    cfg.outputs_dir = args.outputs_dir
    cfg.checkpoints_dir = args.checkpoints_dir
    cfg.logs_dir = args.logs_dir
    cfg.seq_len = args.seq_len
    cfg.batch_size = args.batch_size
    cfg.num_workers = args.num_workers
    cfg.embed_dim = args.embed_dim
    cfg.num_layers = args.num_layers
    cfg.dropout = args.dropout
    cfg.epochs = args.epochs
    cfg.lr = args.lr
    cfg.weight_decay = args.weight_decay
    cfg.max_grad_norm = args.max_grad_norm
    cfg.patience = args.patience
    cfg.train_ratio = max(0.5, min(0.99, args.train_ratio))
    cfg.resume_from = args.resume_from
    cfg.min_epochs = max(1, args.min_epochs)
    cfg.lr_scheduler = args.lr_scheduler
    cfg.scheduler_factor = args.scheduler_factor
    cfg.scheduler_patience = args.scheduler_patience
    cfg.min_lr = args.min_lr
    cfg.seed = args.seed

    if args.device != 'cuda':
        raise ValueError("Для обучения требуется указать --device cuda или cuda:<index>.")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA недоступна. Установите драйвер и PyTorch с поддержкой CUDA.")
    if args.cuda_device < 0 or args.cuda_device >= torch.cuda.device_count():
        raise ValueError(f"Запрошенный индекс GPU {args.cuda_device} вне диапазона [0, {torch.cuda.device_count()-1}].")
    cfg.device = f'cuda:{args.cuda_device}'
    cfg.cuda_device = args.cuda_device

    set_seed(cfg.seed)

    print_header("⚡ GPT Text Generator Training", "Transformer character-level model")

    resume_ckpt = None
    resume_vocab: CharVocab | None = None
    if cfg.resume_from:
        if not os.path.exists(cfg.resume_from):
            raise FileNotFoundError(f"Resume checkpoint not found: {cfg.resume_from}")
        resume_ckpt = torch.load(cfg.resume_from, map_location='cpu')
        if 'vocab_itos' not in resume_ckpt:
            raise ValueError("Checkpoint does not contain vocabulary information")
        resume_vocab = CharVocab(resume_ckpt['vocab_itos'][4:])
        print_info(f"Resuming from {cfg.resume_from} (epoch {resume_ckpt.get('epoch', -1) + 1})")

    print_info("Loading and preparing datasets...")
    train_dl, val_dl, vocab = create_train_val_dataloaders(
        cfg.data_dir,
        cfg.seq_len,
        cfg.batch_size,
        cfg.num_workers,
        train_ratio=cfg.train_ratio,
        existing_vocab=resume_vocab
    )
    cfg.vocab_size = vocab.size

    print_success(f"Train samples: {len(train_dl.dataset):,}")
    print_success(f"Validation samples: {len(val_dl.dataset):,}")
    print_success(f"Vocabulary size: {cfg.vocab_size:,}")
    console.print()

    training_config = {
        "Epochs": cfg.epochs,
        "Batch Size": cfg.batch_size,
        "Sequence Length": cfg.seq_len,
        "Embedding Dim (n_embd)": cfg.embed_dim,
        "Layers (n_layer)": cfg.num_layers,
        "Heads (n_head)": max(1, (cfg.embed_dim // 64)),
        "Learning Rate": cfg.lr,
        "Dropout": cfg.dropout,
        "Weight Decay": cfg.weight_decay,
        "Train Ratio": cfg.train_ratio,
        "Patience": cfg.patience,
        "Device": cfg.device,
        "GPU Name": torch.cuda.get_device_name(cfg.cuda_device),
    }
    print_training_start(training_config)

    # Allow override of number of heads if user passed --n_head
    n_head = max(1, (cfg.embed_dim // 64)) if getattr(args, 'n_head', None) in (None, 0) else int(args.n_head)
    gpt_conf = GPTConfig(
        vocab_size=cfg.vocab_size,
        block_size=cfg.seq_len,
        n_layer=cfg.num_layers,
        n_head=n_head,
        n_embd=cfg.embed_dim,
        dropout=cfg.dropout
    )
    model = GPTModel(gpt_conf).to(cfg.device)

    if resume_ckpt is not None:
        model.load_state_dict(resume_ckpt['model_state'])

    optimizer = AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = None
    if cfg.lr_scheduler == 'plateau':
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode='min',
            factor=cfg.scheduler_factor,
            patience=cfg.scheduler_patience,
            min_lr=cfg.min_lr
        )
    criterion = nn.CrossEntropyLoss()

    os.makedirs(cfg.logs_dir, exist_ok=True)
    logger = MetricsLogger(os.path.join(cfg.logs_dir, 'metrics.csv'))

    best_val_loss = float('inf')
    if resume_ckpt is not None:
        optimizer.load_state_dict(resume_ckpt['optimizer_state'])
        best_val_loss = resume_ckpt.get('best_val_loss', float('inf'))
        if scheduler is not None and resume_ckpt.get('scheduler_state'):
            scheduler.load_state_dict(resume_ckpt['scheduler_state'])
        global_step = resume_ckpt.get('step', 0)
        start_epoch = resume_ckpt.get('epoch', -1) + 1
    else:
        global_step = 0
        start_epoch = 0

    patience_counter = 0

    for epoch in range(start_epoch, cfg.epochs):
        model.train()
        progress = Progress(
            SpinnerColumn(),
            TextColumn("[bold magenta]{task.description}"),
            BarColumn(complete_style="green", finished_style="bold green"),
            TaskProgressColumn(),
            TextColumn("•"),
            TextColumn("[yellow]loss: {task.fields[loss]:.4f}"),
            TextColumn("•"),
            TextColumn("[green]ppl: {task.fields[ppl]:.2f}"),
            console=console
        )

        running_loss = 0.0
        epoch_loss = 0.0
        epoch_tokens = 0

        with progress:
            task = progress.add_task(
                f"[magenta]Epoch {epoch+1}/{cfg.epochs}",
                total=len(train_dl),
                loss=0.0,
                ppl=0.0
            )

            for batch_idx, (x, y) in enumerate(train_dl):
                x = x.to(cfg.device)
                y = y.to(cfg.device)
                optimizer.zero_grad(set_to_none=True)
                logits, _ = model(x)
                loss = criterion(logits.reshape(-1, logits.size(-1)), y.reshape(-1))
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
                optimizer.step()

                running_loss = 0.95 * running_loss + 0.05 * loss.item() if batch_idx > 0 else loss.item()
                epoch_loss += loss.item() * y.numel()
                epoch_tokens += y.numel()
                ppl = math.exp(min(20, running_loss))
                progress.update(task, advance=1, loss=running_loss, ppl=ppl)

                global_step += 1
                if global_step % 500 == 0:
                    save_checkpoint(
                        model,
                        optimizer,
                        epoch,
                        global_step,
                        os.path.join(cfg.checkpoints_dir, f'gpt_step_{global_step:07d}.pt'),
                        cfg.vocab_size,
                        vocab.itos,
                        scheduler=scheduler,
                        best_val_loss=best_val_loss
                    )

        train_loss = epoch_loss / max(1, epoch_tokens)
        train_ppl = math.exp(min(20, train_loss))

        print_info("Running validation (GPT)...")
        val_loss = validate(model, val_dl, criterion, cfg.device)
        val_ppl = math.exp(min(20, val_loss))

        if scheduler is not None:
            scheduler.step(val_loss)
        current_lr = optimizer.param_groups[0]['lr']
        print_info(f"Current LR: {current_lr:.6f}")

        logger.log({
            'epoch': epoch + 1,
            'train_loss': train_loss,
            'train_ppl': train_ppl,
            'val_loss': val_loss,
            'val_ppl': val_ppl,
            'lr': current_lr,
        })

        improved = val_loss < best_val_loss
        stop_training = False
        if improved:
            best_val_loss = val_loss
            patience_counter = 0
        else:
            patience_counter += 1
            print_warning(f"No improvement. Patience: {patience_counter}/{cfg.patience}")
            if patience_counter >= cfg.patience and (epoch + 1) >= cfg.min_epochs:
                stop_training = True

        print_epoch_summary(
            epoch + 1,
            cfg.epochs,
            {'loss': train_loss, 'ppl': train_ppl},
            {'loss': val_loss, 'ppl': val_ppl},
            is_best=improved
        )

        save_checkpoint(
            model,
            optimizer,
            epoch,
            global_step,
            os.path.join(cfg.checkpoints_dir, 'last.pt'),
            cfg.vocab_size,
            vocab.itos,
            scheduler=scheduler,
            best_val_loss=best_val_loss,
            best=improved
        )

        if stop_training:
            print_early_stopping(epoch + 1, patience_counter, cfg.patience)
            break

    print_training_complete(best_val_loss, epoch + 1)


if __name__ == "__main__":
    train()
