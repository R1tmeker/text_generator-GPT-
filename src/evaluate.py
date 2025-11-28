from __future__ import annotations
import os
import math
import torch
import sacrebleu
from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn, TaskProgressColumn

from .config import build_arg_parser, Config
from .data import create_train_val_dataloaders
from .vocab import CharVocab
from .model_gpt import GPTConfig, GPTModel
from .visual import (
    print_header, print_evaluation_results, print_info,
    print_success, print_generation_panel, console
)


def load_checkpoint(model: torch.nn.Module, checkpoint_path: str):
    """Load model checkpoint with vocabulary support."""
    ckpt = torch.load(checkpoint_path, map_location='cpu')
    model.load_state_dict(ckpt['model_state'])
    return ckpt


def evaluate():
    args = build_arg_parser().parse_args()
    cfg = Config()
    cfg.data_dir = args.data_dir
    # Строгая политика: оценка только на CUDA
    if args.device != 'cuda':
        raise ValueError("Для оценки требуется --device cuda (строго).")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA недоступна. Оценка невозможна. Настройте GPU окружение.")
    if args.cuda_device < 0 or args.cuda_device >= torch.cuda.device_count():
        raise ValueError(f"Некорректный индекс GPU {args.cuda_device}; доступно: 0..{torch.cuda.device_count()-1}")
    cfg.device = f'cuda:{args.cuda_device}'
    cfg.cuda_device = args.cuda_device

    # Print header
    print_header(
        "📊 Model Evaluation",
        "Evaluating model performance on validation set"
    )

    # Use proper train/val split - evaluate on validation set only
    print_info("Loading validation dataset...")
    _, val_dl, vocab = create_train_val_dataloaders(
        cfg.data_dir, args.seq_len, args.batch_size, args.num_workers, train_ratio=0.9
    )
    cfg.vocab_size = vocab.size
    print_success(f"Validation samples: {len(val_dl.dataset):,}")
    console.print()

    ckpt = torch.load(args.checkpoint, map_location='cpu')
    arch = ckpt.get('arch', 'gpt')
    if arch != 'gpt':
        raise ValueError("Оценка поддерживает только GPT чекпоинты. Переобучите модель.")
    conf = GPTConfig(vocab_size=cfg.vocab_size, block_size=args.seq_len, n_layer=args.num_layers, n_head=max(1, args.embed_dim // 64), n_embd=args.embed_dim, dropout=args.dropout)
    model = GPTModel(conf).to(cfg.device)
    model.load_state_dict(ckpt['model_state'])
    model.eval()
    print_success(f"Model loaded from: {args.checkpoint}")
    print_success(f"Using GPU: {torch.cuda.get_device_name(cfg.cuda_device)} [{cfg.device}]")
    console.print()

    # Calculate Perplexity on validation set
    print_info("Calculating perplexity...")
    total_loss = 0.0
    total_tokens = 0
    criterion = torch.nn.CrossEntropyLoss(reduction='sum')

    # Create progress bar
    progress = Progress(
        SpinnerColumn(),
        TextColumn("[bold cyan]{task.description}"),
        BarColumn(complete_style="green"),
        TaskProgressColumn(),
        console=console
    )

    with torch.no_grad():
        with progress:
            task = progress.add_task("[cyan]Evaluating...", total=len(val_dl))
            
            for x, y in val_dl:
                x = x.to(cfg.device)
                y = y.to(cfg.device)
                logits, _ = model(x)
                loss = criterion(logits.reshape(-1, logits.size(-1)), y.reshape(-1))
                total_loss += loss.item()
                total_tokens += y.numel()
                progress.update(task, advance=1)

    avg_nll = total_loss / max(1, total_tokens)
    ppl = math.exp(min(20, avg_nll))

    # BLEU: Generate text samples and compare with validation data
    print_info("Calculating BLEU score...")
    first_sample = val_dl.dataset[0]
    ref_text = vocab.decode(first_sample[1].tolist())
    
    # Use first part as prompt
    prompt_len = min(50, len(first_sample[0]))
    prompt_ids = first_sample[0][:prompt_len]
    start_ids = torch.tensor([prompt_ids.tolist()], dtype=torch.long).to(cfg.device)
    
    # Generate
    with console.status("[bold cyan]Generating sample...", spinner="dots"):
        gen_ids = model.generate(start_ids, max_new_tokens=min(200, len(ref_text)), temperature=args.temperature, top_k=args.top_k, top_p=args.top_p)
        hyp = vocab.decode(gen_ids[0].tolist())

    bleu = sacrebleu.corpus_bleu([hyp], [[ref_text]]).score if len(ref_text) > 0 else 0.0

    # Print results
    print_evaluation_results(ppl, bleu, len(val_dl.dataset))
    
    # Show generated sample
    prompt_text = vocab.decode(prompt_ids.tolist())
    print_generation_panel(prompt_text, hyp[:500], None)


if __name__ == "__main__":
    evaluate()
