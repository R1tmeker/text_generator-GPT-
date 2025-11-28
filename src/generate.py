from __future__ import annotations
import torch

from .config import build_arg_parser, Config
from .vocab import CharVocab
from .model_gpt import GPTConfig, GPTModel
from .visual import (
    print_header, print_generation_panel, print_info,
    print_success, typewriter_effect, console
)


def load_checkpoint_with_vocab(checkpoint_path: str):
    """Load checkpoint and reconstruct vocabulary."""
    ckpt = torch.load(checkpoint_path, map_location='cpu')
    
    # Reconstruct vocabulary from saved itos
    if 'vocab_itos' in ckpt:
        vocab = CharVocab(ckpt['vocab_itos'][4:])  # Skip special tokens, they're added in __init__
    else:
        raise ValueError("Checkpoint does not contain vocabulary. Please retrain the model with updated code.")
    
    return ckpt, vocab


def main():
    args = build_arg_parser().parse_args()
    cfg = Config()
    # Строгая политика: генерация только на CUDA, без CPU.
    if args.device != 'cuda':
        raise ValueError("Для генерации требуется --device cuda (строго).")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA недоступна. Невозможно выполнить генерацию. Установите GPU окружение.")
    if args.cuda_device < 0 or args.cuda_device >= torch.cuda.device_count():
        raise ValueError(f"Некорректный индекс GPU {args.cuda_device}; доступно: 0..{torch.cuda.device_count()-1}")
    cfg.device = f'cuda:{args.cuda_device}'
    cfg.cuda_device = args.cuda_device

    # Print header
    print_header("🤖 AI Text Generator", "Generating text with GPT Transformer model")

    # Load checkpoint with vocabulary
    print_info("Loading model and vocabulary...")
    ckpt, vocab = load_checkpoint_with_vocab(args.checkpoint)
    print_success(f"Model loaded from: {args.checkpoint}")
    print_success(f"Vocabulary size: {vocab.size:,}")
    print_success(f"Using GPU: {torch.cuda.get_device_name(cfg.cuda_device)} [{cfg.device}]")
    console.print()

    # Determine architecture (require GPT)
    arch = ckpt.get('arch', 'gpt')
    if arch != 'gpt':
        raise ValueError("Этот чекпоинт не GPT. Переобучите модель через train.py (GPT).")
    conf = GPTConfig(vocab_size=vocab.size, block_size=args.seq_len, n_layer=args.num_layers, n_head=max(1, args.embed_dim // 64), n_embd=args.embed_dim, dropout=args.dropout)
    model = GPTModel(conf).to(cfg.device)
    model.load_state_dict(ckpt['model_state'])
    model.eval()

    prompt = args.prompt or ""
    
    # Generate text
    print_info("Generating text...")
    with console.status("[bold cyan]🎨 AI is creating...", spinner="dots"):
        start_ids = torch.tensor([vocab.encode(prompt)], dtype=torch.long).to(cfg.device)
        out_ids = model.generate(start_ids, max_new_tokens=args.max_new_tokens, temperature=args.temperature, top_k=args.top_k, top_p=args.top_p)
        text = vocab.decode(out_ids[0].tolist())
    
    # Show generation config
    gen_config = {
        'temperature': args.temperature,
        'top_k': args.top_k,
        'top_p': args.top_p,
        'max_tokens': args.max_new_tokens,
    }
    
    # Print with typewriter effect for ChatGPT feel
    if len(text) < 500:  # Only use typewriter for shorter texts
        console.print("\n[bold green]🤖 Generated Text:[/bold green]\n")
        typewriter_effect(text, delay=0.02, style="white")
    else:
        # For longer texts, just print in panel
        print_generation_panel(prompt, text, gen_config)


if __name__ == "__main__":
    main()
