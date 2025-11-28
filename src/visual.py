"""
Visual utilities for beautiful console output in ChatGPT style.
"""
from __future__ import annotations
import time
import sys
from typing import Optional, Dict, Any

from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn, TaskProgressColumn, TimeRemainingColumn
from rich.live import Live
from rich.layout import Layout
from rich.text import Text
from rich.markdown import Markdown
from rich import box
from rich.style import Style

# Global console instance
console = Console()


def print_header(title: str, subtitle: str = ""):
    """Print a beautiful header with gradient colors."""
    text = Text()
    text.append("✨ ", style="bold yellow")
    text.append(title, style="bold cyan")
    
    if subtitle:
        panel = Panel(
            f"[bold white]{title}[/bold white]\n[dim]{subtitle}[/dim]",
            border_style="cyan",
            box=box.DOUBLE,
            padding=(1, 2)
        )
    else:
        panel = Panel(
            f"[bold white]{title}[/bold white]",
            border_style="cyan",
            box=box.DOUBLE,
            padding=(1, 2)
        )
    
    console.print()
    console.print(panel)
    console.print()


def print_section(title: str):
    """Print a section divider."""
    console.print()
    console.print(f"[bold cyan]{'━' * 60}[/bold cyan]")
    console.print(f"[bold white]  {title}[/bold white]")
    console.print(f"[bold cyan]{'━' * 60}[/bold cyan]")
    console.print()


def print_metrics_table(metrics: Dict[str, Any], title: str = "📊 Metrics"):
    """Print metrics in a beautiful table."""
    table = Table(
        title=title,
        box=box.ROUNDED,
        border_style="cyan",
        title_style="bold cyan",
        show_header=True,
        header_style="bold magenta"
    )
    
    table.add_column("Metric", style="cyan", justify="left")
    table.add_column("Value", style="green", justify="right")
    
    for key, value in metrics.items():
        # Format the value
        if isinstance(value, float):
            if key.lower().endswith('loss'):
                formatted_value = f"{value:.4f}"
            elif key.lower().endswith('ppl') or 'perplexity' in key.lower():
                formatted_value = f"{value:.2f}"
            else:
                formatted_value = f"{value:.4f}"
        else:
            formatted_value = str(value)
        
        # Add emoji based on metric type
        if 'loss' in key.lower():
            emoji = "📉"
        elif 'ppl' in key.lower() or 'perplexity' in key.lower():
            emoji = "🎯"
        elif 'epoch' in key.lower():
            emoji = "🔄"
        elif 'lr' in key.lower() or 'learning' in key.lower():
            emoji = "⚡"
        else:
            emoji = "📊"
        
        table.add_row(f"{emoji} {key}", formatted_value)
    
    console.print(table)
    console.print()


def print_epoch_summary(epoch: int, total_epochs: int, train_metrics: Dict[str, float], val_metrics: Dict[str, float], is_best: bool = False):
    """Print beautiful epoch summary with train and validation metrics."""
    
    # Create main table
    table = Table(
        title=f"[bold white]Epoch {epoch}/{total_epochs} Summary[/bold white]",
        box=box.DOUBLE_EDGE,
        border_style="cyan" if not is_best else "green",
        show_header=True,
        header_style="bold magenta"
    )
    
    table.add_column("Split", style="cyan", justify="center", width=12)
    table.add_column("Loss", style="yellow", justify="right", width=12)
    table.add_column("Perplexity", style="green", justify="right", width=15)
    
    # Add train metrics
    table.add_row(
        "🎓 Train",
        f"{train_metrics['loss']:.4f}",
        f"{train_metrics['ppl']:.2f}"
    )
    
    # Add validation metrics
    table.add_row(
        "✅ Validation",
        f"{val_metrics['loss']:.4f}",
        f"{val_metrics['ppl']:.2f}"
    )
    
    console.print()
    console.print(table)
    
    if is_best:
        console.print()
        console.print("  [bold green]🌟 New best validation loss![/bold green]")
    console.print()


def print_success(message: str):
    """Print success message."""
    console.print(f"[bold green]✓[/bold green] {message}")


def print_warning(message: str):
    """Print warning message."""
    console.print(f"[bold yellow]⚠[/bold yellow] {message}")


def print_error(message: str):
    """Print error message."""
    console.print(f"[bold red]✗[/bold red] {message}")


def print_info(message: str):
    """Print info message."""
    console.print(f"[bold cyan]ℹ[/bold cyan] {message}")


def typewriter_effect(text: str, delay: float = 0.03, style: str = "white"):
    """Print text with typewriter effect like ChatGPT."""
    console.print()
    
    for char in text:
        console.print(f"[{style}]{char}[/{style}]", end="")
        sys.stdout.flush()
        time.sleep(delay)
    
    console.print()
    console.print()


def print_generation_panel(prompt: str, generated_text: str, config: Optional[Dict[str, Any]] = None):
    """Print generated text in a beautiful panel."""
    
    # Configuration info
    if config:
        config_str = " | ".join([f"{k}: {v}" for k, v in config.items()])
        subtitle = f"[dim]{config_str}[/dim]"
    else:
        subtitle = ""
    
    # Create the panel content
    content = ""
    if prompt:
        content += f"[bold cyan]Prompt:[/bold cyan]\n{prompt}\n\n"
    content += f"[bold green]Generated:[/bold green]\n{generated_text}"
    
    panel = Panel(
        content,
        title="[bold white]🤖 AI Generated Text[/bold white]",
        subtitle=subtitle,
        border_style="green",
        box=box.ROUNDED,
        padding=(1, 2)
    )
    
    console.print()
    console.print(panel)
    console.print()


def print_training_start(config: Dict[str, Any]):
    """Print training configuration at the start."""
    
    table = Table(
        title="[bold white]⚙️  Training Configuration[/bold white]",
        box=box.ROUNDED,
        border_style="blue",
        show_header=False
    )
    
    table.add_column("Parameter", style="cyan", justify="left")
    table.add_column("Value", style="yellow", justify="right")
    
    for key, value in config.items():
        table.add_row(f"📌 {key}", str(value))
    
    console.print()
    console.print(table)
    console.print()


def print_early_stopping(epoch: int, patience_counter: int, patience: int):
    """Print early stopping message."""
    console.print()
    console.print(Panel(
        f"[bold yellow]Early stopping triggered at epoch {epoch}[/bold yellow]\n\n"
        f"No improvement for {patience_counter} epochs (patience: {patience})\n"
        f"Best model has been saved! 💾",
        title="[bold red]⏸️  Training Stopped[/bold red]",
        border_style="yellow",
        box=box.DOUBLE,
        padding=(1, 2)
    ))
    console.print()


def print_training_complete(best_val_loss: float, total_epochs: int):
    """Print training completion message."""
    console.print()
    console.print(Panel(
        f"[bold green]Training completed successfully! 🎉[/bold green]\n\n"
        f"Total epochs: {total_epochs}\n"
        f"Best validation loss: {best_val_loss:.4f}\n"
        f"Best model saved to: [cyan]outputs/checkpoints/best.pt[/cyan]",
        title="[bold green]✅ Training Complete[/bold green]",
        border_style="green",
        box=box.DOUBLE,
        padding=(1, 2)
    ))
    console.print()


def create_progress_bar(description: str = "Processing"):
    """Create a beautiful progress bar."""
    return Progress(
        SpinnerColumn(),
        TextColumn("[bold cyan]{task.description}[/bold cyan]"),
        BarColumn(complete_style="green", finished_style="bold green"),
        TaskProgressColumn(),
        TimeRemainingColumn(),
        console=console
    )


def print_evaluation_results(perplexity: float, bleu: float, samples_count: int):
    """Print evaluation results in a beautiful format."""
    
    # Main results table
    table = Table(
        title="[bold white]📊 Evaluation Results[/bold white]",
        box=box.DOUBLE_EDGE,
        border_style="green",
        show_header=True,
        header_style="bold magenta"
    )
    
    table.add_column("Metric", style="cyan", justify="left", width=20)
    table.add_column("Score", style="green", justify="right", width=15)
    table.add_column("Rating", style="yellow", justify="center", width=10)
    
    # Perplexity rating
    if perplexity < 3:
        ppl_rating = "⭐⭐⭐⭐⭐"
    elif perplexity < 5:
        ppl_rating = "⭐⭐⭐⭐"
    elif perplexity < 10:
        ppl_rating = "⭐⭐⭐"
    elif perplexity < 20:
        ppl_rating = "⭐⭐"
    else:
        ppl_rating = "⭐"
    
    # BLEU rating
    if bleu > 80:
        bleu_rating = "⭐⭐⭐⭐⭐"
    elif bleu > 60:
        bleu_rating = "⭐⭐⭐⭐"
    elif bleu > 40:
        bleu_rating = "⭐⭐⭐"
    elif bleu > 20:
        bleu_rating = "⭐⭐"
    else:
        bleu_rating = "⭐"
    
    table.add_row("🎯 Perplexity", f"{perplexity:.3f}", ppl_rating)
    table.add_row("📝 BLEU Score", f"{bleu:.2f}", bleu_rating)
    table.add_row("📊 Samples", f"{samples_count:,}", "—")
    
    console.print()
    console.print(table)
    console.print()
    
    # Additional info
    info_text = Text()
    info_text.append("\n💡 ", style="bold yellow")
    info_text.append("Lower perplexity is better (model is less 'confused')\n", style="dim")
    info_text.append("💡 ", style="bold yellow")
    info_text.append("Higher BLEU score is better (0-100 scale)\n", style="dim")
    
    console.print(info_text)


def print_spinner_message(message: str):
    """Print a message with a spinner."""
    with console.status(f"[bold cyan]{message}...", spinner="dots"):
        time.sleep(0.5)
