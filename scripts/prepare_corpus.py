"""Utility for building a large training corpus by merging local raw files
and optional Hugging Face datasets.

Usage examples
--------------
python scripts/prepare_corpus.py \
    --data-dir data/raw \
    --output data/processed/combined_corpus.txt \
    --huggingface-datasets wikitext:train codeparrot/codeparrot-clean:train

python scripts/prepare_corpus.py \
    --data-dir data/raw \
    --output data/processed/weighted.txt \
    --oversample gpt4mini_writing_manual.txt:3 gpt4mini_debugging_cases.txt:2
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Iterable, List, Optional, Tuple

try:
    from datasets import load_dataset  # type: ignore
except ImportError:  # pragma: no cover
    load_dataset = None  # type: ignore


def iter_local_files(data_dir: Path, oversample: List[Tuple[str, int]]) -> Iterable[str]:
    files = sorted(p for p in data_dir.glob("*.txt") if p.is_file())
    weights = {name: factor for name, factor in oversample}
    for path in files:
        text = path.read_text(encoding="utf-8")
        repeat = weights.get(path.name, 1)
        for _ in range(repeat):
            yield f"\n# File: {path.name}\n{text.strip()}\n"


PRESET_FILE = Path(__file__).with_name("dataset_presets.json")


def load_preset(name: str) -> dict:
    if not PRESET_FILE.exists():
        raise FileNotFoundError(
            f"Preset '{name}' requested, but {PRESET_FILE} is missing."
        )
    presets = json.loads(PRESET_FILE.read_text(encoding="utf-8"))
    if name not in presets:
        raise KeyError(
            f"Preset '{name}' not found. Available: {', '.join(presets.keys())}"
        )
    return presets[name]


def iter_hf_datasets(dataset_specs: List[str]) -> Iterable[str]:
    if not dataset_specs:
        return
    if load_dataset is None:
        raise RuntimeError(
            "`datasets` package is required to fetch Hugging Face corpora. "
            "Install it via `pip install datasets`."
        )
    for spec in dataset_specs:
        if ":" in spec:
            name, split = spec.split(":", 1)
        else:
            name, split = spec, "train"
        ds = load_dataset(name, split=split)
        for row in ds:
            text = row.get("text") or row.get("content") or ""
            if not text:
                continue
            yield text.strip() + "\n"


def build_corpus(args: argparse.Namespace) -> None:
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    oversample = []
    for item in args.oversample:
        name, factor = item.split(":", 1)
        oversample.append((name, int(factor)))

    limit_bytes: Optional[int] = None
    if args.target_size_mb:
        limit_bytes = int(args.target_size_mb * 1_000_000)
        print(f"🧮 Target size: {args.target_size_mb} MB (~{limit_bytes / 1e6:.2f} MB)")

    written = 0

    def maybe_write(fout, chunk: str) -> bool:
        nonlocal written
        data = (chunk.rstrip() + "\n\n").encode("utf-8")
        if limit_bytes and written + len(data) > limit_bytes:
            return True
        fout.buffer.write(data)
        written += len(data)
        return False

    with output_path.open("w", encoding="utf-8") as fout:
        for chunk in iter_local_files(Path(args.data_dir), oversample):
            if maybe_write(fout, chunk):
                break
        else:
            for chunk in iter_hf_datasets(args.huggingface_datasets):
                if maybe_write(fout, chunk):
                    break

    final_mb = output_path.stat().st_size / 1e6
    print(f"✅ Corpus assembled at {output_path} (~{final_mb:.2f} MB)")


def parse_args(argv: List[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Merge local raw files into a single corpus")
    parser.add_argument("--data-dir", default="data/raw", help="Folder with .txt files")
    parser.add_argument("--output", default="data/processed/corpus.txt", help="Where to write merged corpus")
    parser.add_argument(
        "--huggingface-datasets",
        nargs="*",
        default=[],
        help="Optional list like 'wikitext:train' or 'codeparrot/codeparrot-clean:train'",
    )
    parser.add_argument(
        "--oversample",
        nargs="*",
        default=[],
        help="Optional weighting rules file.txt:factor (e.g. gpt4mini_writing_manual.txt:3)",
    )
    parser.add_argument(
        "--preset",
        default=None,
        help="Name of preset defined in dataset_presets.json (e.g. 5gb_mix)",
    )
    parser.add_argument(
        "--target-size-mb",
        type=float,
        default=None,
        help="Stop writing once corpus reaches this size",
    )
    return parser.parse_args(argv)


if __name__ == "__main__":
    args = parse_args(sys.argv[1:])
    if args.preset:
        preset = load_preset(args.preset)
        preset_hf = preset.get("huggingface_datasets", [])
        preset_over = preset.get("oversample", [])
        args.huggingface_datasets = preset_hf + args.huggingface_datasets
        args.oversample = preset_over + args.oversample
        if args.target_size_mb is None and "target_size_mb" in preset:
            args.target_size_mb = float(preset["target_size_mb"])
        if preset.get("description"):
            print(f"📦 Using preset '{args.preset}': {preset['description']}")
    build_corpus(args)
