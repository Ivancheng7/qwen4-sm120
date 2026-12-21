#!/usr/bin/env python3
"""
Thin tokenizer CLI for real Qwen4-35B-A3B prompts & outputs.
Uses the official Qwen4 tokenizer.json (read-only) for prompt -> token_ids
and token_ids -> UTF-8 text. Never runs any neural network forward pass.
"""

import argparse
import os
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
_MODEL_DIR = Path(os.environ.get("QWEN4_MODEL_DIR", str(_REPO_ROOT / "models")))
_BENCH_DIR = Path(os.environ.get("QWEN4_BENCH_DIR", str(_REPO_ROOT.parent / "qwen4-sm120-bench")))


def _default_tokenizer_json() -> str:
    env_val = os.environ.get("QWEN4_TOKENIZER_JSON")
    if env_val:
        return env_val
    for cand in (
        _MODEL_DIR / "tokenizer.json",
        _BENCH_DIR / "models" / "Qwen4-35B-A3B-EXL3-v2-16GB" / "tokenizer.json",
    ):
        if cand.is_file():
            return str(cand)
    return str(_MODEL_DIR / "tokenizer.json")


DEFAULT_TOKENIZER_JSON = _default_tokenizer_json()


def load_tokenizer(path: str):
    try:
        from tokenizers import Tokenizer
    except ImportError as exc:
        sys.stderr.write(
            f"ERROR: 'tokenizers' package not found ({exc}). "
            "Install with `pip install tokenizers` or run inside your ops venv.\n"
        )
        sys.exit(2)
    if not os.path.isfile(path):
        sys.stderr.write(f"ERROR: tokenizer file not found: {path}\n")
        sys.exit(2)
    return Tokenizer.from_file(path)


def format_chat_prompt(user_text: str, system_text: str = "", no_think: bool = True) -> str:
    parts = []
    if system_text:
        parts.append(f"<|im_start|>system\n{system_text}<|im_end|>\n")
    parts.append(f"<|im_start|>user\n{user_text}<|im_end|>\n")
    parts.append("<|im_start|>assistant\n")
    if no_think:
        parts.append("<think>\n\n</think>\n\n")
    return "".join(parts)


def main() -> None:
    parser = argparse.ArgumentParser(description="Qwen4-35B-A3B tokenizer helper")
    parser.add_argument(
        "--tokenizer",
        default=DEFAULT_TOKENIZER_JSON,
        help="Path to Qwen4 tokenizer.json",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_enc = sub.add_parser("encode", help="Encode text to space-separated token IDs")
    p_enc.add_argument("--text", required=True, help="Raw or user prompt text")
    p_enc.add_argument("--chat", action="store_true", help="Wrap in Qwen4 chat template")
    p_enc.add_argument("--system", default="", help="Optional system prompt (with --chat)")
    p_enc.add_argument(
        "--think",
        action="store_true",
        help="Allow thinking mode (default skips empty <think> block when --chat is set)",
    )
    p_enc.add_argument("--csv", action="store_true", help="Output comma-separated IDs")

    p_dec = sub.add_parser("decode", help="Decode token IDs back to UTF-8 text")
    p_dec.add_argument("--ids", required=True, help="Comma- or space-separated token IDs")
    p_dec.add_argument(
        "--skip-special",
        action="store_true",
        help="Skip special tokens like <|im_end|>",
    )

    args = parser.parse_args()
    tok = load_tokenizer(args.tokenizer)

    if args.cmd == "encode":
        text = args.text
        if args.chat:
            text = format_chat_prompt(text, system_text=args.system, no_think=(not args.think))
        enc = tok.encode(text, add_special_tokens=True)
        sep = "," if args.csv else " "
        print(sep.join(str(i) for i in enc.ids))
    elif args.cmd == "decode":
        raw = args.ids.replace(",", " ").split()
        ids = [int(x) for x in raw if x.strip()]
        text = tok.decode(ids, skip_special_tokens=args.skip_special)
        sys.stdout.write(text)
        if not text.endswith("\n"):
            sys.stdout.write("\n")


if __name__ == "__main__":
    main()
