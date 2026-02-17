"""
VLM-based satellite image change detection CLI.

Usage:
    python run_detection.py before.jpg after.jpg
    python run_detection.py before.jpg after.jpg --quantization 4bit
    python run_detection.py before.jpg after.jpg --backend internvl2
    python run_detection.py before.jpg after.jpg --output-format json
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from dataclasses import asdict
from pathlib import Path


DEFAULT_MODEL_IDS = {
    "qwen2vl": "Qwen/Qwen2-VL-7B-Instruct",
    "internvl2": "OpenGVLab/InternVL2-8B",
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="run_detection",
        description="VLM-based satellite image change detection",
    )
    parser.add_argument(
        "image_a",
        type=Path,
        help="Path to Image A (the 'before' image)",
    )
    parser.add_argument(
        "image_b",
        type=Path,
        help="Path to Image B (the 'after' image)",
    )
    parser.add_argument(
        "--backend",
        choices=["qwen2vl", "internvl2"],
        default="qwen2vl",
        help="VLM backend (default: qwen2vl)",
    )
    parser.add_argument(
        "--model",
        default=None,
        help=(
            "HuggingFace model ID override. "
            "Defaults: qwen2vl -> Qwen/Qwen2-VL-7B-Instruct, "
            "internvl2 -> OpenGVLab/InternVL2-8B"
        ),
    )
    parser.add_argument(
        "--quantization",
        choices=["4bit", "8bit"],
        default=None,
        help="Weight quantization (requires bitsandbytes)",
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=1024,
        help="Maximum tokens to generate (default: 1024)",
    )
    parser.add_argument(
        "--output-format",
        choices=["json", "text"],
        default="text",
        help="Output format (default: text)",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable DEBUG logging",
    )
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    from config import ModelConfig
    from vlm_change_detection import ChangeDetector

    model_id = args.model or DEFAULT_MODEL_IDS[args.backend]

    cfg = ModelConfig(
        backend=args.backend,
        model_id=model_id,
        quantization=args.quantization,
        max_new_tokens=args.max_new_tokens,
    )

    detector = ChangeDetector(config=cfg)
    detector.load_model()

    result = detector.detect_changes(
        image_a_path=args.image_a,
        image_b_path=args.image_b,
    )

    if args.output_format == "json":
        print(json.dumps(asdict(result), indent=2))
    else:
        print("=" * 60)
        print("CONCLUSION")
        print("=" * 60)
        print(result.conclusion)
        print()
        print("=" * 60)
        print("DETAILED FINDINGS")
        print("=" * 60)
        if result.findings:
            for finding in result.findings:
                print(f"  * {finding}")
        else:
            print("  No significant changes detected.")
        print()


if __name__ == "__main__":
    main()
