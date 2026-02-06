from __future__ import annotations

import argparse
from pathlib import Path

from PIL import Image


def make_gif(input_dir: str | Path, output_path: str | Path, pattern: str = "*.jpg", duration_ms: int = 250) -> Path:
    in_dir = Path(input_dir)
    out_path = Path(output_path)
    files = sorted(in_dir.glob(pattern))
    if not files:
        raise FileNotFoundError(f"No images matched {pattern} in {in_dir}")
    frames = [Image.open(p) for p in files]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(
        out_path,
        save_all=True,
        append_images=frames[1:],
        duration=duration_ms,
        loop=0,
    )
    return out_path


def _main() -> None:
    parser = argparse.ArgumentParser(description="Create GIF from image sequence")
    parser.add_argument("--input-dir", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--pattern", default="*.jpg")
    parser.add_argument("--duration-ms", type=int, default=250)
    args = parser.parse_args()
    out = make_gif(
        input_dir=args.input_dir,
        output_path=args.output,
        pattern=args.pattern,
        duration_ms=args.duration_ms,
    )
    print(str(out.resolve()))


if __name__ == "__main__":
    _main()

