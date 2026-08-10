from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rigorous_study.config import load_config
from rigorous_study.splitting import create_manifest, save_manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Create deterministic grouped synthetic train/validation/test manifests.")
    parser.add_argument("--config", default=str(ROOT / "configs" / "original_bands.json"))
    parser.add_argument("--seed", type=int, default=None, help="Override grouped split seed.")
    parser.add_argument("--output-dir", default=None, help="Manifest output directory.")
    parser.add_argument("--contiguous", action="store_true", help="Use sorted contiguous frame groups; useful only for auditing the legacy reserved partition.")
    args = parser.parse_args()
    config = load_config(args.config)
    if args.contiguous:
        config["split"]["method"] = "contiguous_grouped"
    manifest, summary = create_manifest(config, seed=args.seed)
    output_dir = Path(args.output_dir) if args.output_dir else ROOT / config["reporting"]["output_root"] / "manifests"
    save_manifest(manifest, summary, output_dir)
    print(f"Saved {len(manifest)} manifest rows to {output_dir}")
    print(summary)


if __name__ == "__main__":
    main()
