#!/usr/bin/env python3
"""Generate RSK2RSKFULL exports from the v3.0.0+ test RSK files.

Applies typical post-processing (derive sea pressure, salinity, velocity)
and exports via RSK2RSKFULL so the output can be opened in Ruskin for
manual verification.

Usage:
    python tests/generate_rskfull_exports.py [--output-dir OUTPUT_DIR]

Output files are written to OUTPUT_DIR (default: output/).
"""

import argparse
import os
from pathlib import Path

from pyrsktools import RSK

HERE = Path(__file__).parent.resolve()
V300_DIR = HERE / "rsks" / "rsktools" / "v300"

TEST_FILES = [
    V300_DIR / "ful_cont_3.0.0_profiling.rsk",
    V300_DIR / "ful_cont_3.2.0_CPtest.rsk",
]


def export_rskfull(rsk_path: Path, output_dir: Path) -> str:
    print(f"\n{'='*60}")
    print(f"Processing: {rsk_path.name}")
    print(f"{'='*60}")

    with RSK(rsk_path.as_posix()) as rsk:
        rsk.readdata()
        print(f"  Channels: {len(rsk.channels)}")
        print(f"  Schedules: {rsk.scheduleNumber}")
        print(f"  Data rows: {sum(len(d) for d in rsk.dataArrays if d is not None)}")

        # Apply typical post-processing
        try:
            rsk.deriveseapressure()
            print("  Derived: sea pressure")
        except Exception as e:
            print(f"  Skip deriveseapressure: {e}")

        try:
            rsk.derivesalinity()
            print("  Derived: salinity")
        except Exception as e:
            print(f"  Skip derivesalinity: {e}")

        try:
            rsk.derivevelocity()
            print("  Derived: velocity")
        except Exception as e:
            print(f"  Skip derivevelocity: {e}")

        print(f"  Channels after derive: {len(rsk.channels)}")
        for ch in rsk.channels:
            print(f"    {ch.channelID:3d} {ch.shortName:8s} {ch._dbName}")

        output_name = rsk.RSK2RSKFULL(
            inputPath=rsk_path.as_posix(),
            outputDir=output_dir.as_posix(),
            suffix="rskfull_test",
        )

        output_path = output_dir / output_name
        print(f"\n  Exported: {output_path}")
        print(f"  Size: {output_path.stat().st_size / 1024:.1f} KB")

        # Quick sanity check — reload and print summary
        with RSK(output_path.as_posix()) as rsk2:
            rsk2.readdata()
            print(f"\n  Reload check:")
            print(f"    Channels: {len(rsk2.channels)}")
            print(f"    Data rows: {sum(len(d) for d in rsk2.dataArrays if d is not None)}")
            for ch in rsk2.channels:
                print(
                    f"      {ch.channelID:3d} {ch.shortName:8s} {ch._dbName:30s} label={ch.label!r}"
                )

    return output_path.as_posix()


def main():
    parser = argparse.ArgumentParser(description="Generate RSK2RSKFULL test exports")
    parser.add_argument(
        "--output-dir",
        "-o",
        default=HERE.parent / "output",
        type=Path,
        help="Output directory (default: output/)",
    )
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)

    outputs = []
    for rsk_path in TEST_FILES:
        if not rsk_path.exists():
            print(f"WARNING: {rsk_path} not found, skipping")
            continue

        # Remove existing output to avoid FileExistsError
        expected_out = args.output_dir / f"{rsk_path.stem}_rskfull_test.rsk"
        if expected_out.exists():
            expected_out.unlink()

        out = export_rskfull(rsk_path, args.output_dir)
        outputs.append(out)

    print(f"\n{'='*60}")
    print(f"Done. {len(outputs)} file(s) exported:")
    for o in outputs:
        print(f"  {o}")


if __name__ == "__main__":
    main()
