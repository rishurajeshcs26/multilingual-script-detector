# Contributor: Rishu Rajesh / rishurajeshcs26
# Standalone CLI pipeline entry point for Project 11:
# Character N-Gram Language Identification & Malayalam Script Profiler

import argparse
import os
import sys

from src.ingestion import ingest_dataset
from src.analyzer import CharacterNgramIdentifier
from src.visualizer import generate_all_visuals


def parse_args():
    """Parse CLI arguments for input CSV, processed output dir, and report dir."""
    parser = argparse.ArgumentParser(
        description="Project 11: Character N-Gram Language Identification & Malayalam Script Profiler"
    )
    parser.add_argument(
        "--input",
        default=os.path.join("data", "raw", "language_detection_17_raw.csv"),
        help="Path to raw input CSV dataset (default: data/raw/language_detection_17_raw.csv)",
    )
    parser.add_argument(
        "--output-dir",
        default=os.path.join("data", "processed"),
        help="Directory for cleaned CSV and audit log (default: data/processed)",
    )
    parser.add_argument(
        "--report-dir",
        default="reports",
        help="Directory for generated figures and interactive dashboard (default: reports)",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    os.makedirs(args.report_dir, exist_ok=True)

    clean_file = os.path.join(args.output_dir, "clean_language_detection.csv")
    audit_file = os.path.join(args.output_dir, "lang_detect_audit.log")

    print("=" * 64)
    print("Project 11: Multilingual Script Detector Pipeline")
    print("=" * 64)

    # Phase 1: Ingestion (Q1-Q2)
    print("\n[Phase 1/3] Data Ingestion & Validation...")
    if os.path.exists(args.input) and os.path.getsize(args.input) > 0:
        counts = ingest_dataset(args.input, clean_file, audit_file)
        print(f"  Raw input       : {args.input}")
        print(f"  Valid records   : {counts['valid_records']}")
        print(f"  Invalid records : {counts['invalid_records']}")
        print(f"  Cleaned CSV     : {clean_file}")
        print(f"  Audit log       : {audit_file}")
    elif os.path.exists(clean_file) and os.path.getsize(clean_file) > 0:
        print(f"  Notice: Raw input '{args.input}' is missing or empty (0 bytes).")
        print(f"  Using existing cleaned dataset: {clean_file}")
    else:
        print(
            f"Error: Neither non-empty raw input '{args.input}' nor "
            f"cleaned dataset '{clean_file}' was found.",
            file=sys.stderr,
        )
        return 1

    # Phase 2: Analysis & Statistical Profiling (Q3-Q9)
    print("\n[Phase 2/3] Character N-Gram Analysis & Script Profiling (Q3-Q9)...")
    identifier = CharacterNgramIdentifier(file_path=clean_file, ngram_size=3)
    results = identifier.run_full_analysis(top_n=300)

    cos = results["cosine"]
    conf = results["confidence"]
    ols = results["ols"]
    print(f"  Cosine np.allclose verified : {cos['allclose_verified']}")
    print(f"  Overall accuracy            : {cos['accuracy'] * 100:.2f}%")
    print(
        f"  Mean confidence (std)       : {conf['mean_confidence']:.4f} "
        f"({conf['std_confidence']:.4f})"
    )
    print(
        f"  High-confidence (> {conf['threshold']}): "
        f"{conf['high_confidence_count']} / {conf['total_samples']} "
        f"({conf['high_confidence_pct']:.2f}%)"
    )
    print(
        f"  OLS R^2                     : {ols['r_squared']:.4f} "
        f"(slope={ols['slope']:.6f}, intercept={ols['intercept']:.4f})"
    )

    # Phase 3: Visualization & Interactive Dashboard (Q10-Q12)
    print("\n[Phase 3/3] Generating Visualizations & Interactive Dashboard (Q10-Q12)...")
    artifacts = generate_all_visuals(identifier, report_dir=args.report_dir)
    for label, path in artifacts.items():
        print(f"  {label:<22}: {path}")

    print("\nPipeline completed successfully.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
