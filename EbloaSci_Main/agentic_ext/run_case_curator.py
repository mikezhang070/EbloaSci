from __future__ import annotations

import argparse
import json

from agentic_ext.agents.case_curator_agent import CaseCuratorAgent


def main() -> None:
    parser = argparse.ArgumentParser(description="Normalize messy outbreak documents into an EbloaSci dataset.")
    parser.add_argument("--input", required=True, help="Input file or directory containing txt, md, csv, json, html, docx, or pdf files.")
    parser.add_argument("--output_dir", required=True, help="Output dataset directory.")
    parser.add_argument("--dataset_name", default="curated_outbreak")
    parser.add_argument("--default_location", default="unknown")
    parser.add_argument("--population_total", type=float, default=None)
    args = parser.parse_args()

    report = CaseCuratorAgent(default_location=args.default_location, population_total=args.population_total).run(
        input_path=args.input,
        output_dir=args.output_dir,
        dataset_name=args.dataset_name,
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
