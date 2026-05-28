from __future__ import annotations

import argparse
import json

from agentic_ext.agents.ebloa_agent import EbloaAgent


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the EbloaSci ebola virus disease forecasting agent.")
    parser.add_argument("--dataset_dir", default=EbloaAgent.DEFAULT_DATASET)
    parser.add_argument("--output_dir", default="")
    parser.add_argument("--num_slices", type=int, default=None)
    args = parser.parse_args()

    result = EbloaAgent(
        dataset_dir=args.dataset_dir,
        output_dir=args.output_dir or None,
        num_slices=args.num_slices,
    ).run()
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
