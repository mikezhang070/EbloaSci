from __future__ import annotations

import argparse
import json

from agentic_ext.agents.self_correction_agent import SelfCorrectionAgent


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate previous EbloaSci forecasts against newly uploaded observations.")
    parser.add_argument("--task_config", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--previous_dir", default="")
    args = parser.parse_args()

    report = SelfCorrectionAgent(args.task_config).run(
        output_dir=args.output_dir,
        previous_dir=args.previous_dir or None,
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
