"""Compare a candidate ensemble metrics.json with the deployed one."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from vandalbot.update_check import compare_models


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidate", required=True)
    parser.add_argument("--current", required=True)
    parser.add_argument("--target-precision", type=float, default=0.995)
    parser.add_argument("--tolerance", type=float, default=0.002)
    parser.add_argument("--min-improvement", type=float, default=0.001)
    args = parser.parse_args(argv)

    candidate = json.loads(Path(args.candidate).read_text(encoding="utf-8"))
    current = json.loads(Path(args.current).read_text(encoding="utf-8"))
    decision = compare_models(
        candidate,
        current,
        target_precision=args.target_precision,
        tolerance=args.tolerance,
        min_improvement=args.min_improvement,
    )
    print(
        json.dumps(
            {
                "promote": decision.promote,
                "reason": decision.reason,
                "candidate_val_ap": candidate.get("val", {}).get("average_precision"),
                "current_val_ap": current.get("val", {}).get("average_precision"),
                "candidate_test": candidate.get("test", {}),
                "current_test": current.get("test", {}),
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0 if decision.promote else 2


if __name__ == "__main__":
    raise SystemExit(main())
