#!/usr/bin/env python3
"""Reject malformed, partial, forged-GPU or statistically invalid reports."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from phase2_orca import HarnessContractError, require
from phase4_benchmark import validate_report


def main() -> int:
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input",type=Path,required=True)
    p.add_argument("--require-backend",choices=["cpu","cuda"])
    opts=p.parse_args()
    try:
        report=json.loads(opts.input.read_text(encoding="utf-8"))
        validate_report(report)
        if opts.require_backend:
            require(report["backend"]==opts.require_backend,
                    "report backend does not match required target")
        print(json.dumps({"status":"validated","backend":report["backend"],
                          "profile":report["profile_id"],
                          "pairs":report["repetitions"],
                          "actual_gpu_events":report["gpu_runtime_verified"]}))
        return 0
    except (OSError,ValueError,KeyError,TypeError,HarnessContractError) as exc:
        print(f"invalid benchmark report: {exc}",file=sys.stderr)
        return 1


if __name__=="__main__":
    raise SystemExit(main())
