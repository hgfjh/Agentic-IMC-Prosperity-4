from __future__ import annotations

import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from prosperity_research.candidate_preflight import build_report, discover, parse_args, preflight_path


def main() -> None:
    args = parse_args()
    paths = discover(args.paths or [], args.roots or [])
    report = build_report(
        paths,
        skip_incompatible_legacy=not args.fail_incompatible_legacy,
        require_official_upload_safe=args.require_official_upload_safe,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True))
    print(
        json.dumps(
            {key: report[key] for key in ("candidate_count", "pass_count", "skip_count", "fail_count")},
            sort_keys=True,
        )
    )
    if report["fail_count"] and not args.allow_failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
