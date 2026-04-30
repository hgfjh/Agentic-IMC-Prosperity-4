import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from prosperity_research.official_calibration import save_official_promotion_calibration


def main() -> None:
    data = save_official_promotion_calibration()
    print(json.dumps(data, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
