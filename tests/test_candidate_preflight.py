from __future__ import annotations

import importlib.util
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PREFLIGHT = ROOT / "scripts" / "preflight_candidates.py"


def load_preflight_module():
    spec = importlib.util.spec_from_file_location("candidate_preflight_for_tests", PREFLIGHT)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def write_candidate(name: str, source: str) -> Path:
    root = ROOT / "tests" / "_tmp" / "candidate_preflight"
    root.mkdir(parents=True, exist_ok=True)
    path = root / name
    path.write_text(source, newline="\n")
    return path


def test_candidate_preflight_accepts_current_base_trader_subclass() -> None:
    preflight = load_preflight_module()
    path = write_candidate(
        "good_candidate.py",
        "from algorithm import Trader as BaseTrader\n\nclass Trader(BaseTrader):\n    pass\n",
    )

    result = preflight.preflight_path(path)

    assert result["status"] == "pass"


def test_candidate_preflight_can_require_official_upload_safe_source() -> None:
    preflight = load_preflight_module()
    base = write_candidate(
        "wrapper_base.py",
        "class Trader:\n    def run(self, state):\n        return {}, 0, ''\n",
    )
    wrapper = write_candidate(
        "absolute_path_wrapper.py",
        "\n".join(
            [
                "import importlib.util",
                "from pathlib import Path",
                f"_p = Path({str(base)!r})",
                "_s = importlib.util.spec_from_file_location('_base', str(_p))",
                "_b = importlib.util.module_from_spec(_s)",
                "_s.loader.exec_module(_b)",
                "Trader = _b.Trader",
                "",
            ]
        ),
    )

    local_result = preflight.preflight_path(wrapper, use_cache=False)
    official_result = preflight.preflight_path(
        wrapper,
        use_cache=False,
        require_official_upload_safe=True,
    )

    assert local_result["status"] == "pass"
    assert local_result["official_upload_safe"] is False
    assert official_result["status"] == "fail"
    codes = {failure["code"] for failure in official_result["failures"] if failure["stage"] == "official_upload_safety"}
    assert {"dynamic_file_import", "local_absolute_path_literal"}.issubset(codes)


def test_official_upload_safety_rejects_algorithm_import_dependency() -> None:
    preflight = load_preflight_module()
    path = write_candidate(
        "algorithm_import_upload_candidate.py",
        "from algorithm import Trader\n",
    )

    result = preflight.preflight_path(path, require_official_upload_safe=True)

    assert result["status"] == "fail"
    assert any(
        failure.get("code") == "algorithm_import"
        for failure in result["failures"]
        if failure.get("stage") == "official_upload_safety"
    )


def test_candidate_preflight_catches_stale_import_and_current_signature() -> None:
    preflight = load_preflight_module()
    stale_import = write_candidate(
        "stale_import_candidate.py",
        "from algorithm import ASH_COATED_OSMIUM, Trader as BaseTrader\n\nclass Trader(BaseTrader):\n    pass\n",
    )
    bad_signature = write_candidate(
        "bad_signature_candidate.py",
        "from algorithm import Trader as BaseTrader\n\nclass Trader(BaseTrader):\n    def run(self):\n        return {}, 0, ''\n",
    )

    import_result = preflight.preflight_path(stale_import)
    signature_result = preflight.preflight_path(bad_signature)

    assert import_result["status"] == "fail"
    assert import_result["failures"][0]["stage"] == "import"
    assert signature_result["status"] == "fail"
    assert any(failure["stage"] == "signature" for failure in signature_result["failures"])


def test_candidate_preflight_can_skip_legacy_round12_archive_candidate() -> None:
    preflight = load_preflight_module()
    legacy = write_candidate(
        "legacy_round12_candidate.py",
        "from algorithm import ASH_COATED_OSMIUM, Trader as BaseTrader\n\nclass Trader(BaseTrader):\n    pass\n",
    )

    result = preflight.preflight_path(legacy, skip_incompatible_legacy=True)
    report = preflight.build_report([legacy], skip_incompatible_legacy=True)

    assert result["status"] == "skip"
    assert result["skip_reason"] == "legacy_algorithm_api_incompatible"
    assert result["compatibility"]["missing_symbols"] == ["ASH_COATED_OSMIUM"]
    assert report["skip_count"] == 1
    assert report["fail_count"] == 0


def test_candidate_preflight_catches_bad_order_shape() -> None:
    preflight = load_preflight_module()
    path = write_candidate(
        "bad_order_candidate.py",
        "from datamodel import Order\n\nclass Trader:\n    def run(self, state):\n        return {'VEV_4000': [Order('VEV_4500', 1, 1)]}, 0, ''\n",
    )

    result = preflight.preflight_path(path)

    assert result["status"] == "fail"
    assert any(failure["stage"] == "orders" for failure in result["failures"])


def test_candidate_preflight_enforces_current_round5_limits() -> None:
    preflight = load_preflight_module()
    path = write_candidate(
        "round5_limit_violation_candidate.py",
        "from datamodel import Order\n\nclass Trader:\n    def run(self, state):\n        return {'PEBBLES_XL': [Order('PEBBLES_XL', 1, 11)]}, 0, ''\n",
    )

    result = preflight.preflight_path(path)

    assert result["status"] == "fail"
    assert any("PEBBLES_XL buy limit exceeded" in message for failure in result["failures"] for message in failure.get("messages", []))


def test_round3_tail_scratch_candidates_skip_current_round5_preflight() -> None:
    preflight = load_preflight_module()
    paths = sorted((ROOT / "candidates" / "generated").glob("round3_tail_zero_bid_cap*__scratch.py"))
    results = [preflight.preflight_path(path, skip_incompatible_legacy=True) for path in paths]

    assert len(results) == 3
    assert all(result["status"] == "skip" for result in results)
    assert all(result["skip_reason"] == "legacy_algorithm_api_incompatible" for result in results)
    assert all("TAIL_LOTTERY_MAX_PROGRESS" in result["compatibility"]["missing_symbols"] for result in results)
