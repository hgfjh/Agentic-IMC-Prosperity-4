import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path
from typing import Dict, List

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"

ASH_COATED_OSMIUM = "ASH_COATED_OSMIUM"
INTARIAN_PEPPER_ROOT = "INTARIAN_PEPPER_ROOT"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run full local approval bundle for a challenger.")
    parser.add_argument(
        "--baseline",
        type=Path,
        default=ROOT / "PERFORMANCE_LOGS" / "ROUND_2_TEST" / "293705.py",
    )
    parser.add_argument(
        "--challenger",
        type=Path,
        default=ROOT / "algorithm.py",
    )
    parser.add_argument("--prices-root", type=Path, default=ROOT / "ROUND_2")
    parser.add_argument("--mask-prob", type=float, default=0.20)
    parser.add_argument("--seeds", type=int, default=12)
    parser.add_argument("--queue-share", type=float, default=0.50)
    parser.add_argument("--path-profile", type=str, default="iid")
    parser.add_argument("--expect-pepper-unchanged", action="store_true")
    parser.add_argument(
        "--focus-product",
        choices=[ASH_COATED_OSMIUM, INTARIAN_PEPPER_ROOT],
        default=ASH_COATED_OSMIUM,
    )
    parser.add_argument("--label", type=str, default="candidate")
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "tasks" / "generated" / "offline_approval_bundle.json",
    )
    return parser.parse_args()


def run_python(script_name: str, args: List[str]) -> Path:
    script_path = SCRIPTS / script_name
    subprocess.run([sys.executable, str(script_path), *args], check=True)
    output_index = args.index("--output") + 1
    return Path(args[output_index])


def load_json(path: Path) -> Dict:
    return json.loads(path.read_text())


def same_file_content(path_a: Path, path_b: Path) -> bool:
    return hashlib.sha256(path_a.read_bytes()).hexdigest() == hashlib.sha256(path_b.read_bytes()).hexdigest()


def bucket_locality_diagnostic(scorecard: Dict, attribution: Dict, focus_product: str) -> Dict[str, object]:
    bucket_summary = scorecard.get("bucket_summary", {})
    delta_bucket_summary = attribution.get("delta_bucket_summary", {})
    focus_buckets = {
        bucket: stats
        for bucket, stats in bucket_summary.items()
        if bucket.startswith(f"{focus_product}|")
    }
    max_diff_rate = max((stats.get("diff_rate", 0.0) for stats in focus_buckets.values()), default=0.0)
    diff_threshold = max(0.01, 0.20 * max_diff_rate)
    direct_buckets = sorted(
        bucket for bucket, stats in focus_buckets.items() if stats.get("diff_rate", 0.0) >= diff_threshold
    )

    def is_one_sided_tight(bucket: str) -> bool:
        return "|spread=tight" in bucket and ("|one=1|" in bucket or "|one=-1|" in bucket)

    def is_carry_dominant(stats: Dict[str, float]) -> bool:
        total_edge = abs(stats.get("total_edge_pnl", 0.0))
        if total_edge <= 0.0:
            return False
        carry = abs(stats.get("inventory_carry_pnl", 0.0))
        fill_rate = abs(stats.get("avg_total_fill_qty_per_step", 0.0))
        return carry >= 0.90 * total_edge and fill_rate <= 0.01

    direct_abs_edge = 0.0
    downstream_one_sided_abs = 0.0
    strongest_abs_bucket = None
    strongest_abs_edge = 0.0
    strongest_abs_bucket_is_direct = False
    strongest_abs_bucket_is_carry_dominant = False

    for bucket, stats in delta_bucket_summary.items():
        if not bucket.startswith(f"{focus_product}|"):
            continue
        abs_edge = abs(stats.get("total_edge_pnl", 0.0))
        if bucket in direct_buckets:
            direct_abs_edge += abs_edge
        elif is_one_sided_tight(bucket) and is_carry_dominant(stats):
            downstream_one_sided_abs += abs_edge
        if abs_edge > strongest_abs_edge:
            strongest_abs_edge = abs_edge
            strongest_abs_bucket = bucket
            strongest_abs_bucket_is_direct = bucket in direct_buckets
            strongest_abs_bucket_is_carry_dominant = is_carry_dominant(stats)

    dominance_ratio = downstream_one_sided_abs / max(1.0, direct_abs_edge)
    locality_pass = strongest_abs_bucket_is_direct or dominance_ratio <= 2.0
    return {
        "direct_buckets": direct_buckets,
        "direct_bucket_threshold": diff_threshold,
        "direct_abs_edge": direct_abs_edge,
        "downstream_one_sided_carry_abs": downstream_one_sided_abs,
        "dominance_ratio": dominance_ratio,
        "strongest_abs_bucket": strongest_abs_bucket,
        "strongest_abs_bucket_is_direct": strongest_abs_bucket_is_direct,
        "strongest_abs_bucket_is_carry_dominant": strongest_abs_bucket_is_carry_dominant,
        "locality_pass": locality_pass,
    }


def classify(
    scorecard: Dict,
    proxy: Dict,
    attribution: Dict,
    baseline_path: Path,
    challenger_path: Path,
    focus_product: str,
) -> Dict[str, object]:
    product_summary = scorecard.get("product_summary", {})
    osmium_drift = product_summary.get(ASH_COATED_OSMIUM, {}).get("diff_rate", 0.0)
    pepper_drift = product_summary.get(INTARIAN_PEPPER_ROOT, {}).get("diff_rate", 0.0)
    other_product = INTARIAN_PEPPER_ROOT if focus_product == ASH_COATED_OSMIUM else ASH_COATED_OSMIUM

    proxy_gates = proxy.get("gates", {})
    attr_gates = attribution.get("gates", {})
    target_short = "osmium" if focus_product == ASH_COATED_OSMIUM else "pepper"
    ranked = attribution.get("ranked_deltas", {})
    strongest_target = (
        ranked.get("osmium_positive", [{}])[0]
        if focus_product == ASH_COATED_OSMIUM and ranked.get("osmium_positive")
        else ranked.get("pepper_positive", [{}])[0]
        if focus_product == INTARIAN_PEPPER_ROOT and ranked.get("pepper_positive")
        else {}
    )
    worst_other = (
        ranked.get("pepper_negative", [{}])[0]
        if other_product == INTARIAN_PEPPER_ROOT and ranked.get("pepper_negative")
        else ranked.get("osmium_negative", [{}])[0]
        if other_product == ASH_COATED_OSMIUM and ranked.get("osmium_negative")
        else {}
    )
    target_drift = product_summary.get(focus_product, {}).get("diff_rate", 0.0)
    other_drift = product_summary.get(other_product, {}).get("diff_rate", 0.0)
    locality = bucket_locality_diagnostic(scorecard, attribution, focus_product)

    self_check_exact_pass = (
        osmium_drift == 0.0
        and pepper_drift == 0.0
        and not proxy_gates.get("material_fill_change_pass", False)
        and proxy_gates.get("median_total_pnl_delta", 0.0) == 0.0
        and proxy_gates.get("median_max_drawdown_delta", 0.0) == 0.0
        and attr_gates.get("positive_bucket_count", 0) == 0
        and attr_gates.get("negative_bucket_count", 0) == 0
    )

    verdict = "reject_local"
    reasons: List[str] = []

    if self_check_exact_pass and same_file_content(baseline_path, challenger_path):
        return {
            "verdict": "self_check_pass",
            "reasons": [],
            "osmium_diff_rate": osmium_drift,
            "pepper_diff_rate": pepper_drift,
            "focus_product": focus_product,
            "target_diff_rate": target_drift,
            "other_diff_rate": other_drift,
            "locality": locality,
            "strongest_target_bucket": strongest_target,
            "worst_other_bucket": worst_other,
            "self_check_exact_pass": True,
        }
    if self_check_exact_pass:
        return {
            "verdict": "indistinguishable_local",
            "reasons": ["indistinguishable_on_local_sample"],
            "osmium_diff_rate": osmium_drift,
            "pepper_diff_rate": pepper_drift,
            "focus_product": focus_product,
            "target_diff_rate": target_drift,
            "other_diff_rate": other_drift,
            "locality": locality,
            "strongest_target_bucket": strongest_target,
            "worst_other_bucket": worst_other,
            "self_check_exact_pass": False,
        }

    if osmium_drift <= 0.0 and pepper_drift <= 0.0:
        reasons.append("no_material_policy_drift")
    if not proxy_gates.get("material_fill_change_pass", False):
        reasons.append("no_material_fill_change")
    if proxy_gates.get("median_total_pnl_delta", 0.0) <= 0.0:
        reasons.append("non_positive_proxy_total")
    if proxy_gates.get("q1_total_pnl_delta", 0.0) < 0.0:
        reasons.append("negative_proxy_q1")
    if not proxy_gates.get("incremental_value_gate_pass", False):
        reasons.append("no_incremental_proxy_value")
    target_edge_pass = (
        attr_gates.get("osmium_incremental_edge_pass", False)
        if focus_product == ASH_COATED_OSMIUM
        else attr_gates.get("pepper_incremental_edge_pass", False)
    )
    containment_pass = (
        attr_gates.get("cross_product_containment_pass", False)
        if other_product == INTARIAN_PEPPER_ROOT
        else attr_gates.get("worst_osmium_bucket_edge_delta", 0.0) >= 0.0
    )
    if not target_edge_pass:
        reasons.append(f"no_positive_{focus_product.lower()}_bucket_edge")
    if not containment_pass:
        reasons.append(f"negative_{other_product.lower()}_bucket_edge")
    if focus_product == INTARIAN_PEPPER_ROOT and not locality.get("locality_pass", True):
        reasons.append("target_edge_not_localized")
    if focus_product == INTARIAN_PEPPER_ROOT and proxy_gates.get("median_pepper_markout_delta", 0.0) <= 0.0:
        reasons.append("no_positive_target_markout")
    if proxy_gates.get(f"{target_short}_carry_share", 0.0) > 0.80:
        reasons.append("carry_dominant_target_edge")

    if not reasons:
        verdict = "eligible_for_official_batch"
    elif (
        proxy_gates.get("material_fill_change_pass", False)
        and proxy_gates.get("median_total_pnl_delta", 0.0) > 0.0
        and proxy_gates.get("q1_total_pnl_delta", 0.0) >= 0.0
        and target_edge_pass
        and containment_pass
        and "target_edge_not_localized" not in reasons
        and "carry_dominant_target_edge" not in reasons
        and "no_positive_target_markout" not in reasons
        and "non_positive_proxy_total" not in reasons
        and "negative_proxy_q1" not in reasons
    ):
        verdict = "needs_human_review"

    return {
        "verdict": verdict,
        "reasons": reasons,
        "osmium_diff_rate": osmium_drift,
        "pepper_diff_rate": pepper_drift,
        "focus_product": focus_product,
        "target_diff_rate": target_drift,
        "other_diff_rate": other_drift,
        "locality": locality,
        "strongest_target_bucket": strongest_target,
        "worst_other_bucket": worst_other,
        "self_check_exact_pass": False,
    }


def main() -> None:
    args = parse_args()
    base_name = args.output.stem
    output_dir = args.output.parent
    scorecard_path = output_dir / f"{base_name}_scorecard.json"
    proxy_path = output_dir / f"{base_name}_proxy.json"
    attribution_path = output_dir / f"{base_name}_attribution.json"

    scorecard_args = [
        "--baseline",
        str(args.baseline),
        "--challenger",
        str(args.challenger),
        "--prices-root",
        str(args.prices_root),
        "--output",
        str(scorecard_path),
    ]
    if args.expect_pepper_unchanged:
        scorecard_args.append("--expect-pepper-unchanged")
    run_python("score_challenger.py", scorecard_args)

    run_python(
        "proxy_replay_compare.py",
        [
            "--baseline",
            str(args.baseline),
            "--challenger",
            str(args.challenger),
            "--prices-root",
            str(args.prices_root),
            "--mask-prob",
            str(args.mask_prob),
            "--seeds",
            str(args.seeds),
            "--queue-share",
            str(args.queue_share),
            "--path-profile",
            str(args.path_profile),
            "--output",
            str(proxy_path),
        ],
    )

    run_python(
        "proxy_bucket_attribution.py",
        [
            "--baseline",
            str(args.baseline),
            "--challenger",
            str(args.challenger),
            "--prices-root",
            str(args.prices_root),
            "--mask-prob",
            str(args.mask_prob),
            "--seeds",
            str(args.seeds),
            "--queue-share",
            str(args.queue_share),
            "--path-profile",
            str(args.path_profile),
            "--output",
            str(attribution_path),
        ],
    )

    scorecard = load_json(scorecard_path)
    proxy = load_json(proxy_path)
    attribution = load_json(attribution_path)
    recommendation = classify(scorecard, proxy, attribution, args.baseline, args.challenger, args.focus_product)

    output = {
        "metadata": {
            "label": args.label,
            "baseline": str(args.baseline),
            "challenger": str(args.challenger),
            "prices_root": str(args.prices_root),
            "mask_probability": args.mask_prob,
            "seeds": args.seeds,
            "queue_share": args.queue_share,
            "path_profile": args.path_profile,
            "expect_pepper_unchanged": args.expect_pepper_unchanged,
            "focus_product": args.focus_product,
        },
        "artifacts": {
            "scorecard": str(scorecard_path),
            "proxy_replay": str(proxy_path),
            "proxy_bucket_attribution": str(attribution_path),
        },
        "bundle_gates": {
            "self_check_exact_pass": recommendation.get("self_check_exact_pass", False),
            "candidate_has_material_local_effect": scorecard.get("product_summary", {}).get(ASH_COATED_OSMIUM, {}).get("diff_rate", 0.0) > 0.0
            or scorecard.get("product_summary", {}).get(INTARIAN_PEPPER_ROOT, {}).get("diff_rate", 0.0) > 0.0
            or proxy.get("gates", {}).get("material_fill_change_pass", False),
        },
        "scorecard_gates": scorecard.get("gates", {}),
        "proxy_gates": proxy.get("gates", {}),
        "attribution_gates": attribution.get("gates", {}),
        "locality_gate": recommendation.get("locality", {}),
        "recommendation": recommendation,
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2, sort_keys=True))
    print(f"Wrote offline approval bundle to {args.output}")


if __name__ == "__main__":
    main()
