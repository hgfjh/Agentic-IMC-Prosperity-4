import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Dict, List

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from replay_utils import DEFAULT_PATH_PROFILE_SUITE


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run diversified offline approval across multiple masked-path profiles.")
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
    parser.add_argument("--seeds", type=int, default=6)
    parser.add_argument("--queue-share", type=float, default=0.50)
    parser.add_argument("--expect-pepper-unchanged", action="store_true")
    parser.add_argument("--focus-product", type=str, default=None)
    parser.add_argument("--profiles", nargs="+", default=DEFAULT_PATH_PROFILE_SUITE)
    parser.add_argument("--label", type=str, default="candidate")
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "tasks" / "generated" / "diversified_offline_approval.json",
    )
    return parser.parse_args()


def run_python(script_name: str, args: List[str]) -> None:
    script_path = SCRIPTS / script_name
    subprocess.run([sys.executable, str(script_path), *args], check=True)


def load_json(path: Path) -> Dict:
    return json.loads(path.read_text())


def aggregate_verdict(profile_outputs: Dict[str, Dict]) -> Dict[str, object]:
    verdict_counts: Dict[str, int] = {}
    material_effect_profiles: List[str] = []
    indistinguishable_profiles: List[str] = []
    eligible_profiles: List[str] = []
    human_review_profiles: List[str] = []
    reject_profiles: List[str] = []
    containment_fail_profiles: List[str] = []

    for profile, output in profile_outputs.items():
        verdict = output["recommendation"]["verdict"]
        verdict_counts[verdict] = verdict_counts.get(verdict, 0) + 1
        if output.get("bundle_gates", {}).get("candidate_has_material_local_effect", False):
            material_effect_profiles.append(profile)
        if verdict == "indistinguishable_local":
            indistinguishable_profiles.append(profile)
        if verdict == "eligible_for_official_batch":
            eligible_profiles.append(profile)
        if verdict == "needs_human_review":
            human_review_profiles.append(profile)
        if verdict == "reject_local":
            reject_profiles.append(profile)
        focus_product = output.get("metadata", {}).get("focus_product")
        attr_gates = output.get("attribution_gates", {})
        containment_pass = (
            attr_gates.get("cross_product_containment_pass", True)
            if focus_product != "INTARIAN_PEPPER_ROOT"
            else attr_gates.get("worst_osmium_bucket_edge_delta", 0.0) >= 0.0
        )
        if not containment_pass:
            containment_fail_profiles.append(profile)

    profiles = list(profile_outputs)
    if all(output["recommendation"]["verdict"] == "self_check_pass" for output in profile_outputs.values()):
        verdict = "self_check_pass"
        reasons: List[str] = []
    elif len(indistinguishable_profiles) == len(profiles):
        verdict = "indistinguishable_local"
        reasons = ["indistinguishable_on_all_profiles"]
    elif not material_effect_profiles:
        verdict = "reject_local"
        reasons = ["no_material_effect_on_any_profile"]
    elif containment_fail_profiles:
        verdict = "reject_local"
        reasons = ["cross_product_damage_in_diversified_profile"]
    elif reject_profiles:
        verdict = "reject_local"
        reasons = ["reject_local_in_trusted_profile"]
    elif eligible_profiles and human_review_profiles:
        verdict = "needs_human_review"
        reasons = ["mixed_eligible_and_human_review_profiles"]
    elif eligible_profiles:
        verdict = "eligible_for_official_batch"
        reasons = []
    elif human_review_profiles:
        verdict = "needs_human_review"
        reasons = []
    else:
        verdict = "reject_local"
        reasons = ["no_profile_reached_local_approval"]

    return {
        "verdict": verdict,
        "reasons": reasons,
        "verdict_counts": verdict_counts,
        "material_effect_profiles": material_effect_profiles,
        "indistinguishable_profiles": indistinguishable_profiles,
        "eligible_profiles": eligible_profiles,
        "human_review_profiles": human_review_profiles,
        "reject_profiles": reject_profiles,
        "containment_fail_profiles": containment_fail_profiles,
    }


def main() -> None:
    args = parse_args()
    output_dir = args.output.parent
    base_name = args.output.stem
    profile_outputs: Dict[str, Dict] = {}
    artifact_paths: Dict[str, str] = {}

    for profile in args.profiles:
        profile_output = output_dir / f"{base_name}_{profile}.json"
        run_args = [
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
            profile,
            "--label",
            f"{args.label}_{profile}",
            "--output",
            str(profile_output),
        ]
        if args.expect_pepper_unchanged:
            run_args.append("--expect-pepper-unchanged")
        if args.focus_product:
            run_args.extend(["--focus-product", args.focus_product])
        run_python("run_offline_approval.py", run_args)
        profile_outputs[profile] = load_json(profile_output)
        artifact_paths[profile] = str(profile_output)

    suite_summary = aggregate_verdict(profile_outputs)
    output = {
        "metadata": {
            "label": args.label,
            "baseline": str(args.baseline),
            "challenger": str(args.challenger),
            "prices_root": str(args.prices_root),
            "mask_probability": args.mask_prob,
            "seeds": args.seeds,
            "queue_share": args.queue_share,
            "profiles": args.profiles,
            "expect_pepper_unchanged": args.expect_pepper_unchanged,
            "focus_product": args.focus_product,
        },
        "profile_artifacts": artifact_paths,
        "profile_outputs": profile_outputs,
        "suite_summary": suite_summary,
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2, sort_keys=True))
    print(f"Wrote diversified offline approval to {args.output}")


if __name__ == "__main__":
    main()
