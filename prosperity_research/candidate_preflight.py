from __future__ import annotations

import argparse
import ast
import copy
import hashlib
import importlib.util
import inspect
import sys
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any, Dict, Iterable, List, Optional

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from datamodel import Listing, Observation, Order, OrderDepth, TradingState


FALLBACK_PRODUCT_DEPTHS = {
    "VELVETFRUIT_EXTRACT": (5293, 5298),
    "HYDROGEL_PACK": (10000, 10016),
    "VEV_4000": (1285, 1307),
    "VEV_4500": (787, 804),
    "VEV_5000": (293, 300),
    "VEV_5100": (199, 204),
    "VEV_5200": (118, 121),
    "VEV_5300": (57, 59),
    "VEV_5400": (20, 21),
    "VEV_5500": (6, 8),
    "VEV_6000": (0, 1),
    "VEV_6500": (0, 1),
}
FALLBACK_PRODUCTS = tuple(FALLBACK_PRODUCT_DEPTHS)
FALLBACK_LIMITS = {
    "HYDROGEL_PACK": 200,
    "VELVETFRUIT_EXTRACT": 200,
    **{product: 300 for product in FALLBACK_PRODUCTS if product.startswith("VEV_")},
}
_PREFLIGHT_CACHE: Dict[str, Dict[str, Any]] = {}
_MISSING = object()
LEGACY_ALGORITHM_SYMBOLS = frozenset(
    {
        "ASH_COATED_OSMIUM",
        "CLIFF_LOCK_END",
        "CLIFF_LOCK_START",
        "INTARIAN_PEPPER_ROOT",
        "DAY_END_TIMESTAMP",
        "HYDROGEL_PACK",
        "IV_SCALP_FLATTEN_PROGRESS",
        "MarketSnapshot",
        "ModelOutput",
        "OFFICIAL_HORIZON_TIMESTAMP",
        "TAIL_LOTTERY_MAX_PROGRESS",
        "TAIL_LOTTERY_SIGNAL_MIN",
        "TAIL_SYMBOLS",
        "VELVETFRUIT_EXTRACT",
    }
)


def discover(paths: Iterable[Path], roots: Iterable[Path]) -> List[Path]:
    found = {path.resolve() for path in paths if path.suffix == ".py"}
    for root in roots:
        if root.exists():
            found.update(path.resolve() for path in root.rglob("*.py") if "__pycache__" not in path.parts)
    return sorted(found, key=lambda path: str(path).lower())


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_module(path: Path, prefix: str = "candidate_preflight") -> Any:
    module_name = f"{prefix}_{hashlib.sha1(str(path).encode()).hexdigest()[:12]}"
    return _load_module_as(path, module_name)


def _load_module_as(path: Path, module_name: str) -> Any:
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot build import spec for {path}")
    module = importlib.util.module_from_spec(spec)
    previous = sys.modules.get(module_name, _MISSING)
    sys.modules[module_name] = module
    try:
        spec.loader.exec_module(module)
    except Exception:
        if previous is _MISSING:
            sys.modules.pop(module_name, None)
        else:
            sys.modules[module_name] = previous  # type: ignore[assignment]
        raise
    return module


def dummy_depth(bid: int, ask: int) -> OrderDepth:
    depth = OrderDepth()
    depth.buy_orders[bid] = 10
    depth.buy_orders[max(0, bid - 1)] = 10
    depth.sell_orders[ask] = -10
    depth.sell_orders[ask + 1] = -10
    return depth


def product_depths_for_base(base_module: Any) -> Dict[str, tuple[int, int]]:
    products = products_for_base(base_module)
    depths: Dict[str, tuple[int, int]] = {}
    for index, product in enumerate(products):
        if product in FALLBACK_PRODUCT_DEPTHS:
            depths[product] = FALLBACK_PRODUCT_DEPTHS[product]
        else:
            base_mid = 10_000 + index * 3
            depths[product] = (base_mid - 1, base_mid + 1)
    return depths


def products_for_base(base_module: Any) -> tuple[str, ...]:
    position_limits = getattr(base_module, "POSITION_LIMITS", None)
    if isinstance(position_limits, dict) and position_limits:
        return tuple(str(product) for product in position_limits)
    round5_products = getattr(base_module, "ROUND5_PRODUCTS", None)
    if isinstance(round5_products, (list, tuple)) and round5_products:
        return tuple(str(product) for product in round5_products)
    return FALLBACK_PRODUCTS


def limits_for_base(base_module: Any) -> Dict[str, int]:
    position_limits = getattr(base_module, "POSITION_LIMITS", None)
    if isinstance(position_limits, dict) and position_limits:
        limits: Dict[str, int] = {}
        for product, limit in position_limits.items():
            try:
                limits[str(product)] = int(limit)
            except (TypeError, ValueError):
                continue
        if limits:
            return limits
    return dict(FALLBACK_LIMITS)


def dummy_state(base_module: Optional[Any] = None) -> TradingState:
    product_depths = product_depths_for_base(base_module) if base_module is not None else dict(FALLBACK_PRODUCT_DEPTHS)
    products = tuple(product_depths)
    return TradingState(
        traderData="",
        timestamp=0,
        listings={product: Listing(product, product, "XIRECS") for product in products},
        order_depths={product: dummy_depth(*product_depths[product]) for product in products},
        own_trades={product: [] for product in products},
        market_trades={product: [] for product in products},
        position={product: 0 for product in products},
        observations=Observation({}, {}),
    )


def accepts_base_call(candidate_fn: Any, base_fn: Any) -> bool:
    candidate = inspect.signature(candidate_fn)
    base = inspect.signature(base_fn)
    candidate_params = list(candidate.parameters.values())[1:]
    base_params = list(base.parameters.values())[1:]
    if any(param.kind == inspect.Parameter.VAR_POSITIONAL for param in candidate_params):
        return True
    candidate_positional = [
        param
        for param in candidate_params
        if param.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    ]
    base_positional = [
        param
        for param in base_params
        if param.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    ]
    candidate_required = [param for param in candidate_positional if param.default is inspect.Parameter.empty]
    base_required = [param for param in base_positional if param.default is inspect.Parameter.empty]
    return len(candidate_positional) >= len(base_positional) and len(candidate_required) <= len(base_required)


def signature_failures(trader_cls: type, base_trader_cls: type) -> List[Dict[str, str]]:
    failures: List[Dict[str, str]] = []
    for name, value in trader_cls.__dict__.items():
        if name.startswith("_") or not callable(value) or not hasattr(base_trader_cls, name):
            continue
        base_value = getattr(base_trader_cls, name)
        if callable(base_value) and not accepts_base_call(value, base_value):
            failures.append(
                {
                    "method": name,
                    "candidate_signature": str(inspect.signature(value)),
                    "base_signature": str(inspect.signature(base_value)),
                }
            )
    return failures


def validate_orders(orders_by_product: Any, state: TradingState, limits: Optional[Dict[str, int]] = None) -> List[str]:
    active_limits = limits or FALLBACK_LIMITS
    failures: List[str] = []
    if not isinstance(orders_by_product, dict):
        return ["orders result is not a dict"]
    for product, orders in orders_by_product.items():
        if product not in active_limits:
            failures.append(f"unknown product key {product}")
            continue
        if not isinstance(orders, list):
            failures.append(f"{product} orders not list")
            continue
        buy_qty = 0
        sell_qty = 0
        for order in orders:
            if not isinstance(order, Order):
                failures.append(f"{product} order is not datamodel.Order")
                continue
            if order.symbol != product:
                failures.append(f"{product} order symbol mismatch {order.symbol}")
            if not isinstance(order.price, int) or not isinstance(order.quantity, int):
                failures.append(f"{product} order price/quantity not int")
            if order.quantity == 0:
                failures.append(f"{product} zero quantity order")
            if order.quantity < 0 and order.price <= 0:
                failures.append(f"{product} non-positive sell price")
            if order.quantity > 0:
                buy_qty += order.quantity
            elif order.quantity < 0:
                sell_qty += -order.quantity
        limit = active_limits[product]
        position = state.position.get(product, 0)
        if buy_qty > limit - position:
            failures.append(f"{product} buy limit exceeded")
        if sell_qty > limit + position:
            failures.append(f"{product} sell limit exceeded")
    return failures


def official_upload_safety_failures(path: Path) -> List[Dict[str, Any]]:
    """Static checks for candidates that must run as a single official trader.py file."""
    try:
        source = path.read_text()
    except OSError as exc:
        return [
            {
                "stage": "official_upload_safety",
                "code": "read_failed",
                "message": f"{type(exc).__name__}: {exc}",
            }
        ]
    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        return [
            {
                "stage": "official_upload_safety",
                "code": "parse_failed",
                "message": f"{type(exc).__name__}: {exc}",
                "lineno": exc.lineno,
            }
        ]

    failures: List[Dict[str, Any]] = []
    seen: set[tuple[str, Optional[int], str]] = set()

    def add(code: str, node: ast.AST, message: str, *, value: str = "") -> None:
        key = (code, getattr(node, "lineno", None), value)
        if key in seen:
            return
        seen.add(key)
        item: Dict[str, Any] = {
            "stage": "official_upload_safety",
            "code": code,
            "message": message,
        }
        lineno = getattr(node, "lineno", None)
        if lineno is not None:
            item["lineno"] = lineno
        if value:
            item["value"] = value
        failures.append(item)

    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module == "algorithm":
            add(
                "algorithm_import",
                node,
                "candidate imports local algorithm.py; official uploads must be self-contained except datamodel/stdlib imports",
            )
        elif isinstance(node, ast.Call):
            call_name = _call_name(node.func)
            if call_name.endswith("spec_from_file_location"):
                add(
                    "dynamic_file_import",
                    node,
                    "candidate dynamically imports another source file; official upload will not include local dependency files",
                )
            if call_name in {"Path", "pathlib.Path", "open", "builtins.open"} and node.args:
                literal = _constant_string(node.args[0])
                if literal and _looks_like_absolute_path(literal):
                    add(
                        "local_absolute_path_literal",
                        node,
                        "candidate references an absolute local path that will not exist in the official sandbox",
                        value=literal,
                    )
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            literal = node.value
            if literal.endswith(".py") and _looks_like_absolute_path(literal):
                add(
                    "local_absolute_path_literal",
                    node,
                    "candidate embeds an absolute Python source path that will not exist in the official sandbox",
                    value=literal,
                )
    return failures


def _call_name(node: ast.AST) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        parent = _call_name(node.value)
        return f"{parent}.{node.attr}" if parent else node.attr
    return ""


def _constant_string(node: ast.AST) -> Optional[str]:
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    return None


def _looks_like_absolute_path(value: str) -> bool:
    text = value.strip()
    if not text:
        return False
    try:
        if PureWindowsPath(text).is_absolute() or PurePosixPath(text).is_absolute():
            return True
    except (TypeError, ValueError):
        return False
    return False


def preflight_path(
    path: Path,
    *,
    base_path: Optional[Path] = None,
    use_cache: bool = True,
    skip_incompatible_legacy: bool = False,
    require_official_upload_safe: bool = False,
) -> Dict[str, Any]:
    path = path.resolve()
    base_path = (base_path or ROOT / "algorithm.py").resolve()
    cache_key = _cache_key(path, base_path, skip_incompatible_legacy, require_official_upload_safe)
    if use_cache and cache_key in _PREFLIGHT_CACHE:
        return copy.deepcopy(_PREFLIGHT_CACHE[cache_key])

    result: Dict[str, Any] = {
        "path": str(path),
        "sha256": sha256_file(path) if path.exists() else None,
        "status": "pass",
        "failures": [],
    }
    if not path.exists():
        result["status"] = "fail"
        result["failures"].append({"stage": "path", "message": f"missing candidate file {path}"})
        return _cache_result(cache_key, result, use_cache)

    if skip_incompatible_legacy:
        compatibility = legacy_incompatibility(path, base_path)
        if compatibility:
            result["status"] = "skip"
            result["skip_reason"] = "legacy_algorithm_api_incompatible"
            result["compatibility"] = compatibility
            return _cache_result(cache_key, result, use_cache)

    upload_failures = official_upload_safety_failures(path)
    result["official_upload_safe"] = not upload_failures
    if upload_failures:
        result["official_upload_safety_failures"] = upload_failures
    if require_official_upload_safe and upload_failures:
        result["status"] = "fail"
        result["failures"].extend(upload_failures)
        return _cache_result(cache_key, result, use_cache)

    previous_algorithm = sys.modules.get("algorithm", _MISSING)
    candidate_module_name = f"candidate_preflight_{hashlib.sha1(str(path).encode()).hexdigest()[:12]}"
    try:
        algorithm_module = _load_module_as(base_path, "algorithm")
        module = _load_module_as(path, candidate_module_name)
    except Exception as exc:
        result["status"] = "fail"
        result["failures"].append({"stage": "import", "message": f"{type(exc).__name__}: {exc}"})
        _restore_algorithm_module(previous_algorithm)
        sys.modules.pop(candidate_module_name, None)
        return _cache_result(cache_key, result, use_cache)
    finally:
        _restore_algorithm_module(previous_algorithm)

    trader_cls = getattr(module, "Trader", None)
    base_trader_cls = getattr(algorithm_module, "Trader", None)
    if trader_cls is None:
        result["status"] = "fail"
        result["failures"].append({"stage": "class", "message": "missing Trader class"})
        return _cache_result(cache_key, result, use_cache)
    signature_errors = signature_failures(trader_cls, base_trader_cls) if base_trader_cls is not None else []
    if signature_errors:
        result["status"] = "fail"
        result["failures"].append({"stage": "signature", "methods": signature_errors})
    state = dummy_state(algorithm_module)
    try:
        output = trader_cls().run(state)
    except Exception as exc:
        result["status"] = "fail"
        result["failures"].append({"stage": "run", "message": f"{type(exc).__name__}: {exc}"})
        return _cache_result(cache_key, result, use_cache)
    if not isinstance(output, tuple) or len(output) != 3:
        result["status"] = "fail"
        result["failures"].append({"stage": "output", "message": "run must return (orders, conversions, traderData)"})
        return _cache_result(cache_key, result, use_cache)
    orders_by_product, conversions, trader_data = output
    if not isinstance(conversions, int):
        result["status"] = "fail"
        result["failures"].append({"stage": "output", "message": "conversions is not int"})
    if not isinstance(trader_data, str):
        result["status"] = "fail"
        result["failures"].append({"stage": "output", "message": "traderData is not str"})
    order_failures = validate_orders(orders_by_product, state, limits_for_base(algorithm_module))
    if order_failures:
        result["status"] = "fail"
        result["failures"].append({"stage": "orders", "messages": order_failures})
    return _cache_result(cache_key, result, use_cache)


def build_report(
    paths: List[Path],
    *,
    skip_incompatible_legacy: bool = True,
    require_official_upload_safe: bool = False,
) -> Dict[str, Any]:
    results = [
        preflight_path(
            path,
            skip_incompatible_legacy=skip_incompatible_legacy,
            require_official_upload_safe=require_official_upload_safe,
        )
        for path in paths
    ]
    return {
        "candidate_count": len(results),
        "pass_count": sum(1 for result in results if result["status"] == "pass"),
        "skip_count": sum(1 for result in results if result["status"] == "skip"),
        "fail_count": sum(1 for result in results if result["status"] not in {"pass", "skip"}),
        "official_upload_safe_count": sum(1 for result in results if result.get("official_upload_safe") is True),
        "results": results,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Preflight generated/candidate Trader modules before expensive eval.")
    parser.add_argument("--paths", nargs="*", type=Path)
    parser.add_argument("--roots", nargs="*", type=Path, default=[ROOT / "candidates", ROOT / "candidates" / "generated"])
    parser.add_argument("--output", type=Path, default=ROOT / "tasks" / "generated" / "candidate_preflight.json")
    parser.add_argument("--allow-failures", action="store_true", help="Write report and exit 0 even if candidates fail.")
    parser.add_argument(
        "--fail-incompatible-legacy",
        action="store_true",
        help="Count candidates importing missing legacy Round 1/2 algorithm symbols as failures instead of skipped archive.",
    )
    parser.add_argument(
        "--require-official-upload-safe",
        action="store_true",
        help="Fail candidates that depend on local algorithm.py, absolute source paths, or dynamic file imports.",
    )
    return parser.parse_args()


def legacy_incompatibility(path: Path, base_path: Optional[Path] = None) -> Dict[str, Any]:
    base_path = (base_path or ROOT / "algorithm.py").resolve()
    imported = _algorithm_import_names(path)
    legacy_imports = sorted(imported & LEGACY_ALGORITHM_SYMBOLS)
    transitive_modules = _legacy_incompatible_import_modules(path, base_path)
    if not legacy_imports and not transitive_modules:
        return {}
    base_exports = _top_level_names(base_path)
    missing = sorted(name for name in legacy_imports if name not in base_exports)
    if not missing and not transitive_modules:
        return {}
    return {
        "stage": "compatibility",
        "reason": "legacy_round12_algorithm_api_missing_from_current_base",
        "missing_symbols": missing,
        "imported_legacy_symbols": legacy_imports,
        "transitive_legacy_modules": transitive_modules,
        "base_path": str(base_path),
    }


def _algorithm_import_names(path: Path) -> set[str]:
    try:
        tree = ast.parse(path.read_text())
    except (OSError, SyntaxError, UnicodeDecodeError):
        return set()
    names: set[str] = set()
    for node in tree.body:
        if isinstance(node, ast.ImportFrom) and node.module == "algorithm":
            for alias in node.names:
                names.add(alias.name)
    return names


def _legacy_incompatible_import_modules(path: Path, base_path: Path) -> List[str]:
    return _legacy_incompatible_import_modules_recursive(path, base_path, seen=set(), depth=0)


def _legacy_incompatible_import_modules_recursive(
    path: Path,
    base_path: Path,
    *,
    seen: set[Path],
    depth: int,
) -> List[str]:
    if depth > 4:
        return []
    resolved = path.resolve()
    if resolved in seen:
        return []
    seen.add(resolved)
    modules = _import_from_modules(path)
    incompatible: List[str] = []
    for module in modules:
        module_path = _module_path(module)
        if module_path is None:
            continue
        imported = _algorithm_import_names(module_path)
        legacy_imports = imported & LEGACY_ALGORITHM_SYMBOLS
        if legacy_imports:
            base_exports = _top_level_names(base_path)
            if any(name not in base_exports for name in legacy_imports):
                incompatible.append(module)
                continue
        nested = _legacy_incompatible_import_modules_recursive(module_path, base_path, seen=seen, depth=depth + 1)
        if nested:
            incompatible.append(module)
    return sorted(incompatible)


def _import_from_modules(path: Path) -> set[str]:
    try:
        tree = ast.parse(path.read_text())
    except (OSError, SyntaxError, UnicodeDecodeError):
        return set()
    modules: set[str] = set()
    for node in tree.body:
        if isinstance(node, ast.ImportFrom) and node.module:
            modules.add(node.module)
    return modules


def _module_path(module: str) -> Optional[Path]:
    if module == "algorithm" or module.startswith("datamodel") or module in {"dataclasses", "typing", "math", "json"}:
        return None
    parts = module.split(".")
    candidates = [ROOT.joinpath(*parts).with_suffix(".py")]
    if module.startswith("candidates."):
        candidates.append((ROOT / "candidates").joinpath(*parts[1:]).with_suffix(".py"))
    for path in candidates:
        if path.exists() and ROOT in path.resolve().parents:
            return path.resolve()
    return None


def _top_level_names(path: Path) -> set[str]:
    try:
        tree = ast.parse(path.read_text())
    except (OSError, SyntaxError, UnicodeDecodeError):
        return set()
    names: set[str] = set()
    for node in tree.body:
        if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            names.add(node.name)
        elif isinstance(node, ast.Assign):
            for target in node.targets:
                names.update(_assigned_names(target))
        elif isinstance(node, ast.AnnAssign):
            names.update(_assigned_names(node.target))
        elif isinstance(node, ast.ImportFrom):
            for alias in node.names:
                names.add(alias.asname or alias.name)
        elif isinstance(node, ast.Import):
            for alias in node.names:
                names.add(alias.asname or alias.name.split(".", 1)[0])
    return names


def _assigned_names(target: ast.AST) -> set[str]:
    if isinstance(target, ast.Name):
        return {target.id}
    if isinstance(target, (ast.Tuple, ast.List)):
        names: set[str] = set()
        for item in target.elts:
            names.update(_assigned_names(item))
        return names
    return set()


def _cache_key(
    path: Path,
    base_path: Path,
    skip_incompatible_legacy: bool,
    require_official_upload_safe: bool,
) -> str:
    return "|".join(
        [
            _path_fingerprint(path),
            _path_fingerprint(base_path),
            f"skip_legacy={skip_incompatible_legacy}",
            f"official_upload_safe={require_official_upload_safe}",
        ]
    )


def _path_fingerprint(path: Path) -> str:
    try:
        stat = path.stat()
    except OSError:
        return f"{path.resolve()}:missing"
    return f"{path.resolve()}:{stat.st_mtime_ns}:{stat.st_size}"


def _cache_result(cache_key: str, result: Dict[str, Any], use_cache: bool) -> Dict[str, Any]:
    if use_cache:
        if len(_PREFLIGHT_CACHE) > 4096:
            _PREFLIGHT_CACHE.clear()
        _PREFLIGHT_CACHE[cache_key] = copy.deepcopy(result)
    return result


def _restore_algorithm_module(previous_algorithm: object) -> None:
    if previous_algorithm is _MISSING:
        sys.modules.pop("algorithm", None)
    else:
        sys.modules["algorithm"] = previous_algorithm  # type: ignore[assignment]
