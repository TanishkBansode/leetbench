from __future__ import annotations

import bisect
import dataclasses
import hashlib
import heapq
import importlib
import importlib.util
import inspect
import math
import random
import sys
import threading
from collections import Counter, OrderedDict, defaultdict, deque
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Dict, Final, List, Optional, Sequence, Set, Tuple

if TYPE_CHECKING:
    from leetbench.config_api import BenchmarkConfig
    from leetbench.problems.spec import ProblemSpec

from leetbench.generators import DEFAULT_STRATA
from leetbench.models import (
    ConfigValidationError,
    LoadedConfig,
    LoadedSolution,
    SolutionDiscoveryError,
    SolutionInfo,
)
from leetbench.structures import GraphNode, ListNode, TreeNode


DEFAULT_ADAPTIVE_SIZES: Final[tuple[int, ...]] = (
    25,
    65,
    160,
    400,
    1000,
    2500,
    6400,
    16000,
)


def _walk_up_for_config(start_dir: Path, max_levels: int) -> Path | None:
    try:
        home = Path.home().resolve()
    except RuntimeError:
        home = None

    current = start_dir
    for _ in range(max_levels):
        if current == current.parent or (home is not None and current == home):
            break
        if (current / ".git").exists():
            break
        parent = current.parent
        if parent == parent.parent:
            break
        candidate = parent / "config.py"
        if candidate.is_file():
            return candidate
        current = parent
    return None


def discover_config(
    solution_paths: Sequence[str | Path],
    *,
    start_dir: str | Path | None = None,
) -> Path:
    """Locate a nearby config.py for the given solution file(s)."""
    sol_dirs: list[Path] = []
    seen_dirs: set[Path] = set()
    for sol_path in solution_paths:
        sol_dir = Path(sol_path).expanduser().resolve().parent
        if sol_dir not in seen_dirs:
            seen_dirs.add(sol_dir)
            sol_dirs.append(sol_dir)

    if sol_dirs:
        found_configs: list[Path] = []
        seen_configs: set[Path] = set()
        for sol_dir in sol_dirs:
            candidate = sol_dir / "config.py"
            if candidate.is_file():
                resolved_candidate = candidate.resolve()
                if resolved_candidate not in seen_configs:
                    seen_configs.add(resolved_candidate)
                    found_configs.append(resolved_candidate)
        if len(found_configs) > 1:
            joined = ", ".join(str(p) for p in found_configs)
            raise ConfigValidationError(
                f"Multiple config.py files found across solution directories "
                f"({joined}). Pass --config PATH explicitly."
            )
        if len(found_configs) == 1:
            return found_configs[0]

    cwd = (
        Path(start_dir).expanduser().resolve()
        if start_dir
        else Path.cwd().resolve()
    )
    cwd_candidate = cwd / "config.py"
    if cwd_candidate.is_file():
        return cwd_candidate

    if sol_dirs:
        found_up = _walk_up_for_config(sol_dirs[0], 3)
        if found_up is not None:
            return found_up

    found_cwd_up = _walk_up_for_config(cwd, 2)
    if found_cwd_up is not None:
        return found_cwd_up

    raise FileNotFoundError(
        "Could not find config.py near solution file(s) or current directory. "
        "Pass --config PATH or run 'leetbench init' to scaffold a config.py."
    )


def _inject_solution_prelude(module_dict: dict[str, Any]) -> None:
    """Inject standard LeetCode convenience symbols before executing solution.py."""
    prelude: dict[str, Any] = {
        "ListNode": ListNode,
        "TreeNode": TreeNode,
        "GraphNode": GraphNode,
        "Optional": Optional,
        "List": List,
        "Dict": Dict,
        "Set": Set,
        "Tuple": Tuple,
        "Any": Any,
        "Sequence": Sequence,
        "Callable": Callable,
        "deque": deque,
        "defaultdict": defaultdict,
        "Counter": Counter,
        "heapq": heapq,
        "math": math,
        "bisect": bisect,
    }
    for key, val in prelude.items():
        module_dict.setdefault(key, val)


# Bounded cache for _load_module: keyed by (resolved path, mtime_ns, size)
# plus kind/inject_prelude (a file loaded as a solution gets a prelude, as a
# config it does not). Repeat loads of the same file version reuse the module
# (which stays registered in sys.modules, needed during exec for
# dataclass/inspect.getsource); least-recently-used entries beyond the cap
# are evicted from sys.modules so API loops cannot leak modules forever.
_MODULE_CACHE_MAX_SIZE: Final = 32
_MODULE_CACHE_LOCK = threading.RLock()
_LoadModuleCacheKey = Tuple[str, int, int, str, bool]
_MODULE_CACHE: OrderedDict[_LoadModuleCacheKey, Tuple[str, Any]] = OrderedDict()


def _evict_cached_module(module_name: str, module: Any) -> None:
    if sys.modules.get(module_name) is module:
        sys.modules.pop(module_name, None)


def _load_module(
    path: str | Path,
    *,
    kind: str,
    error_cls: type[ConfigValidationError] | type[SolutionDiscoveryError],
    inject_prelude: bool = False,
) -> tuple[Path, Any]:
    resolved = Path(path).expanduser().resolve()
    if not resolved.exists():
        raise error_cls(f"{kind.capitalize()} file not found: {resolved}")
    if not resolved.is_file():
        raise error_cls(f"{kind.capitalize()} path is not a file: {resolved}")

    with _MODULE_CACHE_LOCK:
        try:
            stat_result = resolved.stat()
        except OSError as exc:
            raise error_cls(
                f"Could not stat {kind} file {resolved}: {type(exc).__name__}: {exc}"
            ) from exc
        key: _LoadModuleCacheKey = (
            str(resolved),
            stat_result.st_mtime_ns,
            stat_result.st_size,
            kind,
            inject_prelude,
        )

        # Drop stale versions of this file/kind so edits cannot accumulate.
        for stale_key in [
            k
            for k in _MODULE_CACHE
            if k != key and k[0] == key[0] and k[3:] == key[3:]
        ]:
            stale_name, stale_module = _MODULE_CACHE.pop(stale_key)
            _evict_cached_module(stale_name, stale_module)

        cached = _MODULE_CACHE.get(key)
        if cached is not None:
            module_name, module = cached
            _MODULE_CACHE.move_to_end(key)
            if sys.modules.get(module_name) is not module:
                sys.modules[module_name] = module
            return resolved, module

        digest = hashlib.sha256(repr(key).encode("utf-8")).hexdigest()[:16]
        module_name = f"_leetbench_{kind}_{digest}"
        spec = importlib.util.spec_from_file_location(module_name, resolved)
        if spec is None or spec.loader is None:
            raise error_cls(f"Could not create module spec for {kind} file: {resolved}")

        module = importlib.util.module_from_spec(spec)
        if inject_prelude:
            _inject_solution_prelude(module.__dict__)

        # Registered before exec: dataclass / inspect.getsource look the
        # module up in sys.modules by __name__ while the file body runs.
        sys.modules[module_name] = module
        try:
            spec.loader.exec_module(module)
        except Exception as exc:
            _evict_cached_module(module_name, module)
            raise error_cls(
                f"Failed to load {kind} file {resolved}: {type(exc).__name__}: {exc}"
            ) from exc

        _MODULE_CACHE[key] = (module_name, module)
        while len(_MODULE_CACHE) > _MODULE_CACHE_MAX_SIZE:
            _, (evicted_name, evicted_module) = _MODULE_CACHE.popitem(last=False)
            _evict_cached_module(evicted_name, evicted_module)

        return resolved, module


def _format_annotation(ann: Any) -> str:
    if isinstance(ann, str):
        return ann
    if isinstance(ann, type):
        return ann.__name__
    return str(ann)


def _discover_public_methods(solution_cls: type) -> list[str]:
    seen: set[str] = set()
    methods: list[str] = []
    for cls in solution_cls.__mro__:
        if cls is object:
            continue
        for name in cls.__dict__:
            if name in seen or name.startswith("_"):
                continue
            seen.add(name)
            attr = getattr(solution_cls, name, None)
            if isinstance(attr, type):
                continue
            if inspect.isroutine(attr):
                methods.append(name)
    return methods


def load_solution(
    path: str | Path,
    *,
    method: str | None = None,
) -> LoadedSolution:
    """Safely load a LeetCode Solution class and resolve its target method."""
    resolved, module = _load_module(
        path,
        kind="solution",
        error_cls=SolutionDiscoveryError,
        inject_prelude=True,
    )

    solution_cls = getattr(module, "Solution", None)
    if not isinstance(solution_cls, type):
        raise SolutionDiscoveryError(
            f"No 'Solution' class found in {resolved}"
        )

    try:
        instance = solution_cls()
    except Exception as exc:
        raise SolutionDiscoveryError(
            f"Failed to instantiate Solution() in {resolved}: "
            f"{type(exc).__name__}: {exc}"
        ) from exc

    candidates = _discover_public_methods(solution_cls)

    if method is not None:
        if not isinstance(method, str) or not method.strip():
            raise SolutionDiscoveryError(
                f"Invalid method name {method!r} for {resolved}"
            )
        cls_attr = getattr(solution_cls, method, None)
        inst_attr = getattr(instance, method, None)
        if (
            method.startswith("_")
            or isinstance(cls_attr, type)
            or not (inspect.isroutine(cls_attr) or callable(inst_attr))
        ):
            avail = ", ".join(candidates) if candidates else "<none>"
            raise SolutionDiscoveryError(
                f"Method {method!r} not found or not callable on Solution in {resolved}. "
                f"Available public methods: {avail}"
            )
        selected_name = method
        bound_method = inst_attr
    else:
        if len(candidates) == 0:
            raise SolutionDiscoveryError(
                f"No public methods found on Solution in {resolved}"
            )
        if len(candidates) > 1:
            raise SolutionDiscoveryError(
                f"Multiple public methods found on Solution in {resolved}: "
                f"{', '.join(candidates)}. Specify --method <name>."
            )
        selected_name = candidates[0]
        bound_method = getattr(instance, selected_name)

    try:
        sig = inspect.signature(bound_method)
    except (ValueError, TypeError) as exc:
        raise SolutionDiscoveryError(
            f"Cannot inspect signature of Solution.{selected_name} in {resolved}: {exc}"
        ) from exc

    param_names: list[str] = []
    min_args = 0
    total_pos = 0
    has_varargs = False
    annotations: dict[str, str] = {}

    for param in sig.parameters.values():
        if param.kind == inspect.Parameter.KEYWORD_ONLY:
            if param.default is inspect.Parameter.empty:
                raise SolutionDiscoveryError(
                    f"Method Solution.{selected_name} in {resolved} has required "
                    f"keyword-only parameter {param.name!r}, which cannot be passed "
                    f"via positional tuple unpacking."
                )
        elif param.kind in (
            inspect.Parameter.POSITIONAL_ONLY,
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
        ):
            param_names.append(param.name)
            total_pos += 1
            if param.default is inspect.Parameter.empty:
                min_args += 1
        elif param.kind == inspect.Parameter.VAR_POSITIONAL:
            has_varargs = True
            param_names.append(f"*{param.name}")

        if param.annotation is not inspect.Parameter.empty:
            annotations[param.name] = _format_annotation(param.annotation)

    if sig.return_annotation is not inspect.Signature.empty:
        annotations["return"] = _format_annotation(sig.return_annotation)

    max_args = None if has_varargs else total_pos
    info = SolutionInfo(
        file_path=str(resolved),
        class_name=solution_cls.__name__,
        method_name=selected_name,
        param_names=param_names,
        min_args=min_args,
        max_args=max_args,
        has_varargs=has_varargs,
        annotations=annotations,
    )
    return LoadedSolution(info=info, solution_cls=solution_cls, module=module)


def _inspect_positional_arity(
    fn: Any,
    *,
    name: str,
    config_path: Path,
) -> tuple[int, int | None]:
    if not callable(fn):
        raise ConfigValidationError(
            f"Config attribute {name!r} in {config_path} must be callable"
        )
    try:
        sig = inspect.signature(fn)
    except (ValueError, TypeError) as exc:
        raise ConfigValidationError(
            f"Cannot inspect signature of {name!r} in {config_path}: {exc}"
        ) from exc

    min_pos = 0
    total_pos = 0
    has_varargs = False
    for param in sig.parameters.values():
        if param.kind == inspect.Parameter.KEYWORD_ONLY:
            if param.default is inspect.Parameter.empty:
                raise ConfigValidationError(
                    f"Config callable {name!r} in {config_path} cannot have "
                    f"required keyword-only parameter {param.name!r}"
                )
        elif param.kind in (
            inspect.Parameter.POSITIONAL_ONLY,
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
        ):
            total_pos += 1
            if param.default is inspect.Parameter.empty:
                min_pos += 1
        elif param.kind == inspect.Parameter.VAR_POSITIONAL:
            has_varargs = True

    max_pos = None if has_varargs else total_pos
    return min_pos, max_pos


def _accepts_arity(min_pos: int, max_pos: int | None, n: int) -> bool:
    return min_pos <= n and (max_pos is None or max_pos >= n)


def _validate_sizes_seq(
    raw_sizes: Any,
    *,
    min_n: int,
    label: str,
    require_list_or_tuple: bool = False,
) -> list[int]:
    if require_list_or_tuple:
        valid_container = isinstance(raw_sizes, (list, tuple))
    else:
        valid_container = not isinstance(raw_sizes, (str, bytes)) and isinstance(
            raw_sizes, Sequence
        )
    if not valid_container or len(raw_sizes) == 0:
        container_desc = "list or tuple" if require_list_or_tuple else "sequence"
        raise ConfigValidationError(
            f"{label} must be a non-empty {container_desc} of positive integers"
        )
    seen_sizes: set[int] = set()
    sizes: list[int] = []
    for s in raw_sizes:
        if isinstance(s, bool) or not isinstance(s, int) or s <= 0:
            raise ConfigValidationError(
                f"Invalid size {s!r} in {label}: "
                f"all sizes must be strictly positive integers"
            )
        if s in seen_sizes:
            raise ConfigValidationError(
                f"Duplicate size {s} in {label}: sizes must be unique"
            )
        if s < min_n:
            raise ConfigValidationError(
                f"Size {s} in {label} is below minimum problem size min_n={min_n}"
            )
        seen_sizes.add(s)
        sizes.append(s)
    sizes.sort()
    return sizes


def _validate_strata_override(
    strata: Sequence[str],
    *,
    declared_strata: Sequence[str] | None,
    generate_arity: int,
    source_desc: str,
) -> list[str]:
    if isinstance(strata, (str, bytes)) or not isinstance(strata, Sequence):
        raise ConfigValidationError(
            "'strata' override must be a sequence of stratum names, not a string"
        )
    if len(strata) == 0:
        raise ConfigValidationError("Requested 'strata' override must not be empty")
    selected_strata: list[str] = []
    seen_req: set[str] = set()
    for req in strata:
        if not isinstance(req, str) or not req.strip():
            raise ConfigValidationError(
                f"Invalid requested stratum {req!r}: must be a non-empty string"
            )
        if declared_strata is not None and req not in declared_strata:
            raise ConfigValidationError(
                f"Requested stratum {req!r} is not in config STRATA {list(declared_strata)} "
                f"({source_desc})"
            )
        if generate_arity == 2 and req != "default":
            raise ConfigValidationError(
                f"Requested stratum {req!r} is invalid for 2-argument generate(n, rng) "
                f"in {source_desc}; only 'default' is allowed without a 3-argument "
                f"generate(n, rng, stratum)"
            )
        if req not in seen_req:
            seen_req.add(req)
            selected_strata.append(req)
    return selected_strata


def load_config(
    path: str | Path,
    *,
    sizes: Sequence[int] | None = None,
    strata: Sequence[str] | None = None,
) -> LoadedConfig:
    """Load and validate a LeetBench benchmark configuration module."""
    resolved, module = _load_module(
        path,
        kind="config",
        error_cls=ConfigValidationError,
        inject_prelude=False,
    )

    min_n = 1
    if hasattr(module, "MIN_N") and getattr(module, "MIN_N") is not None:
        raw_min_n = getattr(module, "MIN_N")
        if isinstance(raw_min_n, bool) or not isinstance(raw_min_n, int) or raw_min_n < 1:
            raise ConfigValidationError(
                f"'MIN_N' in {resolved} must be an integer >= 1, got {raw_min_n!r}"
            )
        min_n = raw_min_n

    official_max_n: int | None = None
    if (
        hasattr(module, "OFFICIAL_MAX_N")
        and getattr(module, "OFFICIAL_MAX_N") is not None
    ):
        raw_max_n = getattr(module, "OFFICIAL_MAX_N")
        if isinstance(raw_max_n, bool) or not isinstance(raw_max_n, int) or raw_max_n < 1:
            raise ConfigValidationError(
                f"'OFFICIAL_MAX_N' in {resolved} must be an integer >= 1 or None, "
                f"got {raw_max_n!r}"
            )
        official_max_n = raw_max_n

    problem_id: int | None = None
    if hasattr(module, "PROBLEM_ID") and getattr(module, "PROBLEM_ID") is not None:
        raw_pid = getattr(module, "PROBLEM_ID")
        if isinstance(raw_pid, bool) or not isinstance(raw_pid, int):
            raise ConfigValidationError(
                f"'PROBLEM_ID' in {resolved} must be an integer or None, got {raw_pid!r}"
            )
        problem_id = raw_pid

    problem_slug: str | None = None
    if hasattr(module, "PROBLEM_SLUG") and getattr(module, "PROBLEM_SLUG") is not None:
        raw_slug = getattr(module, "PROBLEM_SLUG")
        if not isinstance(raw_slug, str) or not raw_slug.strip():
            raise ConfigValidationError(
                f"'PROBLEM_SLUG' in {resolved} must be a non-empty string or None, "
                f"got {raw_slug!r}"
            )
        problem_slug = raw_slug

    official_constraints: dict[str, Any] | None = None
    if (
        hasattr(module, "OFFICIAL_CONSTRAINTS")
        and getattr(module, "OFFICIAL_CONSTRAINTS") is not None
    ):
        raw_oc = getattr(module, "OFFICIAL_CONSTRAINTS")
        if not isinstance(raw_oc, dict):
            raise ConfigValidationError(
                f"'OFFICIAL_CONSTRAINTS' in {resolved} must be a dict or None, "
                f"got {type(raw_oc).__name__}"
            )
        official_constraints = dict(raw_oc)

    file_sizes: list[int] | None = None
    if hasattr(module, "SIZES") and getattr(module, "SIZES") is not None:
        file_sizes = _validate_sizes_seq(
            getattr(module, "SIZES"),
            min_n=min_n,
            label=f"'SIZES' in {resolved}",
            require_list_or_tuple=True,
        )

    if sizes is not None:
        final_sizes = _validate_sizes_seq(
            sizes,
            min_n=min_n,
            label=f"'sizes' override ({resolved})",
        )
        sizes_explicit = True
    elif file_sizes is not None:
        final_sizes = file_sizes
        sizes_explicit = True
    else:
        final_sizes = list(DEFAULT_ADAPTIVE_SIZES)
        sizes_explicit = False

    if not hasattr(module, "generate"):
        raise ConfigValidationError(f"Missing required 'generate' function in {resolved}")
    generate_fn = getattr(module, "generate")
    gen_min, gen_max = _inspect_positional_arity(
        generate_fn, name="generate", config_path=resolved
    )
    can_2 = _accepts_arity(gen_min, gen_max, 2)
    can_3 = _accepts_arity(gen_min, gen_max, 3)
    if not (can_2 or can_3):
        raise ConfigValidationError(
            f"'generate' in {resolved} must accept 2 positional args (n, rng) "
            f"or 3 positional args (n, rng, stratum)"
        )
    generate_arity = 3 if can_3 else 2

    declared_strata: list[str] | None = None
    if hasattr(module, "STRATA") and getattr(module, "STRATA") is not None:
        raw_strata = getattr(module, "STRATA")
        if not isinstance(raw_strata, (list, tuple)) or len(raw_strata) == 0:
            raise ConfigValidationError(
                f"'STRATA' in {resolved} must be a non-empty list or tuple of strings"
            )
        seen_strata: set[str] = set()
        declared_strata = []
        for item in raw_strata:
            if not isinstance(item, str) or not item.strip():
                raise ConfigValidationError(
                    f"Invalid stratum {item!r} in 'STRATA' ({resolved}): "
                    f"expected non-empty string"
                )
            if item in seen_strata:
                raise ConfigValidationError(
                    f"Duplicate stratum {item!r} in 'STRATA' ({resolved})"
                )
            seen_strata.add(item)
            declared_strata.append(item)

    if strata is not None:
        final_strata = _validate_strata_override(
            strata,
            declared_strata=declared_strata,
            generate_arity=generate_arity,
            source_desc=str(resolved),
        )
    elif declared_strata is not None:
        final_strata = declared_strata
    elif generate_arity == 3:
        final_strata = list(DEFAULT_STRATA)
    else:
        final_strata = ["default"]

    validate_fn: Callable[..., bool] | None = None
    if hasattr(module, "validate") and getattr(module, "validate") is not None:
        raw_validate = getattr(module, "validate")
        val_min, val_max = _inspect_positional_arity(
            raw_validate, name="validate", config_path=resolved
        )
        if not (
            _accepts_arity(val_min, val_max, 2)
            or _accepts_arity(val_min, val_max, 3)
        ):
            raise ConfigValidationError(
                f"'validate' in {resolved} must accept 2 args (inputs, output) "
                f"or 3 args (orig_inputs, output, final_inputs)"
            )
        validate_fn = raw_validate

    compare_outputs_fn: Callable[..., bool] | None = None
    if (
        hasattr(module, "compare_outputs")
        and getattr(module, "compare_outputs") is not None
    ):
        raw_compare = getattr(module, "compare_outputs")
        cmp_min, cmp_max = _inspect_positional_arity(
            raw_compare, name="compare_outputs", config_path=resolved
        )
        if not (
            _accepts_arity(cmp_min, cmp_max, 3)
            or _accepts_arity(cmp_min, cmp_max, 5)
        ):
            raise ConfigValidationError(
                f"'compare_outputs' in {resolved} must accept 3 args "
                f"(orig_inputs, out_a, out_b) or 5 args "
                f"(orig_inputs, out_a, final_a, out_b, final_b)"
            )
        compare_outputs_fn = raw_compare

    input_type: str | None = None
    if hasattr(module, "INPUT_TYPE") and getattr(module, "INPUT_TYPE") is not None:
        raw_input_type = getattr(module, "INPUT_TYPE")
        if not isinstance(raw_input_type, str):
            raise ConfigValidationError(
                f"'INPUT_TYPE' in {resolved} must be a string or None"
            )
        input_type = raw_input_type

    tier: str | None = None
    if hasattr(module, "TIER") and getattr(module, "TIER") is not None:
        raw_tier = getattr(module, "TIER")
        if not isinstance(raw_tier, str) or not raw_tier.strip():
            raise ConfigValidationError(
                f"'TIER' in {resolved} must be a non-empty string or None"
            )
        tier = raw_tier

    source: str | None = None
    if hasattr(module, "SOURCE") and getattr(module, "SOURCE") is not None:
        raw_source = getattr(module, "SOURCE")
        if not isinstance(raw_source, str) or not raw_source.strip():
            raise ConfigValidationError(
                f"'SOURCE' in {resolved} must be a non-empty string or None"
            )
        source = raw_source

    param_types: tuple[str, ...] = ()
    if hasattr(module, "PARAM_TYPES") and getattr(module, "PARAM_TYPES") is not None:
        raw_ptypes = getattr(module, "PARAM_TYPES")
        if not isinstance(raw_ptypes, (list, tuple)) or any(
            not isinstance(pt, str) for pt in raw_ptypes
        ):
            raise ConfigValidationError(
                f"'PARAM_TYPES' in {resolved} must be a list or tuple of strings"
            )
        param_types = tuple(raw_ptypes)

    return_type: str | None = None
    if hasattr(module, "RETURN_TYPE") and getattr(module, "RETURN_TYPE") is not None:
        raw_rtype = getattr(module, "RETURN_TYPE")
        if not isinstance(raw_rtype, str):
            raise ConfigValidationError(
                f"'RETURN_TYPE' in {resolved} must be a string or None"
            )
        return_type = raw_rtype

    unordered_flag = False
    if hasattr(module, "UNORDERED") and getattr(module, "UNORDERED") is not None:
        raw_unordered = getattr(module, "UNORDERED")
        if not isinstance(raw_unordered, bool):
            raise ConfigValidationError(
                f"'UNORDERED' in {resolved} must be a bool or None"
            )
        unordered_flag = raw_unordered

    return LoadedConfig(
        file_path=str(resolved),
        sizes=final_sizes,
        strata=final_strata,
        generate_arity=generate_arity,
        has_validate=validate_fn is not None,
        has_compare_outputs=compare_outputs_fn is not None,
        input_type=input_type,
        generate_fn=generate_fn,
        validate_fn=validate_fn,
        compare_outputs_fn=compare_outputs_fn,
        sizes_explicit=sizes_explicit,
        config_ref={"kind": "file", "path": str(resolved)},
        problem_id=problem_id,
        problem_slug=problem_slug,
        official_constraints=official_constraints,
        min_n=min_n,
        official_max_n=official_max_n,
        unordered=unordered_flag,
        tier=tier,
        source=source,
        param_types=param_types,
        return_type=return_type,
    )


def parse_module_attr_ref(
    target: str,
) -> LoadedConfig | BenchmarkConfig | ProblemSpec:
    """Resolve a '<module_or_file_path>:<attr>' reference to a config or spec object."""
    if not isinstance(target, str) or ":" not in target:
        raise ConfigValidationError(
            f"Module attribute reference must be '<module_or_path>:<attr>', got {target!r}"
        )
    mod_or_path, attr_name = target.rsplit(":", 1)
    if (
        not mod_or_path
        or not mod_or_path.strip()
        or not attr_name
        or not attr_name.isidentifier()
    ):
        raise ConfigValidationError(
            f"Invalid module attribute reference {target!r}: "
            "expected non-empty module/file path and valid identifier attribute"
        )

    candidate_path = Path(mod_or_path).expanduser()
    if mod_or_path.endswith(".py") or candidate_path.is_file():
        _, module = _load_module(
            candidate_path,
            kind="config_attr",
            error_cls=ConfigValidationError,
            inject_prelude=False,
        )
    else:
        try:
            module = importlib.import_module(mod_or_path)
        except Exception as exc:
            raise ConfigValidationError(
                f"Failed to import module {mod_or_path!r} from target {target!r}: "
                f"{type(exc).__name__}: {exc}"
            ) from exc

    if not hasattr(module, attr_name):
        raise ConfigValidationError(
            f"Attribute {attr_name!r} not found in {mod_or_path!r} (target={target!r})"
        )
    obj = getattr(module, attr_name)

    from leetbench.config_api import BenchmarkConfig
    from leetbench.problems.spec import ProblemSpec

    if not isinstance(obj, (LoadedConfig, BenchmarkConfig, ProblemSpec)):
        raise ConfigValidationError(
            f"Target {target!r} resolved to {type(obj).__name__}, expected "
            f"LoadedConfig, BenchmarkConfig, or ProblemSpec"
        )
    return obj


def _apply_loaded_config_overrides(
    loaded: LoadedConfig,
    *,
    sizes: Sequence[int] | None,
    strata: Sequence[str] | None,
    source_desc: str,
) -> LoadedConfig:
    if sizes is not None:
        final_sizes = _validate_sizes_seq(
            sizes,
            min_n=loaded.min_n,
            label=f"'sizes' override ({source_desc})",
        )
        sizes_explicit = True
    else:
        final_sizes = _validate_sizes_seq(
            loaded.sizes,
            min_n=loaded.min_n,
            label=f"sizes ({source_desc})",
        )
        sizes_explicit = loaded.sizes_explicit

    if strata is not None:
        final_strata = _validate_strata_override(
            strata,
            declared_strata=loaded.strata,
            generate_arity=loaded.generate_arity,
            source_desc=source_desc,
        )
    else:
        final_strata = list(loaded.strata)

    return dataclasses.replace(
        loaded,
        sizes=final_sizes,
        strata=final_strata,
        sizes_explicit=sizes_explicit,
    )


def _apply_unordered_to_loaded(
    loaded: LoadedConfig,
    unordered: bool,
) -> LoadedConfig:
    if not unordered:
        return loaded
    if loaded.compare_outputs_fn is not None:
        return dataclasses.replace(loaded, unordered=True)
    from leetbench.problems.spec import _select_unordered_comparator

    cmp_fn = _select_unordered_comparator(
        loaded.return_type or "",
        input_type=loaded.input_type,
        slug=loaded.problem_slug,
    )
    return dataclasses.replace(
        loaded,
        compare_outputs_fn=cmp_fn,
        has_compare_outputs=True,
        unordered=True,
    )


def load_preset_config(
    ref: str | int,
    *,
    sizes: Sequence[int] | None = None,
    strata: Sequence[str] | None = None,
    offline: bool = False,
    include_cases: bool = True,
    unordered: bool = False,
) -> LoadedConfig:
    """Load a LoadedConfig from a Tier-1, Tier-2, or plugin problem reference."""
    from leetbench.problems import get_problem

    spec = get_problem(
        ref,
        offline=offline,
        include_cases=include_cases,
        unordered=unordered,
    )
    loaded = spec.to_loaded_config(sizes=sizes, strata=strata, unordered=unordered)
    preset_ref: dict[str, Any] = {"kind": "preset", "problem": spec.slug}
    if loaded.sizes_explicit:
        preset_ref["sizes"] = list(loaded.sizes)
    preset_ref["strata"] = list(loaded.strata)
    if loaded.unordered:
        preset_ref["unordered"] = True
    if offline:
        preset_ref["offline"] = True
    loaded.config_ref = preset_ref
    return loaded


def load_config_ref(
    ref: dict[str, Any],
    *,
    sizes: Sequence[int] | None = None,
    strata: Sequence[str] | None = None,
    include_cases: bool = True,
    unordered: bool | None = None,
    offline: bool | None = None,
) -> LoadedConfig:
    """Load a LoadedConfig from a tagged config_ref dictionary."""
    if not isinstance(ref, dict):
        raise ConfigValidationError(
            f"config_ref must be a dict, got {type(ref).__name__}"
        )

    kind = ref.get("kind")
    if kind not in {"file", "preset", "module", "template"}:
        raise ConfigValidationError(
            f"Unsupported config_ref kind {kind!r}; expected 'file', 'preset', 'module', or 'template'"
        )

    eff_sizes = sizes if sizes is not None else ref.get("sizes")
    eff_strata = strata if strata is not None else ref.get("strata")
    eff_unordered = bool(unordered if unordered is not None else ref.get("unordered", False))
    eff_offline = bool(offline if offline is not None else ref.get("offline", False))
    eff_include_cases = bool(include_cases and ref.get("include_cases", True))

    if kind == "file":
        path = ref.get("path")
        if not isinstance(path, (str, Path)) or (
            isinstance(path, str) and not path.strip()
        ):
            raise ConfigValidationError(
                "config_ref with kind='file' requires a non-empty 'path'"
            )
        loaded = load_config(path, sizes=eff_sizes, strata=eff_strata)
        loaded = _apply_unordered_to_loaded(loaded, eff_unordered)
        if eff_unordered and loaded.config_ref is not None:
            loaded.config_ref = {**loaded.config_ref, "unordered": True}
        return loaded

    if kind == "preset":
        problem_ref = ref.get("problem")
        if (
            problem_ref is None
            or isinstance(problem_ref, bool)
            or not isinstance(problem_ref, (str, int))
            or (isinstance(problem_ref, str) and not problem_ref.strip())
        ):
            raise ConfigValidationError(
                "config_ref with kind='preset' requires a valid 'problem' reference"
            )
        return load_preset_config(
            problem_ref,
            sizes=eff_sizes,
            strata=eff_strata,
            offline=eff_offline,
            include_cases=eff_include_cases,
            unordered=eff_unordered,
        )

    if kind == "template":
        template_name = ref.get("template")
        if not isinstance(template_name, str) or not template_name.strip():
            raise ConfigValidationError(
                "config_ref with kind='template' requires a non-empty 'template' name"
            )
        from leetbench.templates import get_template, get_template_meta

        meta = get_template_meta(template_name)
        cfg = get_template(meta.name, unordered=eff_unordered)
        loaded = _apply_loaded_config_overrides(
            cfg.to_loaded_config(),
            sizes=eff_sizes,
            strata=eff_strata,
            source_desc=f"template:{meta.name}",
        )
        loaded = dataclasses.replace(
            loaded,
            file_path=f"<template:{meta.name}>",
            tier="template",
            source="leetbench.templates",
            unordered=eff_unordered,
            param_types=meta.param_types,
            return_type=meta.return_type,
        )
        tpl_ref: dict[str, Any] = {
            "kind": "template",
            "template": meta.name,
            "sizes": list(loaded.sizes),
            "strata": list(loaded.strata),
            "unordered": eff_unordered,
        }
        loaded.config_ref = tpl_ref
        return loaded

    target = ref.get("target")
    if not isinstance(target, str) or not target.strip():
        raise ConfigValidationError(
            "config_ref with kind='module' requires a non-empty 'target'"
        )

    obj = parse_module_attr_ref(target)
    from leetbench.config_api import BenchmarkConfig
    from leetbench.problems.spec import ProblemSpec

    if isinstance(obj, ProblemSpec):
        loaded = obj.to_loaded_config(
            sizes=eff_sizes, strata=eff_strata, unordered=eff_unordered
        )
    elif isinstance(obj, BenchmarkConfig):
        loaded = _apply_loaded_config_overrides(
            obj.to_loaded_config(),
            sizes=eff_sizes,
            strata=eff_strata,
            source_desc=target,
        )
        loaded = _apply_unordered_to_loaded(loaded, eff_unordered)
    else:
        loaded = _apply_loaded_config_overrides(
            obj,
            sizes=eff_sizes,
            strata=eff_strata,
            source_desc=target,
        )
        loaded = _apply_unordered_to_loaded(loaded, eff_unordered)

    mod_ref: dict[str, Any] = {"kind": "module", "target": target}
    if loaded.sizes_explicit:
        mod_ref["sizes"] = list(loaded.sizes)
    mod_ref["strata"] = list(loaded.strata)
    if loaded.unordered:
        mod_ref["unordered"] = True
    loaded.config_ref = mod_ref
    return loaded


def validate_generator_compatibility(
    solution_info: SolutionInfo,
    config: LoadedConfig,
    *,
    seed: int = 42,
) -> None:
    """Probe config.generate once and verify tuple return & arity compatibility."""
    probe_size = config.sizes[0]
    probe_stratum = config.strata[0]
    probe_rng = random.Random(seed)

    try:
        if config.generate_arity == 3:
            args = config.generate_fn(probe_size, probe_rng, probe_stratum)
        else:
            args = config.generate_fn(probe_size, probe_rng)
    except Exception as exc:
        raise ConfigValidationError(
            f"Config generate() failed during compatibility probe "
            f"(size={probe_size}, stratum={probe_stratum!r}) in {config.file_path}: "
            f"{type(exc).__name__}: {exc}"
        ) from exc

    if not isinstance(args, tuple):
        raise ConfigValidationError(
            f"Config generate() in {config.file_path} must return a tuple of "
            f"positional arguments (e.g. (nums,)), got {type(args).__name__}"
        )

    argc = len(args)
    too_few = argc < solution_info.min_args
    too_many = (
        not solution_info.has_varargs
        and solution_info.max_args is not None
        and argc > solution_info.max_args
    )
    if too_few or too_many:
        max_desc = "*" if solution_info.has_varargs else str(solution_info.max_args)
        raise ConfigValidationError(
            f"Generator arity mismatch for {solution_info.class_name}."
            f"{solution_info.method_name}({', '.join(solution_info.param_names)}): "
            f"method accepts {solution_info.min_args}..{max_desc} positional arguments, "
            f"but generate() in {config.file_path} returned a {argc}-tuple"
        )
