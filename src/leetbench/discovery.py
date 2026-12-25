from __future__ import annotations

import bisect
import heapq
import importlib.util
import inspect
import math
import random
import sys
import uuid
from collections import Counter, defaultdict, deque
from pathlib import Path
from typing import Any, Callable, Dict, Final, List, Optional, Sequence, Set, Tuple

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

    module_name = f"_leetbench_{kind}_{uuid.uuid4().hex}"
    spec = importlib.util.spec_from_file_location(module_name, resolved)
    if spec is None or spec.loader is None:
        raise error_cls(f"Could not create module spec for {kind} file: {resolved}")

    module = importlib.util.module_from_spec(spec)
    if inject_prelude:
        _inject_solution_prelude(module.__dict__)

    sys.modules[module_name] = module
    try:
        spec.loader.exec_module(module)
    except Exception as exc:
        sys.modules.pop(module_name, None)
        raise error_cls(
            f"Failed to load {kind} file {resolved}: {type(exc).__name__}: {exc}"
        ) from exc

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


def load_config(
    path: str | Path,
    *,
    strata: Sequence[str] | None = None,
) -> LoadedConfig:
    """Load and validate a LeetBench benchmark configuration module."""
    resolved, module = _load_module(
        path,
        kind="config",
        error_cls=ConfigValidationError,
        inject_prelude=False,
    )

    if not hasattr(module, "SIZES") or getattr(module, "SIZES") is None:
        sizes = list(DEFAULT_ADAPTIVE_SIZES)
        sizes_explicit = False
    else:
        raw_sizes = getattr(module, "SIZES")
        if not isinstance(raw_sizes, (list, tuple)) or len(raw_sizes) == 0:
            raise ConfigValidationError(
                f"'SIZES' in {resolved} must be a non-empty list or tuple of positive integers"
            )
        seen_sizes: set[int] = set()
        sizes = []
        for s in raw_sizes:
            if isinstance(s, bool) or not isinstance(s, int) or s <= 0:
                raise ConfigValidationError(
                    f"Invalid size {s!r} in 'SIZES' ({resolved}): "
                    f"all sizes must be strictly positive integers"
                )
            if s in seen_sizes:
                raise ConfigValidationError(
                    f"Duplicate size {s} in 'SIZES' ({resolved}): sizes must be unique"
                )
            seen_sizes.add(s)
            sizes.append(s)
        sizes.sort()
        sizes_explicit = True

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
        if isinstance(strata, (str, bytes)):
            raise ConfigValidationError(
                "'strata' override must be a sequence of stratum names, not a string"
            )
        if len(strata) == 0:
            raise ConfigValidationError(
                "Requested 'strata' override must not be empty"
            )
        selected_strata: list[str] = []
        seen_req: set[str] = set()
        for req in strata:
            if not isinstance(req, str) or not req.strip():
                raise ConfigValidationError(
                    f"Invalid requested stratum {req!r}: must be a non-empty string"
                )
            if declared_strata is not None and req not in declared_strata:
                raise ConfigValidationError(
                    f"Requested stratum {req!r} is not in config STRATA {declared_strata} "
                    f"({resolved})"
                )
            if generate_arity == 2 and req != "default":
                raise ConfigValidationError(
                    f"Requested stratum {req!r} is invalid for 2-argument generate(n, rng) "
                    f"in {resolved}; only 'default' is allowed without a 3-argument "
                    f"generate(n, rng, stratum)"
                )
            if req not in seen_req:
                seen_req.add(req)
                selected_strata.append(req)
        final_strata = selected_strata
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

    return LoadedConfig(
        file_path=str(resolved),
        sizes=sizes,
        strata=final_strata,
        generate_arity=generate_arity,
        has_validate=validate_fn is not None,
        has_compare_outputs=compare_outputs_fn is not None,
        input_type=input_type,
        generate_fn=generate_fn,
        validate_fn=validate_fn,
        compare_outputs_fn=compare_outputs_fn,
        sizes_explicit=sizes_explicit,
    )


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
