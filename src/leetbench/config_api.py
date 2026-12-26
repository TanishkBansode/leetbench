from __future__ import annotations

import dataclasses
import importlib
import inspect
import math
import random
import sys
import textwrap
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from leetbench.generators import STRATA_GENERATORS
from leetbench.models import ConfigValidationError, LoadedConfig


def _inspect_callable_arity(fn: Any, *, label: str) -> tuple[int, int | None]:
    if not callable(fn):
        raise ConfigValidationError(f"{label} must be callable, got {type(fn).__name__}")
    try:
        sig = inspect.signature(fn)
    except (ValueError, TypeError) as exc:
        raise ConfigValidationError(f"Cannot inspect signature of {label}: {exc}") from exc

    min_pos = 0
    total_pos = 0
    has_varargs = False
    for param in sig.parameters.values():
        if param.kind == inspect.Parameter.KEYWORD_ONLY:
            if param.default is inspect.Parameter.empty:
                raise ConfigValidationError(
                    f"{label} cannot require keyword-only parameter {param.name!r}"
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

    return min_pos, (None if has_varargs else total_pos)


def _accepts_arity(min_pos: int, max_pos: int | None, n: int) -> bool:
    return min_pos <= n and (max_pos is None or max_pos >= n)


def _validate_validate_fn(fn: Callable[..., bool] | None) -> None:
    if fn is None:
        return
    min_pos, max_pos = _inspect_callable_arity(fn, label="validate")
    if not (_accepts_arity(min_pos, max_pos, 2) or _accepts_arity(min_pos, max_pos, 3)):
        raise ConfigValidationError(
            "'validate' must accept 2 args (inputs, output) or 3 args (orig_inputs, output, final_inputs)"
        )


def _validate_compare_fn(fn: Callable[..., bool] | None) -> None:
    if fn is None:
        return
    min_pos, max_pos = _inspect_callable_arity(fn, label="compare_outputs")
    if not (_accepts_arity(min_pos, max_pos, 3) or _accepts_arity(min_pos, max_pos, 5)):
        raise ConfigValidationError(
            "'compare_outputs' must accept 3 args (orig_inputs, out_a, out_b) "
            "or 5 args (orig_inputs, out_a, final_a, out_b, final_b)"
        )


def _validate_sizes(sizes: Sequence[int], *, min_n: int = 1) -> tuple[int, ...]:
    if isinstance(sizes, (str, bytes)) or not isinstance(sizes, Sequence):
        raise ConfigValidationError(
            "sizes must be a non-empty sequence of positive integers"
        )
    if len(sizes) == 0:
        raise ConfigValidationError("sizes must not be empty")
    seen: set[int] = set()
    cleaned: list[int] = []
    for s in sizes:
        if isinstance(s, bool) or not isinstance(s, int) or s <= 0:
            raise ConfigValidationError(
                f"Invalid size {s!r}: all sizes must be strictly positive integers"
            )
        if s in seen:
            raise ConfigValidationError(f"Duplicate size {s}: sizes must be unique")
        if s < min_n:
            raise ConfigValidationError(
                f"Size {s} is below minimum problem size min_n={min_n}"
            )
        seen.add(s)
        cleaned.append(s)
    cleaned.sort()
    return tuple(cleaned)


def _validate_literal_value(val: Any) -> None:
    if val is None or isinstance(val, (bool, int, float, str, bytes)):
        return
    if isinstance(val, (list, tuple, set, frozenset)):
        for item in val:
            _validate_literal_value(item)
        return
    if isinstance(val, dict):
        for k, v in val.items():
            _validate_literal_value(k)
            _validate_literal_value(v)
        return
    raise ConfigValidationError(
        f"Stratum kwargs values must be basic literals, got {type(val).__name__}"
    )


def _float_literal(val: float) -> str:
    # Mirror leetbench.datasets.spec._float_literal (private there, so not a
    # shared import): repr(float("inf")) is bare ``inf``, undefined in the
    # generated config module.
    if math.isinf(val):
        return "float('inf')" if val > 0 else "float('-inf')"
    if math.isnan(val):
        return "float('nan')"
    return repr(val)


def _literal_repr(val: Any) -> str:
    """Serialize a validated basic literal to executable source.

    Non-finite floats become ``float('inf')``/``float('-inf')``/``float('nan')``
    recursively (``repr`` would emit bare ``inf``/``nan`` names)."""
    if val is None or isinstance(val, (bool, int, str, bytes)):
        return repr(val)
    if isinstance(val, float):
        return _float_literal(val)
    if isinstance(val, list):
        return "[" + ", ".join(_literal_repr(item) for item in val) + "]"
    if isinstance(val, tuple):
        if len(val) == 1:
            return f"({_literal_repr(val[0])},)"
        return "(" + ", ".join(_literal_repr(item) for item in val) + ")"
    if isinstance(val, (set, frozenset)):
        items = sorted(_literal_repr(item) for item in val)
        if isinstance(val, frozenset):
            return "frozenset({" + ", ".join(items) + "})" if items else "frozenset()"
        return "{" + ", ".join(items) + "}" if items else "set()"
    if isinstance(val, dict):
        return (
            "{"
            + ", ".join(
                f"{_literal_repr(k)}: {_literal_repr(v)}" for k, v in val.items()
            )
            + "}"
        )
    raise ConfigValidationError(
        "Cannot serialize literal value into config.py: values must be basic "
        f"literals, got {type(val).__name__}"
    )


def _validate_kwargs_dict(kwargs: dict[str, Any]) -> None:
    if not isinstance(kwargs, dict):
        raise ConfigValidationError("Stratum.kwargs must be a dict")
    for k, v in kwargs.items():
        if not isinstance(k, str) or not k.isidentifier():
            raise ConfigValidationError(
                f"Stratum.kwargs keys must be valid identifier strings, got {k!r}"
            )
        if k in ("n", "rng"):
            raise ConfigValidationError(
                f"Stratum.kwargs key {k!r} is reserved and must not be provided: "
                "generators are called as fn(n, rng, **kwargs), so passing "
                f"{k!r} via kwargs would raise TypeError: got multiple values "
                f"for argument {k!r}"
            )
        _validate_literal_value(v)


@dataclass(frozen=True, slots=True)
class Stratum:
    """Named stratum specification with optional custom generator binding."""

    name: str
    generator: Callable[..., Any] | str | None = None
    description: str = ""
    kwargs: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ConfigValidationError(
                f"Stratum name must be a non-empty string, got {self.name!r}"
            )
        if not isinstance(self.description, str):
            raise ConfigValidationError(
                f"Stratum description must be a string, got {type(self.description).__name__}"
            )
        _validate_kwargs_dict(self.kwargs)
        if self.generator is None:
            return
        if isinstance(self.generator, str):
            if self.generator not in STRATA_GENERATORS:
                raise ConfigValidationError(
                    f"Unknown STRATA_GENERATORS key {self.generator!r} for stratum {self.name!r}; "
                    f"expected one of {sorted(STRATA_GENERATORS)}"
                )
            return
        if callable(self.generator):
            min_pos, max_pos = _inspect_callable_arity(
                self.generator, label=f"stratum[{self.name!r}].generator"
            )
            if not _accepts_arity(min_pos, max_pos, 2):
                raise ConfigValidationError(
                    f"Generator for stratum {self.name!r} must accept 2 positional args (n, rng)"
                )
            return
        raise ConfigValidationError(
            f"Stratum {self.name!r} generator must be None, a STRATA_GENERATORS key, or callable"
        )


def _describe_callable_target(fn: Callable[..., Any]) -> tuple[str, ...]:
    """Return a serializable descriptor for a top-level callable or raise ConfigValidationError."""
    if not callable(fn):
        raise ConfigValidationError(f"Expected callable, got {type(fn).__name__}")

    fn_name = getattr(fn, "__name__", None)
    qualname = getattr(fn, "__qualname__", None)
    mod_name = getattr(fn, "__module__", None)

    if fn_name == "<lambda>" or not qualname or "<locals>" in qualname or not mod_name:
        raise ConfigValidationError(
            f"Cannot serialize callable {qualname or fn!r} into config.py: "
            "lambdas, local closures, and anonymous callables are not importable in worker subprocesses. "
            "Define a top-level function in a module/file or use a STRATA_GENERATORS string key."
        )

    is_builtin_pkg = (
        mod_name == "leetbench"
        or mod_name.startswith("leetbench.")
        or mod_name in sys.stdlib_module_names
    )
    if is_builtin_pkg:
        try:
            mod = importlib.import_module(mod_name)
        except Exception as exc:
            raise ConfigValidationError(
                f"Cannot import module {mod_name!r} for callable {qualname!r}: {exc}"
            ) from exc
        obj: Any = mod
        for part in qualname.split("."):
            if not hasattr(obj, part):
                raise ConfigValidationError(
                    f"Callable {qualname!r} could not be resolved on module {mod_name!r}"
                )
            obj = getattr(obj, part)
        if obj is not fn:
            raise ConfigValidationError(
                f"Resolved attribute {mod_name}.{qualname} does not match target callable"
            )
        return ("import", mod_name, qualname)

    mod = sys.modules.get(mod_name)
    mod_file = getattr(mod, "__file__", None) if mod is not None else None
    if not mod_file or not Path(mod_file).is_file():
        raise ConfigValidationError(
            f"Cannot serialize callable {qualname!r} from module {mod_name!r}: "
            "module has no backing file on disk. Move the function to a top-level module file."
        )
    obj = mod
    for part in qualname.split("."):
        if not hasattr(obj, part):
            raise ConfigValidationError(
                f"Cannot serialize callable {qualname!r}: attribute {part!r} not found on {mod_file}"
            )
        obj = getattr(obj, part)
    if obj is not fn:
        raise ConfigValidationError(
            f"Cannot serialize callable {qualname!r}: attribute in {mod_file} does not match function object"
        )
    return ("file", str(Path(mod_file).resolve()), qualname)


@dataclass(frozen=True, slots=True)
class BenchmarkConfig:
    """Immutable builder and serializer for custom or preset-derived LeetBench configs."""

    sizes: tuple[int, ...] | None = None
    strata: tuple[Stratum, ...] = ()
    input_type: str | None = None
    problem_slug: str | None = None
    official_constraints: dict[str, Any] | None = None
    min_n: int = 1
    official_max_n: int | None = None
    validate_fn: Callable[..., bool] | None = None
    compare_outputs_fn: Callable[..., bool] | None = None
    tier: str | None = None
    source: str | None = None
    unordered: bool = False
    offline: bool = False
    _preset_strata: frozenset[str] = field(
        default_factory=frozenset, repr=False, compare=False
    )

    def __post_init__(self) -> None:
        if isinstance(self.min_n, bool) or not isinstance(self.min_n, int) or self.min_n < 1:
            raise ConfigValidationError(f"min_n must be an int >= 1, got {self.min_n!r}")
        if self.official_max_n is not None and (
            isinstance(self.official_max_n, bool)
            or not isinstance(self.official_max_n, int)
            or self.official_max_n < 1
        ):
            raise ConfigValidationError(
                f"official_max_n must be an int >= 1 or None, got {self.official_max_n!r}"
            )
        if self.sizes is not None:
            _validate_sizes(self.sizes, min_n=self.min_n)
        seen_names: set[str] = set()
        for item in self.strata:
            if not isinstance(item, Stratum):
                raise ConfigValidationError(
                    f"strata elements must be Stratum instances, got {type(item).__name__}"
                )
            if item.name in seen_names:
                raise ConfigValidationError(f"Duplicate stratum name {item.name!r}")
            seen_names.add(item.name)
        _validate_validate_fn(self.validate_fn)
        _validate_compare_fn(self.compare_outputs_fn)

    @classmethod
    def from_preset(
        cls,
        ref: str | int,
        *,
        fetch_dataset: bool = True,
        offline: bool = False,
        include_cases: bool = False,
        unordered: bool = False,
    ) -> BenchmarkConfig:
        """Create a BenchmarkConfig initialized from a curated or dataset problem preset."""
        from leetbench.problems import get_problem

        spec = get_problem(
            ref,
            fetch_dataset=fetch_dataset,
            offline=offline,
            include_cases=include_cases,
            unordered=unordered,
        )
        return cls(
            sizes=tuple(spec.default_sizes),
            strata=tuple(Stratum(name=s, generator=None) for s in spec.strata),
            input_type=spec.input_type,
            problem_slug=spec.slug,
            official_constraints=dict(spec.official_constraints),
            min_n=spec.min_n,
            official_max_n=spec.official_max_n,
            validate_fn=spec.validate,
            compare_outputs_fn=spec.compare_outputs,
            tier=spec.tier,
            source=spec.source,
            unordered=spec.unordered,
            offline=offline,
            _preset_strata=frozenset(spec.strata),
        )

    @classmethod
    def from_strata(
        cls,
        strata: Sequence[Stratum | str] | Mapping[str, Callable[..., Any] | str | Stratum],
        *,
        sizes: Sequence[int] | None = None,
        input_type: str | None = None,
        validate: Callable[..., bool] | None = None,
        compare_outputs: Callable[..., bool] | None = None,
    ) -> BenchmarkConfig:
        """Create a custom BenchmarkConfig from named strata and optional validators."""
        resolved = cls._resolve_strata_input(
            strata,
            existing_by_name={},
            preset_strata=frozenset(),
        )
        validated_sizes = _validate_sizes(sizes, min_n=1) if sizes is not None else None
        _validate_validate_fn(validate)
        _validate_compare_fn(compare_outputs)
        return cls(
            sizes=validated_sizes,
            strata=resolved,
            input_type=input_type,
            validate_fn=validate,
            compare_outputs_fn=compare_outputs,
        )

    @staticmethod
    def _resolve_strata_input(
        strata: Sequence[Stratum | str] | Mapping[str, Any],
        *,
        existing_by_name: Mapping[str, Stratum],
        preset_strata: frozenset[str],
    ) -> tuple[Stratum, ...]:
        if isinstance(strata, (str, bytes)):
            raise ConfigValidationError(
                "strata must be a sequence or mapping of strata, not a string"
            )

        out: list[Stratum] = []
        seen: set[str] = set()

        def _resolve_none(name: str, description: str = "", kwargs: dict[str, Any] | None = None) -> Stratum:
            kw = dict(kwargs) if kwargs else {}
            if name in existing_by_name:
                prev = existing_by_name[name]
                return Stratum(
                    name=name,
                    generator=prev.generator,
                    description=description or prev.description,
                    kwargs=kw if kwargs else dict(prev.kwargs),
                )
            if name in preset_strata:
                return Stratum(name=name, generator=None, description=description, kwargs=kw)
            if name in STRATA_GENERATORS:
                return Stratum(name=name, generator=name, description=description, kwargs=kw)
            raise ConfigValidationError(
                f"Stratum {name!r} has no generator and is not in preset strata or STRATA_GENERATORS"
            )

        if isinstance(strata, Mapping):
            if len(strata) == 0:
                raise ConfigValidationError("strata mapping must not be empty")
            for name, target in strata.items():
                if not isinstance(name, str) or not name.strip():
                    raise ConfigValidationError(
                        f"Stratum name must be a non-empty string, got {name!r}"
                    )
                if name in seen:
                    raise ConfigValidationError(f"Duplicate stratum name {name!r}")
                seen.add(name)
                if isinstance(target, Stratum):
                    if target.name != name:
                        raise ConfigValidationError(
                            f"Mapping key {name!r} does not match Stratum.name {target.name!r}"
                        )
                    if target.generator is None:
                        out.append(_resolve_none(name, target.description, target.kwargs))
                    else:
                        out.append(target)
                elif target is None:
                    out.append(_resolve_none(name))
                else:
                    out.append(Stratum(name=name, generator=target))
            return tuple(out)

        if not isinstance(strata, Sequence) or len(strata) == 0:
            raise ConfigValidationError("strata must be a non-empty sequence or mapping")

        for item in strata:
            if isinstance(item, str):
                if not item.strip():
                    raise ConfigValidationError(
                        f"Stratum name must be a non-empty string, got {item!r}"
                    )
                if item in seen:
                    raise ConfigValidationError(f"Duplicate stratum name {item!r}")
                seen.add(item)
                out.append(_resolve_none(item))
            elif isinstance(item, Stratum):
                if item.name in seen:
                    raise ConfigValidationError(f"Duplicate stratum name {item.name!r}")
                seen.add(item.name)
                if item.generator is None:
                    out.append(_resolve_none(item.name, item.description, item.kwargs))
                else:
                    out.append(item)
            else:
                raise ConfigValidationError(
                    f"Expected Stratum or str in strata, got {type(item).__name__}"
                )
        return tuple(out)

    def with_sizes(self, sizes: Sequence[int]) -> BenchmarkConfig:
        """Return a new BenchmarkConfig with validated sorted sizes."""
        validated = _validate_sizes(sizes, min_n=self.min_n)
        return dataclasses.replace(self, sizes=validated)

    def with_strata(
        self,
        strata: Sequence[Stratum | str] | Mapping[str, Callable[..., Any] | str | Stratum],
    ) -> BenchmarkConfig:
        """Return a new BenchmarkConfig with updated strata."""
        existing_by_name = {s.name: s for s in self.strata}
        resolved = self._resolve_strata_input(
            strata,
            existing_by_name=existing_by_name,
            preset_strata=self._preset_strata,
        )
        return dataclasses.replace(self, strata=resolved)

    def with_validate(self, fn: Callable[..., bool] | None) -> BenchmarkConfig:
        """Return a new BenchmarkConfig with an updated validate function."""
        _validate_validate_fn(fn)
        return dataclasses.replace(self, validate_fn=fn)

    def with_compare_outputs(self, fn: Callable[..., bool] | None) -> BenchmarkConfig:
        """Return a new BenchmarkConfig with an updated compare_outputs function."""
        _validate_compare_fn(fn)
        return dataclasses.replace(self, compare_outputs_fn=fn)

    def generate(self, n: int, rng: random.Random, stratum: str) -> tuple[Any, ...]:
        """Generate a deterministic input tuple for size n and stratum."""
        by_name = {s.name: s for s in self.strata}
        if stratum not in by_name:
            raise ConfigValidationError(
                f"Unknown stratum {stratum!r}; available strata: {list(by_name)}"
            )
        st = by_name[stratum]
        if st.generator is None:
            if self.problem_slug is None:
                raise ConfigValidationError(
                    f"Stratum {stratum!r} has no generator and no problem_slug is configured"
                )
            from leetbench.problems import get_problem

            spec = get_problem(
                self.problem_slug,
                offline=self.offline,
                include_cases=False,
                unordered=self.unordered,
            )
            res = spec.generate(n, rng, stratum)
        elif isinstance(st.generator, str):
            gen_fn = STRATA_GENERATORS[st.generator]
            res = gen_fn(n, rng, **st.kwargs) if st.kwargs else gen_fn(n, rng)
        else:
            res = st.generator(n, rng, **st.kwargs) if st.kwargs else st.generator(n, rng)
        return res if isinstance(res, tuple) else (res,)

    def has_custom_overrides(self) -> bool:
        """Return True if this config uses custom generators or altered validator/comparator."""
        if self.problem_slug is None:
            return True
        if any(s.generator is not None or bool(s.kwargs) for s in self.strata):
            return True
        from leetbench.problems import get_problem

        spec = get_problem(
            self.problem_slug,
            offline=self.offline,
            include_cases=False,
            unordered=self.unordered,
        )
        if self.validate_fn is not spec.validate:
            return True
        if self.compare_outputs_fn is not spec.compare_outputs:
            return True
        return False

    def to_loaded_config(self) -> LoadedConfig:
        """Convert this BenchmarkConfig into an executable LoadedConfig."""
        if not self.strata:
            raise ConfigValidationError("BenchmarkConfig must define at least one stratum")

        if self.sizes is not None:
            sizes = list(self.sizes)
            sizes_explicit = True
        else:
            from leetbench.discovery import DEFAULT_ADAPTIVE_SIZES

            sizes = list(DEFAULT_ADAPTIVE_SIZES)
            sizes_explicit = False

        strata_names = [s.name for s in self.strata]
        problem_id: int | None = None
        eff_tier = self.tier
        eff_source = self.source
        if self.problem_slug is not None:
            from leetbench.problems import resolve_problem_ref

            meta = resolve_problem_ref(self.problem_slug)
            problem_id = meta.id
            if eff_tier is None:
                eff_tier = meta.tier
            if eff_source is None:
                eff_source = meta.source

        cfg_ref: dict[str, Any] | None = None
        if not self.has_custom_overrides() and self.problem_slug is not None:
            cfg_ref = {"kind": "preset", "problem": self.problem_slug}
            if sizes_explicit:
                cfg_ref["sizes"] = list(sizes)
            cfg_ref["strata"] = list(strata_names)
            if self.unordered:
                cfg_ref["unordered"] = True
            if self.offline:
                cfg_ref["offline"] = True

        def _generate(n: int, rng: random.Random, stratum: str = strata_names[0]) -> tuple[Any, ...]:
            return self.generate(n, rng, stratum)

        lc_fields = {f.name for f in dataclasses.fields(LoadedConfig)}
        extra: dict[str, Any] = {}
        if "config_ref" in lc_fields:
            extra["config_ref"] = cfg_ref
        if "problem_id" in lc_fields:
            extra["problem_id"] = problem_id
        if "problem_slug" in lc_fields:
            extra["problem_slug"] = self.problem_slug
        if "official_constraints" in lc_fields:
            extra["official_constraints"] = (
                dict(self.official_constraints)
                if self.official_constraints is not None
                else None
            )
        if "min_n" in lc_fields:
            extra["min_n"] = self.min_n
        if "official_max_n" in lc_fields:
            extra["official_max_n"] = self.official_max_n
        if "unordered" in lc_fields:
            extra["unordered"] = self.unordered
        if "tier" in lc_fields:
            extra["tier"] = eff_tier
        if "source" in lc_fields:
            extra["source"] = eff_source

        return LoadedConfig(
            file_path="<BenchmarkConfig>",
            sizes=sizes,
            strata=strata_names,
            generate_arity=3,
            has_validate=self.validate_fn is not None,
            has_compare_outputs=self.compare_outputs_fn is not None,
            input_type=self.input_type,
            generate_fn=_generate,
            validate_fn=self.validate_fn,
            compare_outputs_fn=self.compare_outputs_fn,
            sizes_explicit=sizes_explicit,
            **extra,
        )

    def to_config_py(
        self,
        *,
        standalone: bool = False,
        _spec: Any = None,
    ) -> str:
        """Render a deterministic, worker-executable config.py source string."""
        if not self.strata:
            raise ConfigValidationError("BenchmarkConfig must define at least one stratum")

        spec = _spec
        if spec is None and self.problem_slug is not None:
            from leetbench.problems import get_problem

            spec = get_problem(
                self.problem_slug,
                offline=self.offline,
                include_cases=False,
                unordered=self.unordered,
            )

        lines: list[str] = ["from __future__ import annotations", ""]
        imports_seen: set[str] = {"from __future__ import annotations"}
        import_lines: list[str] = []
        needs_file_loader = False
        needs_strata_generators = False
        binding_lines: list[str] = []
        inlined_blocks: list[str] = []
        inlined_names: set[str] = set()
        tpl_gen_imports: set[str] = set()
        tpl_struct_imports: set[str] = set()
        needs_alnum = False

        def _add_import(stmt: str) -> None:
            clean = stmt.strip()
            if clean and clean not in imports_seen:
                imports_seen.add(clean)
                import_lines.append(clean)

        def _inline_template_helper(alias: str, fn: Callable[..., Any]) -> bool:
            nonlocal needs_alnum
            if getattr(fn, "__module__", None) != "leetbench.templates":
                return False
            try:
                raw_src = textwrap.dedent(inspect.getsource(fn)).rstrip()
            except OSError:
                return False
            import ast as _ast

            try:
                tree = _ast.parse(raw_src)
            except SyntaxError:
                return False
            src_name = getattr(fn, "__name__", "")
            for node in _ast.walk(tree):
                if isinstance(node, _ast.Name):
                    ident = node.id
                    if ident == "_ALNUM":
                        needs_alnum = True
                    elif ident.startswith("gen_"):
                        tpl_gen_imports.add(ident)
                    elif ident in ("ListNode", "TreeNode", "GraphNode"):
                        tpl_struct_imports.add(ident)
            if src_name not in inlined_names:
                inlined_names.add(src_name)
                inlined_blocks.append(raw_src)
            binding_lines.append(f"{alias} = {src_name}")
            return True

        _add_import("import random")
        _add_import("from typing import Any")

        def _emit_callable_binding(alias: str, fn: Callable[..., Any]) -> None:
            nonlocal needs_file_loader
            if standalone and _inline_template_helper(alias, fn):
                return
            desc = _describe_callable_target(fn)
            if desc[0] == "import":
                _, mod_name, qualname = desc
                parts = qualname.split(".")
                if len(parts) == 1:
                    _add_import(f"from {mod_name} import {parts[0]} as {alias}")
                else:
                    mod_alias = f"_mod_{alias}"
                    _add_import(f"import {mod_name} as {mod_alias}")
                    binding_lines.append(f"{alias} = {mod_alias}.{qualname}")
            else:
                _, file_path, qualname = desc
                needs_file_loader = True
                binding_lines.append(
                    f"{alias} = _load_callable_from_file({file_path!r}, {qualname!r})"
                )

        # Inspect custom strata and validators BEFORE emitting source so failures happen early.
        custom_strata = [s for s in self.strata if s.generator is not None]
        preset_strata = [s for s in self.strata if s.generator is None]

        if preset_strata and self.problem_slug is None:
            raise ConfigValidationError(
                "Stratum without generator requires a problem_slug"
            )

        stratum_aliases: dict[str, str] = {}
        for idx, st in enumerate(custom_strata):
            if isinstance(st.generator, str):
                needs_strata_generators = True
                stratum_aliases[st.name] = f"STRATA_GENERATORS[{st.generator!r}]"
            else:
                assert callable(st.generator)
                alias = f"_STRATUM_GEN_{idx}"
                _emit_callable_binding(alias, st.generator)
                stratum_aliases[st.name] = alias

        if self.validate_fn is not None:
            _emit_callable_binding("_VALIDATE_FN", self.validate_fn)
        if self.compare_outputs_fn is not None:
            _emit_callable_binding("_COMPARE_OUTPUTS_FN", self.compare_outputs_fn)

        if needs_strata_generators:
            _add_import("from leetbench.generators import STRATA_GENERATORS")
        if tpl_gen_imports:
            _add_import(
                f"from leetbench.generators import {', '.join(sorted(tpl_gen_imports))}"
            )
        if tpl_struct_imports:
            _add_import(
                f"from leetbench.structures import {', '.join(sorted(tpl_struct_imports))}"
            )

        if needs_file_loader:
            _add_import("import hashlib")
            _add_import("import importlib.util")
            _add_import("import sys")

        dg_standalone_src: str | None = None
        if spec is not None and preset_strata:
            if standalone:
                from leetbench.datasets.spec import DatasetGenerator

                if isinstance(spec.generate, DatasetGenerator):
                    dg_imports, dg_standalone_src = spec.generate.to_standalone_source()
                    for stmt in dg_imports:
                        _add_import(stmt)
                else:
                    for stmt in spec.standalone_imports:
                        _add_import(stmt)
            else:
                _add_import("from leetbench.problems import get_problem")

        lines.extend(import_lines)
        lines.append("")

        if needs_alnum:
            lines.append(
                "_ALNUM = '0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz'"
            )
            lines.append("")

        if needs_file_loader:
            lines.extend(
                [
                    "_LOADED_FILE_MODULES: dict[str, Any] = {}",
                    "",
                    "",
                    "def _load_callable_from_file(file_path: str, qualname: str) -> Any:",
                    "    mod = _LOADED_FILE_MODULES.get(file_path)",
                    "    if mod is None:",
                    "        digest = hashlib.sha256(file_path.encode('utf-8')).hexdigest()[:16]",
                    "        mod_name = f'_leetbench_ext_{digest}'",
                    "        spec = importlib.util.spec_from_file_location(mod_name, file_path)",
                    "        if spec is None or spec.loader is None:",
                    "            raise ImportError(f'Cannot load module from {file_path}')",
                    "        mod = importlib.util.module_from_spec(spec)",
                    "        sys.modules[mod_name] = mod",
                    "        spec.loader.exec_module(mod)",
                    "        _LOADED_FILE_MODULES[file_path] = mod",
                    "    obj: Any = mod",
                    "    for part in qualname.split('.'):",
                    "        obj = getattr(obj, part)",
                    "    return obj",
                    "",
                ]
            )

        if spec is not None:
            lines.append(f"PROBLEM_ID = {spec.id!r}")
            lines.append(f"PROBLEM_SLUG = {spec.slug!r}")
            if not (standalone and spec.tier == "dataset"):
                if spec.tier is not None:
                    lines.append(f"TIER = {spec.tier!r}")
                if spec.source is not None:
                    lines.append(f"SOURCE = {spec.source!r}")
            if spec.param_types:
                lines.append(f"PARAM_TYPES = {tuple(spec.param_types)!r}")
            if spec.return_type:
                lines.append(f"RETURN_TYPE = {spec.return_type!r}")
        elif self.tier is not None and not standalone:
            lines.append(f"TIER = {self.tier!r}")
            if self.source is not None:
                lines.append(f"SOURCE = {self.source!r}")
        if self.unordered:
            lines.append("UNORDERED = True")
        lines.append(f"INPUT_TYPE = {self.input_type!r}")
        if self.sizes is not None:
            lines.append(f"SIZES = {list(self.sizes)!r}")
        lines.append(f"STRATA = {[s.name for s in self.strata]!r}")
        lines.append(f"MIN_N = {self.min_n!r}")
        lines.append(f"OFFICIAL_MAX_N = {self.official_max_n!r}")
        if self.official_constraints is not None:
            lines.append(
                f"OFFICIAL_CONSTRAINTS = {_literal_repr(self.official_constraints)}"
            )
        lines.append("")

        if inlined_blocks:
            for block in inlined_blocks:
                lines.append(block)
                lines.append("")

        if binding_lines:
            lines.extend(binding_lines)
            lines.append("")

        default_stratum = self.strata[0].name
        preset_fallback_expr: str | None = None

        if spec is not None and preset_strata:
            if not standalone:
                if spec.tier == "dataset":
                    lines.append(
                        f"_PRESET_SPEC = get_problem({spec.slug!r}, include_cases=False)"
                    )
                else:
                    lines.append(f"_PRESET_SPEC = get_problem({spec.slug!r})")
                lines.append("")
                preset_fallback_expr = "_PRESET_SPEC.generate(n, rng, stratum)"
            elif dg_standalone_src is not None:
                lines.append(dg_standalone_src.rstrip())
                lines.append("")
                if custom_strata:
                    lines.append("_PRESET_GENERATE = generate")
                    lines.append("")
                    preset_fallback_expr = "_PRESET_GENERATE(n, rng, stratum)"
            else:
                try:
                    raw_src = inspect.getsource(spec.generate)
                except OSError as exc:
                    raise ConfigValidationError(
                        f"Cannot extract standalone source for preset {spec.slug!r}: {exc}"
                    ) from exc
                gen_src = textwrap.dedent(raw_src).rstrip()
                lines.append(gen_src)
                lines.append("")
                src_fn_name = getattr(spec.generate, "__name__", "generate")
                if custom_strata:
                    lines.append(f"_PRESET_GENERATE = {src_fn_name}")
                    lines.append("")
                    preset_fallback_expr = "_PRESET_GENERATE(n, rng, stratum)"
                elif src_fn_name != "generate":
                    lines.append(
                        f"def generate(n: int, rng: random.Random, stratum: str = {default_stratum!r}) -> tuple[Any, ...]:"
                    )
                    lines.append(f"    return {src_fn_name}(n, rng, stratum)")
                    lines.append("")

        if custom_strata or (spec is not None and preset_strata and not standalone):
            lines.append(
                f"def generate(n: int, rng: random.Random, stratum: str = {default_stratum!r}) -> tuple[Any, ...]:"
            )
            if custom_strata:
                for idx, st in enumerate(custom_strata):
                    branch = "if" if idx == 0 else "elif"
                    fn_expr = stratum_aliases[st.name]
                    call_expr = (
                        f"{fn_expr}(n, rng, **{_literal_repr(st.kwargs)})"
                        if st.kwargs
                        else f"{fn_expr}(n, rng)"
                    )
                    lines.append(f"    {branch} stratum == {st.name!r}:")
                    lines.append(f"        res = {call_expr}")
                    lines.append("        return res if isinstance(res, tuple) else (res,)")
                if preset_fallback_expr is not None:
                    preset_names = [s.name for s in preset_strata]
                    lines.append(f"    elif stratum in {preset_names!r}:")
                    lines.append(f"        return {preset_fallback_expr}")
                lines.append(
                    "    raise ValueError(f'Unsupported stratum {stratum!r}')"
                )
            else:
                assert preset_fallback_expr is not None
                lines.append(f"    return {preset_fallback_expr}")
            lines.append("")

        if self.validate_fn is not None:
            lines.append("validate = _VALIDATE_FN")
            lines.append("")
        if self.compare_outputs_fn is not None:
            lines.append("compare_outputs = _COMPARE_OUTPUTS_FN")
            lines.append("")

        return "\n".join(lines).rstrip() + "\n"

    def write_config(
        self,
        path: str | Path,
        *,
        standalone: bool = False,
        overwrite: bool = True,
    ) -> Path:
        """Write config.py to disk using to_config_py(standalone=standalone)."""
        content = self.to_config_py(standalone=standalone)
        target = Path(path)
        if target.exists() and not overwrite:
            raise FileExistsError(f"Config file already exists: {target}")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
        return target
