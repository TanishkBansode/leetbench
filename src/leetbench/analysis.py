from __future__ import annotations

import ast
import math
import random
import statistics
from pathlib import Path
from typing import Final, Sequence

from leetbench.models import (
    DiagnosticWarning,
    ModelFit,
    ScalingResult,
    SolutionDiscoveryError,
)

SCALING_DISCLAIMER: Final[str] = (
    "Empirical scaling reflects observed runtimes over the tested input sizes and strata; "
    "it is not a formal mathematical proof of asymptotic complexity."
)

DIAGNOSTICS_NOTE: Final[str] = (
    "Static diagnostics detect common Python performance pitfalls heuristically. "
    "Zero warnings does not imply that an implementation is algorithmically optimal."
)

OPCODE_NOTE: Final[str] = (
    "Python opcode counts measure bytecode instructions executed inside solution-file "
    "frames only (excluding C built-ins and C extensions such as sum(), sorted(), or "
    "list.sort()). Opcode counts are supplementary and never override wall-clock scaling."
)

_HASH_TYPES: Final[frozenset[str]] = frozenset(
    {
        "set",
        "Set",
        "frozenset",
        "FrozenSet",
        "dict",
        "Dict",
        "defaultdict",
        "DefaultDict",
        "Counter",
    }
)

_LIST_OR_SEQ_RESET_CALLS: Final[frozenset[str]] = frozenset(
    {"list", "tuple", "deque", "sorted", "range"}
)


def _inconclusive_scaling(
    *,
    stratum: str,
    reason: str,
    sizes_used: list[int],
    medians_ns: list[float],
    candidates: list[ModelFit] | None = None,
    best_fit: ModelFit | None = None,
    runner_up: ModelFit | None = None,
    disclaimer: str = SCALING_DISCLAIMER,
    bootstrap_support: float | None = None,
    bootstrap_distribution: dict[str, float] | None = None,
) -> ScalingResult:
    return ScalingResult(
        stratum=stratum,
        classification="inconclusive",
        is_inconclusive=True,
        reason=reason,
        sizes_used=sizes_used,
        medians_ns=medians_ns,
        best_fit=best_fit,
        runner_up=runner_up,
        candidates=candidates if candidates is not None else [],
        disclaimer=disclaimer,
        bootstrap_support=bootstrap_support,
        bootstrap_distribution=bootstrap_distribution,
    )


def _fit_growth_model(
    complexity: str,
    x: list[float],
    y: list[float],
    mean_y: float,
    ss_tot: float,
    *,
    allow: bool,
) -> ModelFit:
    m = len(y)
    if not allow:
        return ModelFit(
            complexity=complexity,
            r2=None,
            nrmse=0.0,
            bic=0.0,
            a_coeff=0.0,
            b_coeff=0.0,
            valid=False,
        )

    mean_x = sum(x) / m
    sxx = sum((xi - mean_x) ** 2 for xi in x)
    sxy = sum((xi - mean_x) * (yi - mean_y) for xi, yi in zip(x, y))

    if sxx <= 0.0:
        return ModelFit(
            complexity=complexity,
            r2=None,
            nrmse=0.0,
            bic=0.0,
            a_coeff=0.0,
            b_coeff=mean_y,
            valid=False,
        )

    a = sxy / sxx
    b = mean_y - a * mean_x
    if b < 0.0:
        sum_x2 = sum(xi * xi for xi in x)
        a = (sum(xi * yi for xi, yi in zip(x, y)) / sum_x2) if sum_x2 > 0.0 else 0.0
        b = 0.0

    valid = a > 0.0 and math.isfinite(a) and math.isfinite(b)
    y_hat = [a * xi + b for xi in x]
    sse = sum((yi - yhi) ** 2 for yi, yhi in zip(y, y_hat))
    mse = sse / m
    nrmse = math.sqrt(mse) / mean_y
    r2 = (1.0 - sse / ss_tot) if ss_tot > 0.0 else (1.0 if sse == 0.0 else 0.0)
    k = 2
    bic = m * math.log(max(mse, 1e-18)) + k * math.log(m)

    return ModelFit(
        complexity=complexity,
        r2=r2,
        nrmse=nrmse,
        bic=bic,
        a_coeff=a,
        b_coeff=b,
        valid=valid,
    )


def _classify_medians(
    sizes_used: list[int],
    y: list[float],
    *,
    enforce_min_span: bool = True,
) -> tuple[
    str,
    bool,
    str,
    ModelFit | None,
    ModelFit | None,
    list[ModelFit],
]:
    if any(not math.isfinite(val) for val in y):
        return (
            "inconclusive",
            True,
            "Non-finite runtime measurement encountered.",
            None,
            None,
            [],
        )

    m = len(y)
    mean_y = sum(y) / m
    if mean_y <= 0.0:
        return (
            "inconclusive",
            True,
            "Mean runtime is <= 0; cannot normalize model fit errors.",
            None,
            None,
            [],
        )

    ss_tot = sum((yi - mean_y) ** 2 for yi in y)
    o1_sse = ss_tot
    o1_mse = o1_sse / m
    o1_fit = ModelFit(
        complexity="O(1)",
        r2=None,
        nrmse=math.sqrt(o1_mse) / mean_y,
        bic=m * math.log(max(o1_mse, 1e-18)) + 1 * math.log(m),
        a_coeff=0.0,
        b_coeff=mean_y,
        valid=True,
    )

    all_gt_one = all(n > 1 for n in sizes_used)
    growth_specs: list[tuple[str, list[float], bool]] = [
        (
            "O(log N)",
            [math.log2(n) if n > 1 else 0.0 for n in sizes_used],
            all_gt_one,
        ),
        (
            "O(sqrt N)",
            [math.sqrt(n) for n in sizes_used],
            True,
        ),
        (
            "O(N)",
            [float(n) for n in sizes_used],
            True,
        ),
        (
            "O(N log N)",
            [float(n) * math.log2(n) if n > 1 else 0.0 for n in sizes_used],
            all_gt_one,
        ),
        (
            "O(N^2)",
            [float(n) ** 2 for n in sizes_used],
            True,
        ),
        (
            "O(N^3)",
            [float(n) ** 3 for n in sizes_used],
            True,
        ),
    ]

    candidates: list[ModelFit] = [o1_fit]
    for complexity, x_vals, allow in growth_specs:
        candidates.append(
            _fit_growth_model(
                complexity,
                x_vals,
                y,
                mean_y,
                ss_tot,
                allow=allow,
            )
        )

    valid_growth = [c for c in candidates if c.valid and c.complexity != "O(1)"]
    growth_ratio = max(y) / max(min(y), 1e-9)
    span_ns = max(y) - min(y)

    strong_growth = (not enforce_min_span or span_ns >= 200.0) and any(
        c.r2 is not None and c.r2 >= 0.95 and c.nrmse < (o1_fit.nrmse - 0.04)
        for c in valid_growth
    )

    if o1_fit.nrmse <= 0.12 and growth_ratio <= 1.30 and not strong_growth:
        return (
            "O(1)",
            False,
            (
                f"Runtime remained nearly flat across sizes "
                f"(growth_ratio={growth_ratio:.2f} <= 1.30, O(1) NRMSE={o1_fit.nrmse:.3f} <= 0.12)."
            ),
            o1_fit,
            None,
            candidates,
        )

    if enforce_min_span and span_ns < 200.0:
        ranked_growth = sorted(valid_growth, key=lambda c: c.bic)
        best = ranked_growth[0] if ranked_growth else o1_fit
        runner_up = ranked_growth[1] if len(ranked_growth) > 1 else None
        return (
            "inconclusive",
            True,
            (
                f"Total observed runtime span ({span_ns:.1f} ns < 200.0 ns) is too small to "
                "separate genuine asymptotic scaling from sub-microsecond timer quantization "
                "or call-overhead jitter."
            ),
            best,
            runner_up,
            candidates,
        )

    if not valid_growth:
        return (
            "inconclusive",
            True,
            "No candidate growth model achieved a positive scaling slope.",
            o1_fit,
            None,
            candidates,
        )

    ranked_growth = sorted(valid_growth, key=lambda c: c.bic)
    best = ranked_growth[0]
    runner_up = ranked_growth[1] if len(ranked_growth) > 1 else None

    if best.nrmse > 0.15:
        return (
            "inconclusive",
            True,
            (
                f"Best candidate {best.complexity} has high normalized error "
                f"(NRMSE={best.nrmse:.3f} > 0.15)."
            ),
            best,
            runner_up,
            candidates,
        )

    if best.complexity != "O(1)" and best.r2 is not None and best.r2 < 0.90:
        return (
            "inconclusive",
            True,
            f"Best candidate {best.complexity} has low R^2 ({best.r2:.3f} < 0.90).",
            best,
            runner_up,
            candidates,
        )

    if (
        runner_up is not None
        and abs(runner_up.nrmse - best.nrmse) < 0.025
        and abs(runner_up.bic - best.bic) < 2.0
    ):
        return (
            "inconclusive",
            True,
            (
                f"Ambiguous fit between {best.complexity} (NRMSE={best.nrmse:.3f}, BIC={best.bic:.2f}) "
                f"and {runner_up.complexity} (NRMSE={runner_up.nrmse:.3f}, BIC={runner_up.bic:.2f})."
            ),
            best,
            runner_up,
            candidates,
        )

    if best.complexity != "O(1)" and growth_ratio < 1.35:
        return (
            "inconclusive",
            True,
            (
                f"Observed runtime growth ({growth_ratio:.2f}x < 1.35x) is too small "
                "to distinguish growth classes reliably from timing jitter."
            ),
            best,
            runner_up,
            candidates,
        )

    r2_text = f"{best.r2:.4f}" if best.r2 is not None else "N/A"
    return (
        best.complexity,
        False,
        (
            f"Best fit {best.complexity} selected by lowest BIC ({best.bic:.2f}), "
            f"NRMSE={best.nrmse:.3f}, R^2={r2_text}."
        ),
        best,
        runner_up,
        candidates,
    )


def _fit_complexity_impl(
    points: Sequence[tuple[int, float]],
    *,
    stratum: str = "default",
    iqrs_ns: Sequence[float] | None = None,
    raw_samples_ns: Sequence[Sequence[float]] | None = None,
    bootstrap_iterations: int = 300,
    bootstrap_seed: int = 42,
    bootstrap_threshold: float = 0.75,
    enforce_min_span: bool = True,
    disclaimer: str = SCALING_DISCLAIMER,
) -> ScalingResult:
    if iqrs_ns is not None and len(iqrs_ns) != len(points):
        raise ValueError(
            f"iqrs_ns length ({len(iqrs_ns)}) must match points length ({len(points)})"
        )
    if raw_samples_ns is not None:
        if len(raw_samples_ns) != len(points):
            raise ValueError(
                f"raw_samples_ns length ({len(raw_samples_ns)}) must match points length ({len(points)})"
            )
        for idx, seq in enumerate(raw_samples_ns):
            if len(seq) == 0:
                raise ValueError(
                    f"raw_samples_ns[{idx}] must be a non-empty sequence"
                )

    if not points:
        return _inconclusive_scaling(
            stratum=stratum,
            reason="No measurement points provided.",
            sizes_used=[],
            medians_ns=[],
            disclaimer=disclaimer,
        )

    indices = sorted(range(len(points)), key=lambda i: int(points[i][0]))
    sizes_used = [int(points[i][0]) for i in indices]
    y = [float(points[i][1]) for i in indices]
    sorted_iqrs: list[float] | None = (
        [float(iqrs_ns[i]) for i in indices] if iqrs_ns is not None else None
    )
    sorted_samples: list[list[float]] | None = (
        [[float(v) for v in raw_samples_ns[i]] for i in indices]
        if raw_samples_ns is not None
        else None
    )

    distinct_sizes = len(set(sizes_used))
    if distinct_sizes < 4:
        return _inconclusive_scaling(
            stratum=stratum,
            reason=f"Fewer than 4 distinct input sizes ({distinct_sizes}); cannot reliably fit scaling.",
            sizes_used=sizes_used,
            medians_ns=y,
            disclaimer=disclaimer,
        )

    min_size = min(sizes_used)
    max_size = max(sizes_used)
    if min_size <= 0 or (max_size / min_size) < 4.0:
        ratio = (max_size / min_size) if min_size > 0 else 0.0
        return _inconclusive_scaling(
            stratum=stratum,
            reason=(
                f"Input size dynamic range ({ratio:.2f}x) is < 4.0x; "
                "insufficient span to distinguish complexity classes."
            ),
            sizes_used=sizes_used,
            medians_ns=y,
            disclaimer=disclaimer,
        )

    if any(not math.isfinite(val) for val in y):
        return _inconclusive_scaling(
            stratum=stratum,
            reason="Non-finite runtime measurement encountered.",
            sizes_used=sizes_used,
            medians_ns=y,
            disclaimer=disclaimer,
        )

    if sorted_samples is not None and any(
        not math.isfinite(val) for seq in sorted_samples for val in seq
    ):
        return _inconclusive_scaling(
            stratum=stratum,
            reason="Non-finite runtime sample encountered.",
            sizes_used=sizes_used,
            medians_ns=y,
            disclaimer=disclaimer,
        )

    mean_y = sum(y) / len(y)
    if mean_y <= 0.0:
        return _inconclusive_scaling(
            stratum=stratum,
            reason="Mean runtime is <= 0; cannot normalize model fit errors.",
            sizes_used=sizes_used,
            medians_ns=y,
            disclaimer=disclaimer,
        )

    will_bootstrap = bool(
        sorted_samples is not None
        and bootstrap_iterations > 0
        and all(len(s) >= 3 for s in sorted_samples)
    )

    if sorted_iqrs is not None and len(sorted_iqrs) > 0 and not will_bootstrap:
        noise_ratios = [
            max(0.0, iqr) / max(med, 1e-9) for iqr, med in zip(sorted_iqrs, y)
        ]
        median_noise = statistics.median(noise_ratios)
        if median_noise > 0.35:
            return _inconclusive_scaling(
                stratum=stratum,
                reason=(
                    f"High measurement noise (median IQR/median = {median_noise:.2f} > 0.35); "
                    "scaling classification would be unreliable."
                ),
                sizes_used=sizes_used,
                medians_ns=y,
                disclaimer=disclaimer,
            )

    (
        point_cls,
        point_inconc,
        point_reason,
        best_fit,
        runner_up,
        candidates,
    ) = _classify_medians(
        sizes_used,
        y,
        enforce_min_span=enforce_min_span,
    )

    if point_inconc:
        return _inconclusive_scaling(
            stratum=stratum,
            reason=point_reason,
            sizes_used=sizes_used,
            medians_ns=y,
            candidates=candidates,
            best_fit=best_fit,
            runner_up=runner_up,
            disclaimer=disclaimer,
        )

    if will_bootstrap:
        assert sorted_samples is not None
        rng = random.Random(bootstrap_seed)
        counts: dict[str, int] = {}
        for _ in range(bootstrap_iterations):
            boot_medians = [
                float(statistics.median(rng.choices(s_i, k=len(s_i))))
                for s_i in sorted_samples
            ]
            boot_cls, _, _, _, _, _ = _classify_medians(
                sizes_used,
                boot_medians,
                enforce_min_span=enforce_min_span,
            )
            counts[boot_cls] = counts.get(boot_cls, 0) + 1

        dist = {
            cls: cnt / bootstrap_iterations
            for cls, cnt in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
        }
        support = dist.get(point_cls, 0.0)
        if support < bootstrap_threshold:
            comp = sorted(
                (
                    (cls, cnt)
                    for cls, cnt in counts.items()
                    if cls not in (point_cls, "inconclusive")
                ),
                key=lambda kv: (-kv[1], kv[0]),
            )
            point_cnt = counts.get(point_cls, 0)
            if comp and (comp[0][1] / bootstrap_iterations) >= 0.10:
                comp_cls, comp_cnt = comp[0]
                comp_frac = comp_cnt / bootstrap_iterations
                reason = (
                    f"Bootstrap resampling unstable "
                    f"({point_cnt}/{bootstrap_iterations} = {support:.0%} {point_cls}, "
                    f"{comp_cnt}/{bootstrap_iterations} = {comp_frac:.0%} {comp_cls}): "
                    f"cannot separate {point_cls} from {comp_cls}."
                )
            else:
                reason = (
                    f"Bootstrap resampling unstable "
                    f"({point_cnt}/{bootstrap_iterations} = {support:.0%} {point_cls}): "
                    "per-size timing distributions are too noisy/overlapping to classify reliably."
                )
            return _inconclusive_scaling(
                stratum=stratum,
                reason=reason,
                sizes_used=sizes_used,
                medians_ns=y,
                candidates=candidates,
                best_fit=best_fit,
                runner_up=runner_up,
                disclaimer=disclaimer,
                bootstrap_support=support,
                bootstrap_distribution=dist,
            )

        return ScalingResult(
            stratum=stratum,
            classification=point_cls,
            is_inconclusive=False,
            reason=point_reason,
            sizes_used=sizes_used,
            medians_ns=y,
            best_fit=best_fit,
            runner_up=runner_up,
            candidates=candidates,
            disclaimer=disclaimer,
            bootstrap_support=support,
            bootstrap_distribution=dist,
        )

    return ScalingResult(
        stratum=stratum,
        classification=point_cls,
        is_inconclusive=False,
        reason=point_reason,
        sizes_used=sizes_used,
        medians_ns=y,
        best_fit=best_fit,
        runner_up=runner_up,
        candidates=candidates,
        disclaimer=disclaimer,
    )


def fit_complexity(
    points: Sequence[tuple[int, float]],
    *,
    stratum: str = "default",
    iqrs_ns: Sequence[float] | None = None,
    raw_samples_ns: Sequence[Sequence[float]] | None = None,
    bootstrap_iterations: int = 300,
    bootstrap_seed: int = 42,
    bootstrap_threshold: float = 0.75,
) -> ScalingResult:
    """Fit empirical runtime scaling against standard asymptotic complexity models."""
    return _fit_complexity_impl(
        points,
        stratum=stratum,
        iqrs_ns=iqrs_ns,
        raw_samples_ns=raw_samples_ns,
        bootstrap_iterations=bootstrap_iterations,
        bootstrap_seed=bootstrap_seed,
        bootstrap_threshold=bootstrap_threshold,
        enforce_min_span=True,
        disclaimer=SCALING_DISCLAIMER,
    )


def fit_opcode_scaling(
    points: Sequence[tuple[int, int]],
    *,
    stratum: str = "default",
) -> ScalingResult:
    """Fit empirical Python opcode scaling against standard asymptotic complexity models."""
    return _fit_complexity_impl(
        [(int(n), float(op)) for n, op in points],
        stratum=stratum,
        enforce_min_span=False,
        disclaimer=OPCODE_NOTE,
    )


def _annotation_is_hash_type(ann: ast.expr | None) -> bool:
    if ann is None:
        return False
    if isinstance(ann, ast.Name):
        return ann.id in _HASH_TYPES
    if isinstance(ann, ast.Attribute):
        return ann.attr in _HASH_TYPES
    if isinstance(ann, ast.Subscript):
        return _annotation_is_hash_type(ann.value)
    if isinstance(ann, ast.BinOp) and isinstance(ann.op, ast.BitOr):
        # Handle e.g. set[int] | None? Only true if all non-None arms are hash types
        parts = [ann.left, ann.right]
        non_none = [
            p
            for p in parts
            if not (isinstance(p, ast.Constant) and p.value is None)
        ]
        return bool(non_none) and all(_annotation_is_hash_type(p) for p in non_none)
    return False


def _expr_is_hash_container(
    expr: ast.expr | None,
    hash_vars: set[str],
) -> bool:
    if expr is None:
        return False
    if isinstance(expr, (ast.Set, ast.SetComp, ast.Dict, ast.DictComp)):
        return True
    if isinstance(expr, ast.Name):
        return expr.id in hash_vars
    if isinstance(expr, ast.Call):
        func = expr.func
        if isinstance(func, ast.Name) and func.id in _HASH_TYPES:
            return True
        if isinstance(func, ast.Attribute):
            if func.attr in ("defaultdict", "Counter", "fromkeys"):
                return True
            if (
                func.attr == "copy"
                and isinstance(func.value, ast.Name)
                and func.value.id in hash_vars
            ):
                return True
    return False


def _expr_is_non_hash_container(expr: ast.expr | None) -> bool:
    if expr is None:
        return False
    if isinstance(expr, (ast.List, ast.ListComp, ast.Tuple, ast.GeneratorExp)):
        return True
    if isinstance(expr, ast.Call):
        if isinstance(expr.func, ast.Name) and expr.func.id in _LIST_OR_SEQ_RESET_CALLS:
            return True
    return False


def _expr_is_membership_exempt(
    expr: ast.expr,
    hash_vars: set[str],
) -> bool:
    if isinstance(expr, (ast.Set, ast.SetComp, ast.Dict, ast.DictComp)):
        return True
    if isinstance(expr, ast.Name) and expr.id in hash_vars:
        return True
    if isinstance(expr, ast.Call):
        func = expr.func
        if isinstance(func, ast.Name):
            if func.id == "range" or func.id in _HASH_TYPES:
                return True
        elif isinstance(func, ast.Attribute):
            if func.attr in ("defaultdict", "Counter", "fromkeys"):
                return True
            if (
                func.attr == "keys"
                and isinstance(func.value, ast.Name)
                and func.value.id in hash_vars
            ):
                return True
    return False


def _is_full_slice(slc: ast.Slice) -> bool:
    return slc.lower is None and slc.upper is None and slc.step is None


def _contains_slice_subscript(node: ast.AST) -> bool:
    for child in ast.walk(node):
        if isinstance(child, ast.Subscript) and isinstance(child.slice, ast.Slice):
            return True
    return False


def _is_zero_constant(node: ast.expr) -> bool:
    return (
        isinstance(node, ast.Constant)
        and type(node.value) is int
        and node.value == 0
    )


def _node_symbol(node: ast.expr) -> str:
    try:
        return ast.unparse(node)
    except Exception:
        return "<expr>"


class _ScopeAnalyzer(ast.NodeVisitor):
    def __init__(self) -> None:
        self.warnings: list[DiagnosticWarning] = []
        self._func_stack: list[tuple[str, int, set[str]]] = []
        self._module_hash_vars: set[str] = set()
        self._module_loop_depth: int = 0

    @property
    def _loop_depth(self) -> int:
        if self._func_stack:
            return self._func_stack[-1][1]
        return self._module_loop_depth

    @_loop_depth.setter
    def _loop_depth(self, value: int) -> None:
        if self._func_stack:
            fn_name, _, hvars = self._func_stack[-1]
            self._func_stack[-1] = (fn_name, value, hvars)
        else:
            self._module_loop_depth = value

    @property
    def _hash_vars(self) -> set[str]:
        if self._func_stack:
            return self._func_stack[-1][2]
        return self._module_hash_vars

    @property
    def _current_func_name(self) -> str | None:
        if self._func_stack:
            return self._func_stack[-1][0]
        return None

    def _emit(
        self,
        *,
        code: str,
        severity: str,
        node: ast.AST,
        symbol: str,
        message: str,
        explanation: str,
    ) -> None:
        self.warnings.append(
            DiagnosticWarning(
                code=code,
                severity=severity,
                line=getattr(node, "lineno", 1),
                col=getattr(node, "col_offset", 0),
                symbol=symbol,
                message=message,
                explanation=explanation,
            )
        )

    def _update_target_binding(
        self,
        target: ast.AST,
        value: ast.expr | None,
        annotation: ast.expr | None = None,
    ) -> None:
        if not isinstance(target, ast.Name):
            return
        name = target.id
        hvars = self._hash_vars
        if _annotation_is_hash_type(annotation) or _expr_is_hash_container(value, hvars):
            hvars.add(name)
        elif value is not None and _expr_is_non_hash_container(value):
            hvars.discard(name)

    def _visit_function(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        for dec in node.decorator_list:
            self.visit(dec)
        for d in node.args.defaults:
            self.visit(d)
        for d in node.args.kw_defaults:
            if d is not None:
                self.visit(d)

        init_hash_vars: set[str] = set()
        all_args = (
            list(node.args.posonlyargs)
            + list(node.args.args)
            + list(node.args.kwonlyargs)
        )
        for arg in all_args:
            if _annotation_is_hash_type(arg.annotation):
                init_hash_vars.add(arg.arg)

        self._func_stack.append((node.name, 0, init_hash_vars))
        try:
            for stmt in node.body:
                self.visit(stmt)
        finally:
            self._func_stack.pop()

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self._visit_function(node)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self._visit_function(node)

    def visit_For(self, node: ast.For) -> None:
        self.visit(node.iter)
        self._loop_depth += 1
        try:
            self.visit(node.target)
            for stmt in node.body:
                self.visit(stmt)
            for stmt in node.orelse:
                self.visit(stmt)
        finally:
            self._loop_depth -= 1

    def visit_AsyncFor(self, node: ast.AsyncFor) -> None:
        self.visit(node.iter)
        self._loop_depth += 1
        try:
            self.visit(node.target)
            for stmt in node.body:
                self.visit(stmt)
            for stmt in node.orelse:
                self.visit(stmt)
        finally:
            self._loop_depth -= 1

    def visit_While(self, node: ast.While) -> None:
        self._loop_depth += 1
        try:
            self.visit(node.test)
            for stmt in node.body:
                self.visit(stmt)
            for stmt in node.orelse:
                self.visit(stmt)
        finally:
            self._loop_depth -= 1

    def visit_Assign(self, node: ast.Assign) -> None:
        self.visit(node.value)
        for target in node.targets:
            self._update_target_binding(target, node.value)
            self.visit(target)

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        if node.value is not None:
            self.visit(node.value)
        self._update_target_binding(node.target, node.value, node.annotation)
        self.visit(node.target)

    def visit_NamedExpr(self, node: ast.NamedExpr) -> None:
        self.visit(node.value)
        self._update_target_binding(node.target, node.value)
        self.visit(node.target)

    def visit_Call(self, node: ast.Call) -> None:
        in_loop = self._loop_depth > 0
        func = node.func

        # 1. LOOP_POP_ZERO
        if (
            isinstance(func, ast.Attribute)
            and func.attr == "pop"
            and len(node.args) == 1
            and not node.keywords
            and _is_zero_constant(node.args[0])
        ):
            severity = "warning" if in_loop else "info"
            self._emit(
                code="LOOP_POP_ZERO",
                severity=severity,
                node=node,
                symbol=_node_symbol(node),
                message=(
                    "Calling .pop(0) inside a loop shifts all remaining list elements (O(N) per call)."
                    if in_loop
                    else "Calling .pop(0) on a Python list shifts all remaining elements (O(N))."
                ),
                explanation=(
                    "Python list.pop(0) takes O(N) time because every subsequent element is shifted left. "
                    "Consider collections.deque.popleft() for O(1) FIFO queue operations."
                ),
            )

        # 4. LOOP_REPEATED_SORT
        if in_loop and (
            (isinstance(func, ast.Name) and func.id == "sorted")
            or (isinstance(func, ast.Attribute) and func.attr == "sort")
        ):
            self._emit(
                code="LOOP_REPEATED_SORT",
                severity="warning",
                node=node,
                symbol=_node_symbol(func),
                message="Sorting inside a loop can multiply runtime by O(N log N) per iteration.",
                explanation=(
                    "Repeatedly calling sorted() or .sort() inside a loop often indicates work that "
                    "can be hoisted outside the loop or replaced with a heap/bisect structure."
                ),
            )

        # 5. LOOP_COPY (copy.copy, copy.deepcopy, .copy(), list(x))
        if in_loop:
            is_copy_call = False
            if (
                isinstance(func, ast.Attribute)
                and isinstance(func.value, ast.Name)
                and func.value.id == "copy"
                and func.attr in ("copy", "deepcopy")
            ):
                is_copy_call = True
            elif isinstance(func, ast.Name) and func.id in ("copy", "deepcopy"):
                is_copy_call = True
            elif (
                isinstance(func, ast.Attribute)
                and func.attr == "copy"
                and not node.args
                and not node.keywords
            ):
                is_copy_call = True
            elif (
                isinstance(func, ast.Name)
                and func.id == "list"
                and len(node.args) == 1
                and not node.keywords
            ):
                is_copy_call = True

            if is_copy_call:
                self._emit(
                    code="LOOP_COPY",
                    severity="warning",
                    node=node,
                    symbol=_node_symbol(node),
                    message="Copying or materializing a collection inside a loop adds O(N) work per iteration.",
                    explanation=(
                        "Calls like copy.copy(), copy.deepcopy(), .copy(), or list(x) inside a loop "
                        "allocate and copy O(N) elements repeatedly. Consider in-place updates with backtracking "
                        "or reusing a buffer."
                    ),
                )

        # 6. RECURSIVE_SLICE
        cur_fn = self._current_func_name
        if cur_fn is not None:
            is_recursive_call = (
                (isinstance(func, ast.Name) and func.id == cur_fn)
                or (
                    isinstance(func, ast.Attribute)
                    and isinstance(func.value, ast.Name)
                    and func.value.id == "self"
                    and func.attr == cur_fn
                )
            )
            if is_recursive_call:
                arg_exprs = list(node.args) + [kw.value for kw in node.keywords]
                if any(_contains_slice_subscript(arg) for arg in arg_exprs):
                    self._emit(
                        code="RECURSIVE_SLICE",
                        severity="warning",
                        node=node,
                        symbol=_node_symbol(node),
                        message=(
                            f"Recursive call to '{cur_fn}' passes a sliced sequence, copying O(N) elements per call."
                        ),
                        explanation=(
                            "Slicing a list or string in a recursive call allocates a new copy at each frame, "
                            "often turning O(N) recursion into O(N^2) time and memory. Pass index bounds (lo, hi) instead."
                        ),
                    )

        self.generic_visit(node)

    def visit_Subscript(self, node: ast.Subscript) -> None:
        if (
            self._loop_depth > 0
            and isinstance(node.ctx, ast.Load)
            and isinstance(node.slice, ast.Slice)
        ):
            if _is_full_slice(node.slice):
                self._emit(
                    code="LOOP_COPY",
                    severity="warning",
                    node=node,
                    symbol=_node_symbol(node),
                    message="Full slice [:] inside a loop copies the entire sequence on each iteration.",
                    explanation=(
                        "Evaluating x[:] inside a loop allocates a shallow copy of size O(N) on every iteration."
                    ),
                )
            else:
                self._emit(
                    code="LOOP_SLICE",
                    severity="warning",
                    node=node,
                    symbol=_node_symbol(node),
                    message="Slicing inside a loop allocates and copies a subsequence (O(K) per iteration).",
                    explanation=(
                        "Python sequence slicing creates a new copy of the slice. Inside a loop this can "
                        "introduce O(N^2) total work; consider index arithmetic or memoryview/pointers."
                    ),
                )
        self.generic_visit(node)

    def visit_Compare(self, node: ast.Compare) -> None:
        if self._loop_depth > 0:
            hvars = self._hash_vars
            for op, comparator in zip(node.ops, node.comparators):
                if isinstance(op, (ast.In, ast.NotIn)):
                    if not _expr_is_membership_exempt(comparator, hvars):
                        self._emit(
                            code="LOOP_LINEAR_MEMBERSHIP",
                            severity="warning",
                            node=node,
                            symbol=_node_symbol(comparator),
                            message=(
                                "Membership check ('in' / 'not in') inside a loop may scan linearly in O(N)."
                            ),
                            explanation=(
                                "Checking membership in a list, tuple, or unrecognized variable takes O(N) time "
                                "per iteration. Convert the target to a set or dict when order/duplicates allow."
                            ),
                        )
        self.generic_visit(node)

    def visit_ListComp(self, node: ast.ListComp) -> None:
        if self._loop_depth > 0:
            self._emit(
                code="LOOP_ALLOCATION",
                severity="info",
                node=node,
                symbol="list comprehension",
                message="List comprehension allocated inside a loop.",
                explanation=(
                    "Allocating new containers inside a loop increases allocation pressure and may add O(N) work."
                ),
            )
        self.generic_visit(node)

    def visit_SetComp(self, node: ast.SetComp) -> None:
        if self._loop_depth > 0:
            self._emit(
                code="LOOP_ALLOCATION",
                severity="info",
                node=node,
                symbol="set comprehension",
                message="Set comprehension allocated inside a loop.",
                explanation=(
                    "Allocating new containers inside a loop increases allocation pressure and may add O(N) work."
                ),
            )
        self.generic_visit(node)

    def visit_DictComp(self, node: ast.DictComp) -> None:
        if self._loop_depth > 0:
            self._emit(
                code="LOOP_ALLOCATION",
                severity="info",
                node=node,
                symbol="dict comprehension",
                message="Dict comprehension allocated inside a loop.",
                explanation=(
                    "Allocating new containers inside a loop increases allocation pressure and may add O(N) work."
                ),
            )
        self.generic_visit(node)

    def visit_BinOp(self, node: ast.BinOp) -> None:
        if self._loop_depth > 0 and isinstance(node.op, ast.Mult):
            if isinstance(node.left, ast.List) or isinstance(node.right, ast.List):
                self._emit(
                    code="LOOP_ALLOCATION",
                    severity="info",
                    node=node,
                    symbol=_node_symbol(node),
                    message="List repetition allocation ([...] * n) inside a loop.",
                    explanation=(
                        "Allocating a new list inside each loop iteration increases memory traffic; "
                        "consider reusing a pre-allocated buffer if size is fixed."
                    ),
                )
        self.generic_visit(node)


def analyze_ast(file_path: str | Path) -> list[DiagnosticWarning]:
    """Run static AST heuristic diagnostics on a Python solution file."""
    resolved = Path(file_path).expanduser().resolve()
    if not resolved.exists():
        raise SolutionDiscoveryError(f"Solution file not found for AST analysis: {resolved}")
    if not resolved.is_file():
        raise SolutionDiscoveryError(f"Solution path is not a file: {resolved}")

    try:
        source = resolved.read_text(encoding="utf-8")
    except OSError as exc:
        raise SolutionDiscoveryError(
            f"Could not read solution file {resolved}: {exc}"
        ) from exc

    try:
        tree = ast.parse(source, filename=str(resolved))
    except SyntaxError as exc:
        raise SolutionDiscoveryError(
            f"Syntax error while parsing {resolved}: {exc}"
        ) from exc

    analyzer = _ScopeAnalyzer()
    analyzer.visit(tree)
    analyzer.warnings.sort(key=lambda w: (w.line, w.col, w.code))
    return analyzer.warnings
