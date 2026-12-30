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


def _relative_weights(
    y: list[float], mean_y: float
) -> tuple[list[float], list[float]]:
    """Relative-error weights ``w_i = 1/y_i`` and per-point denominators.

    ``y_i == 0`` (or a non-positive measurement) is guarded by falling back
    to ``mean_y`` (or 1.0 when even the mean is not positive) so neither the
    weights nor relative errors divide by zero.
    """
    denoms: list[float] = []
    weights: list[float] = []
    for yi in y:
        denom = yi if yi > 0.0 else (mean_y if mean_y > 0.0 else 1.0)
        denoms.append(denom)
        weights.append(1.0 / denom if denom > 0.0 else 1.0)
    return weights, denoms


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

    # Weighted least squares with relative-error weights w_i = 1/y_i in the
    # normal equations. Unweighted OLS lets the largest size dominate (its
    # raw squared error / basis leverage dwarfs the small sizes); weighting
    # by 1/y_i balances relative errors across sizes.
    weights, denoms = _relative_weights(y, mean_y)
    sum_w = sum(weights)
    sum_wx = sum(wi * xi for wi, xi in zip(weights, x, strict=True))
    sum_wy = sum(wi * yi for wi, yi in zip(weights, y, strict=True))
    sum_wxx = sum(wi * xi * xi for wi, xi in zip(weights, x, strict=True))
    sum_wxy = sum(wi * xi * yi for wi, xi, yi in zip(weights, x, y, strict=True))

    if sum_w <= 0.0:
        return ModelFit(
            complexity=complexity,
            r2=None,
            nrmse=0.0,
            bic=0.0,
            a_coeff=0.0,
            b_coeff=mean_y,
            valid=False,
        )

    mean_x_w = sum_wx / sum_w
    mean_y_w = sum_wy / sum_w
    sxx_w = sum_wxx - sum_wx * sum_wx / sum_w
    sxy_w = sum_wxy - sum_wx * sum_wy / sum_w

    if sxx_w <= 0.0:
        return ModelFit(
            complexity=complexity,
            r2=None,
            nrmse=0.0,
            bic=0.0,
            a_coeff=0.0,
            b_coeff=mean_y,
            valid=False,
        )

    a = sxy_w / sxx_w
    b = mean_y_w - a * mean_x_w
    if b < 0.0:
        a = (sum_wxy / sum_wxx) if sum_wxx > 0.0 else 0.0
        b = 0.0
    if a < 0.0:
        # Clamp to a >= 0, b >= 0; a == 0 makes the model invalid below.
        a = 0.0
        b = max(mean_y_w, 0.0)

    valid = a > 0.0 and math.isfinite(a) and math.isfinite(b)
    y_hat = [a * xi + b for xi in x]
    sse = sum((yi - yhi) ** 2 for yi, yhi in zip(y, y_hat, strict=True))
    rel_rmse = math.sqrt(
        sum(
            ((yi - yhi) / denom) ** 2
            for yi, yhi, denom in zip(y, y_hat, denoms, strict=True)
        )
        / m
    )
    # Primary error metric / ranking field: relative RMSE (kept in the
    # backwards-compatible ``nrmse`` field). R^2 stays the usual unweighted
    # coefficient of determination of the fitted curve.
    nrmse = rel_rmse
    r2 = (1.0 - sse / ss_tot) if ss_tot > 0.0 else (1.0 if sse == 0.0 else 0.0)
    # BIC kept for backwards compatibility (consumers display it), now from
    # the weighted MSE actually minimized. Still charged k=2 even when the
    # intercept was clamped, matching the previous convention.
    weighted_mse = (
        sum(wi * (yi - yhi) ** 2 for wi, yi, yhi in zip(weights, y, y_hat, strict=True))
        / sum_w
    )
    k = 2
    bic = m * math.log(max(weighted_mse, 1e-18)) + k * math.log(m)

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
    min_span_ns: float = 200.0,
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
    o1_weights, o1_denoms = _relative_weights(y, mean_y)
    o1_sum_w = sum(o1_weights)
    o1_weighted_mse = (
        sum(wi * (yi - mean_y) ** 2 for wi, yi in zip(o1_weights, y, strict=True))
        / o1_sum_w
        if o1_sum_w > 0.0
        else 0.0
    )
    # O(1) nrmse is the same relative RMSE used for growth models so the
    # flatness / strong-growth comparisons below stay apples-to-apples.
    o1_fit = ModelFit(
        complexity="O(1)",
        r2=None,
        nrmse=math.sqrt(
            sum(((yi - mean_y) / denom) ** 2 for yi, denom in zip(y, o1_denoms, strict=True))
            / m
        ),
        bic=m * math.log(max(o1_weighted_mse, 1e-18)) + 1 * math.log(m),
        a_coeff=0.0,
        b_coeff=mean_y,
        valid=True,
    )

    # log2(max(n, 2)) keeps log bases well-defined at N=1 (log = 1, not 0)
    # instead of disabling the log models whenever a size of 1 is present.
    log2_n = [math.log2(max(n, 2)) for n in sizes_used]
    sqrt_n = [math.sqrt(max(n, 0)) for n in sizes_used]

    def _capped_pow2(n: int) -> float:
        # Cap before any gating check so huge sizes cannot overflow float.
        if n > 60:
            return 1e18
        return min(2.0**n, 1e18)

    pow2_n = [_capped_pow2(n) for n in sizes_used]
    # Exponential bases are only meaningful / safe for bounded sizes.
    allow_exponential = bool(sizes_used) and max(sizes_used) <= 30
    growth_specs: list[tuple[str, list[float], bool]] = [
        (
            "O(log N)",
            list(log2_n),
            True,
        ),
        (
            "O(sqrt N)",
            list(sqrt_n),
            True,
        ),
        (
            "O(N)",
            [float(n) for n in sizes_used],
            True,
        ),
        (
            "O(N log N)",
            [float(n) * log_n for n, log_n in zip(sizes_used, log2_n, strict=True)],
            True,
        ),
        (
            "O(N log^2 N)",
            [
                float(n) * log_n * log_n
                for n, log_n in zip(sizes_used, log2_n, strict=True)
            ],
            True,
        ),
        (
            "O(N sqrt N)",
            [float(n) * sqrt_v for n, sqrt_v in zip(sizes_used, sqrt_n, strict=True)],
            True,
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
        (
            "O(2^N)",
            list(pow2_n),
            allow_exponential,
        ),
        (
            "O(N*2^N)",
            [
                min(float(n) * pow2_v, 1e18)
                for n, pow2_v in zip(sizes_used, pow2_n, strict=True)
            ],
            allow_exponential,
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

    strong_growth = (not enforce_min_span or span_ns >= min_span_ns) and any(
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

    if enforce_min_span and span_ns < min_span_ns:
        # Rank by relative RMSE (nrmse); BIC's k*log(m) penalty cancels
        # across these equal-k growth models, so it cannot separate them.
        ranked_growth = sorted(valid_growth, key=lambda c: c.nrmse)
        best = ranked_growth[0] if ranked_growth else o1_fit
        runner_up = ranked_growth[1] if len(ranked_growth) > 1 else None
        return (
            "inconclusive",
            True,
            (
                f"Total observed runtime span ({span_ns:.1f} ns < {min_span_ns:.1f} ns) is too small to "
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

    ranked_growth = sorted(valid_growth, key=lambda c: c.nrmse)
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

    # Ambiguity guard in relative-RMSE terms (replacing the old BIC gap,
    # whose k*log(m) terms cancel for equal-k models): runner-up within
    # 25% relative RMSE -- or within the exp(1/m) ratio that a BIC gap < 2
    # used to imply for m points -- and within 0.025 absolute NRMSE.
    ambiguous = False
    if runner_up is not None and abs(runner_up.nrmse - best.nrmse) < 0.025:
        if best.nrmse <= 0.0:
            ambiguous = runner_up.nrmse <= 0.0
        else:
            ratio_threshold = max(1.25, math.exp(1.0 / max(m, 1)))
            ambiguous = (runner_up.nrmse / best.nrmse) < ratio_threshold
    if ambiguous:
        assert runner_up is not None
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
            f"Best fit {best.complexity} selected by lowest relative RMSE "
            f"(NRMSE={best.nrmse:.3f}, BIC={best.bic:.2f}), R^2={r2_text}."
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
    min_span_ns: float = 200.0,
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

    if sorted_iqrs is not None and len(sorted_iqrs) > 0:
        noise_ratios = [
            max(0.0, iqr) / max(med, 1e-9)
            for iqr, med in zip(sorted_iqrs, y, strict=True)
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
        min_span_ns=min_span_ns,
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
                min_span_ns=min_span_ns,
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
    min_span_ns: float = 200.0,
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
        min_span_ns=min_span_ns,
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


def _is_none_annotation(ann: ast.expr | None) -> bool:
    if ann is None:
        return True
    if isinstance(ann, ast.Constant):
        return ann.value is None
    if isinstance(ann, ast.Name):
        return ann.id in ("None", "NoneType")
    if isinstance(ann, ast.Attribute):
        return ann.attr in ("None", "NoneType")
    return False


def _annotation_is_hash_type(ann: ast.expr | None) -> bool:
    if ann is None:
        return False
    if isinstance(ann, ast.Constant) and isinstance(ann.value, str):
        # Quoted annotation, e.g. seen: "Optional[set[int]]"
        try:
            parsed = ast.parse(ann.value, mode="eval").body
        except SyntaxError:
            return False
        return _annotation_is_hash_type(parsed)
    if isinstance(ann, ast.Name):
        return ann.id in _HASH_TYPES
    if isinstance(ann, ast.Attribute):
        return ann.attr in _HASH_TYPES
    if isinstance(ann, ast.Subscript):
        head = ann.value
        head_name = None
        if isinstance(head, ast.Name):
            head_name = head.id
        elif isinstance(head, ast.Attribute):
            head_name = head.attr
        if head_name == "Optional":
            # Optional[X] == Union[X, None]
            return _annotation_is_hash_type(ann.slice)
        if head_name == "Union":
            elts = ann.slice.elts if isinstance(ann.slice, ast.Tuple) else [ann.slice]
            non_none = [e for e in elts if not _is_none_annotation(e)]
            return bool(non_none) and all(
                _annotation_is_hash_type(e) for e in non_none
            )
        # set[int], Dict[str, int], typing.Set[int], ...
        return _annotation_is_hash_type(head)
    if isinstance(ann, ast.BinOp) and isinstance(ann.op, ast.BitOr):
        # X | Y | None: only true if all non-None arms are hash types.
        # Recursion flattens nested ``|`` chains.
        non_none = [
            p
            for p in (ann.left, ann.right)
            if not _is_none_annotation(p)
        ]
        return bool(non_none) and all(_annotation_is_hash_type(p) for p in non_none)
    return False


def _annotation_is_str_type(ann: ast.expr | None) -> bool:
    if ann is None:
        return False
    if isinstance(ann, ast.Name):
        return ann.id == "str"
    if isinstance(ann, ast.Attribute):
        return ann.attr == "str"
    if isinstance(ann, ast.Constant) and isinstance(ann.value, str):
        return ann.value.strip() == "str"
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
    if isinstance(expr, ast.Attribute):
        # Attribute bindings such as self.seen are tracked by dotted key.
        return _node_symbol(expr) in hash_vars
    if isinstance(expr, ast.Call):
        func = expr.func
        if isinstance(func, ast.Name) and func.id in _HASH_TYPES:
            return True
        if isinstance(func, ast.Attribute):
            if func.attr in ("defaultdict", "Counter", "fromkeys"):
                return True
            if func.attr == "copy" and _expr_is_hash_container(
                func.value, hash_vars
            ):
                return True
    return False


def _expr_is_non_hash_container(expr: ast.expr | None) -> bool:
    if expr is None:
        return False
    if isinstance(expr, (ast.List, ast.ListComp, ast.Tuple, ast.GeneratorExp)):
        return True
    return (
        isinstance(expr, ast.Call)
        and isinstance(expr.func, ast.Name)
        and expr.func.id in _LIST_OR_SEQ_RESET_CALLS
    )


def _expr_is_known_non_hash_container(
    expr: ast.expr | None, hash_vars: set[str]
) -> bool:
    """True when ``expr`` is definitely not a hash container.

    Covers list/tuple literals and sequence constructors, a ``Name`` /
    ``Attribute`` that is not a known hash var (e.g. rebound ``seen = nums``
    where ``nums`` is a list), a slice (always a list/str copy), and a
    ``.copy()`` of something that is not a known hash container.
    """
    if expr is None:
        return False
    if _expr_is_non_hash_container(expr):
        return True
    if isinstance(expr, ast.Name):
        return expr.id not in hash_vars
    if isinstance(expr, ast.Attribute):
        return _node_symbol(expr) not in hash_vars
    if isinstance(expr, ast.Subscript) and isinstance(expr.slice, ast.Slice):
        return True
    if (
        isinstance(expr, ast.Call)
        and isinstance(expr.func, ast.Attribute)
        and expr.func.attr == "copy"
    ):
        return not _expr_is_hash_container(expr.func.value, hash_vars)
    return False


# Membership in a short constant literal is O(1)-ish for practical purposes
# (vowels, brackets, an alphabet, ...); scanning it is not a linear-membership
# trap worth warning about. 32 covers alphabets / digit strings with room.
_SMALL_CONSTANT_MEMBERSHIP_MAX: Final[int] = 32


def _is_primitive_constant(node: ast.expr) -> bool:
    if isinstance(node, ast.Constant):
        return type(node.value) in (int, float, complex, str, bytes, bool, type(None))
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        return (
            isinstance(node.operand, ast.Constant)
            and type(node.operand.value) in (int, float, complex)
        )
    if isinstance(node, (ast.Tuple, ast.List, ast.Set)):
        return all(_is_primitive_constant(elt) for elt in node.elts)
    return False


def _is_small_constant_membership_container(expr: ast.expr) -> bool:
    if isinstance(expr, ast.Constant) and type(expr.value) in (str, bytes):
        return len(expr.value) <= _SMALL_CONSTANT_MEMBERSHIP_MAX
    if isinstance(expr, (ast.Tuple, ast.List, ast.Set)):
        return len(expr.elts) <= _SMALL_CONSTANT_MEMBERSHIP_MAX and all(
            _is_primitive_constant(elt) for elt in expr.elts
        )
    return False


def _expr_is_string_producing(
    expr: ast.expr | None, str_vars: set[str]
) -> bool:
    if expr is None:
        return False
    if isinstance(expr, ast.Constant):
        return isinstance(expr.value, str)
    if isinstance(expr, ast.JoinedStr):
        return True
    if isinstance(expr, ast.Name):
        return expr.id in str_vars
    if isinstance(expr, ast.Attribute):
        return _node_symbol(expr) in str_vars
    if isinstance(expr, ast.Subscript):
        # s[i] / s[i:j] of a known string is a string.
        return _expr_is_string_producing(expr.value, str_vars)
    if isinstance(expr, ast.Call):
        func = expr.func
        if isinstance(func, ast.Name) and func.id == "str":
            return True
        if isinstance(func, ast.Attribute) and func.attr == "join":
            return _expr_is_string_producing(func.value, str_vars)
        return False
    if isinstance(expr, ast.BinOp) and isinstance(expr.op, (ast.Add, ast.Mod)):
        return _expr_is_string_producing(
            expr.left, str_vars
        ) or _expr_is_string_producing(expr.right, str_vars)
    if isinstance(expr, ast.IfExp):
        return _expr_is_string_producing(
            expr.body, str_vars
        ) or _expr_is_string_producing(expr.orelse, str_vars)
    return False


def _expr_is_membership_exempt(
    expr: ast.expr,
    hash_vars: set[str],
) -> bool:
    if isinstance(expr, (ast.Set, ast.SetComp, ast.Dict, ast.DictComp)):
        return True
    if _is_small_constant_membership_container(expr):
        return True
    if isinstance(expr, ast.Name) and expr.id in hash_vars:
        return True
    if isinstance(expr, ast.Attribute) and _node_symbol(expr) in hash_vars:
        return True
    if isinstance(expr, ast.Call):
        func = expr.func
        if isinstance(func, ast.Name):
            if func.id == "range" or func.id in _HASH_TYPES:
                return True
        elif isinstance(func, ast.Attribute):
            if func.attr in ("defaultdict", "Counter", "fromkeys"):
                return True
            if func.attr == "keys" and _expr_is_hash_container(
                func.value, hash_vars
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
        # Stack entries: (function name, loop depth, hash-var keys, str-var keys)
        self._func_stack: list[tuple[str, int, set[str], set[str]]] = []
        self._module_hash_vars: set[str] = set()
        self._module_str_vars: set[str] = set()
        self._module_loop_depth: int = 0
        # Attribute keys (e.g. "self.seen") persist across methods of a
        # class: __init__ assigning self.seen = set() must make membership
        # checks in other methods exempt. Tracked analyzer-wide by key.
        self._attr_hash_vars: set[str] = set()
        self._attr_str_vars: set[str] = set()

    @property
    def _loop_depth(self) -> int:
        if self._func_stack:
            return self._func_stack[-1][1]
        return self._module_loop_depth

    @_loop_depth.setter
    def _loop_depth(self, value: int) -> None:
        if self._func_stack:
            fn_name, _, hvars, svars = self._func_stack[-1]
            self._func_stack[-1] = (fn_name, value, hvars, svars)
        else:
            self._module_loop_depth = value

    @property
    def _hash_vars(self) -> set[str]:
        if self._func_stack:
            return self._func_stack[-1][2]
        return self._module_hash_vars

    @property
    def _str_vars(self) -> set[str]:
        if self._func_stack:
            return self._func_stack[-1][3]
        return self._module_str_vars

    def _effective_hash_vars(self) -> set[str]:
        return self._hash_vars | self._attr_hash_vars

    def _effective_str_vars(self) -> set[str]:
        return self._str_vars | self._attr_str_vars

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
        # Tuple/list unpacking from a matching literal: seen, out = set(), []
        if (
            isinstance(target, (ast.Tuple, ast.List))
            and isinstance(value, (ast.Tuple, ast.List))
            and len(target.elts) == len(value.elts)
        ):
            for elt_target, elt_value in zip(target.elts, value.elts, strict=True):
                self._update_target_binding(elt_target, elt_value)
            return
        if isinstance(target, ast.Starred):
            self._update_target_binding(target.value, value, annotation)
            return
        if isinstance(target, ast.Attribute):
            key = _node_symbol(target)
            hvars = self._hash_vars
            effective = self._effective_hash_vars()
            if _annotation_is_hash_type(annotation) or _expr_is_hash_container(
                value, effective
            ):
                hvars.add(key)
                self._attr_hash_vars.add(key)
            elif value is not None and _expr_is_known_non_hash_container(
                value, effective
            ):
                hvars.discard(key)
                self._attr_hash_vars.discard(key)
            return
        if not isinstance(target, ast.Name):
            return
        name = target.id
        hvars = self._hash_vars
        effective = self._effective_hash_vars()
        if _annotation_is_hash_type(annotation) or _expr_is_hash_container(
            value, effective
        ):
            hvars.add(name)
        elif value is not None and _expr_is_known_non_hash_container(
            value, effective
        ):
            # Includes rebinding to a non-hash Name (seen = nums) and to
            # list/tuple literals or sequence constructors.
            hvars.discard(name)

    def _update_str_binding(
        self,
        target: ast.AST,
        value: ast.expr | None,
        annotation: ast.expr | None = None,
        *,
        is_augassign: bool = False,
    ) -> None:
        if (
            isinstance(target, (ast.Tuple, ast.List))
            and isinstance(value, (ast.Tuple, ast.List))
            and len(target.elts) == len(value.elts)
        ):
            for elt_target, elt_value in zip(target.elts, value.elts, strict=True):
                self._update_str_binding(elt_target, elt_value, is_augassign=is_augassign)
            return
        if isinstance(target, ast.Starred):
            self._update_str_binding(
                target.value, value, annotation, is_augassign=is_augassign
            )
            return
        key: str | None = None
        is_attr = False
        if isinstance(target, ast.Name):
            key = target.id
        elif isinstance(target, ast.Attribute):
            key = _node_symbol(target)
            is_attr = True
        if key is None:
            return
        svars = self._str_vars
        effective = self._effective_str_vars()
        if _annotation_is_str_type(annotation) or _expr_is_string_producing(
            value, effective
        ):
            svars.add(key)
            if is_attr:
                self._attr_str_vars.add(key)
        elif is_augassign:
            # ``s += <unknown>`` neither proves nor disproves that s is a
            # string; leave any existing string-var tracking unchanged.
            return
        elif value is not None and (
            isinstance(
                value, (ast.Constant, ast.List, ast.Tuple, ast.Set, ast.Dict)
            )
            or (isinstance(value, ast.Name) and value.id not in effective)
            or (
                isinstance(value, ast.Attribute)
                and _node_symbol(value) not in effective
            )
        ):
            svars.discard(key)
            if is_attr:
                self._attr_str_vars.discard(key)

    def _visit_function(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        for dec in node.decorator_list:
            self.visit(dec)
        for d in node.args.defaults:
            self.visit(d)
        for d in node.args.kw_defaults:
            if d is not None:
                self.visit(d)

        # Inherit the enclosing scope's tracked vars (closure variables such
        # as an outer ``seen = set(...)`` are visible to a nested def), minus
        # names shadowed by this function's own parameters.
        init_hash_vars: set[str] = set(self._hash_vars)
        init_str_vars: set[str] = set(self._str_vars)
        all_args = (
            list(node.args.posonlyargs)
            + list(node.args.args)
            + list(node.args.kwonlyargs)
        )
        extra_args = [
            a for a in (node.args.vararg, node.args.kwarg) if a is not None
        ]
        for arg in all_args + extra_args:
            init_hash_vars.discard(arg.arg)
            init_hash_vars = {
                k for k in init_hash_vars if not k.startswith(arg.arg + ".")
            }
            init_str_vars.discard(arg.arg)
            init_str_vars = {
                k for k in init_str_vars if not k.startswith(arg.arg + ".")
            }
        for arg in all_args + extra_args:
            if _annotation_is_hash_type(arg.annotation):
                init_hash_vars.add(arg.arg)
            if _annotation_is_str_type(arg.annotation):
                init_str_vars.add(arg.arg)

        self._func_stack.append((node.name, 0, init_hash_vars, init_str_vars))
        try:
            for stmt in node.body:
                self.visit(stmt)
        finally:
            self._func_stack.pop()

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self._visit_function(node)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self._visit_function(node)

    def _visit_for_loop(self, node: ast.For | ast.AsyncFor) -> None:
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

    def visit_For(self, node: ast.For) -> None:
        self._visit_for_loop(node)

    def visit_AsyncFor(self, node: ast.AsyncFor) -> None:
        self._visit_for_loop(node)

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
            self._update_str_binding(target, node.value)
            self.visit(target)

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        if node.value is not None:
            self.visit(node.value)
        self._update_target_binding(node.target, node.value, node.annotation)
        self._update_str_binding(node.target, node.value, node.annotation)
        self.visit(node.target)

    def visit_NamedExpr(self, node: ast.NamedExpr) -> None:
        self.visit(node.value)
        self._update_target_binding(node.target, node.value)
        self._update_str_binding(node.target, node.value)
        self.visit(node.target)

    def visit_AugAssign(self, node: ast.AugAssign) -> None:
        self.visit(node.value)
        if self._loop_depth > 0 and isinstance(node.op, ast.Add):
            target_key: str | None = None
            if isinstance(node.target, ast.Name):
                target_key = node.target.id
            elif isinstance(node.target, ast.Attribute):
                target_key = _node_symbol(node.target)
            rhs_is_str = _expr_is_string_producing(
                node.value, self._effective_str_vars()
            )
            if rhs_is_str or (
                target_key is not None
                and target_key in self._effective_str_vars()
            ):
                # Info only: CPython optimizes ``s += piece`` when s has a
                # single reference, so this is not always quadratic -- but
                # in general repeated concatenation can still copy O(N)
                # per iteration, and "".join(...) avoids the question.
                self._emit(
                    code="LOOP_STRING_CONCAT",
                    severity="info",
                    node=node,
                    symbol=_node_symbol(node.target),
                    message="String concatenation with '+=' inside a loop can repeatedly copy the accumulated string.",
                    explanation=(
                        "Appending to a string with += inside a loop may copy the whole "
                        "accumulated string each iteration in general (CPython's refcount "
                        "optimization only helps in narrow cases). Collect pieces in a list "
                        "and use ''.join(pieces) for guaranteed linear behavior."
                    ),
                )
        self._update_str_binding(node.target, node.value, is_augassign=True)
        self.visit(node.target)

    def visit_Call(self, node: ast.Call) -> None:
        in_loop = self._loop_depth > 0
        func = node.func

        # 1. LOOP_POP_ZERO (suppressed for dict/set receivers: pop is O(1))
        if (
            isinstance(func, ast.Attribute)
            and func.attr == "pop"
            and not _expr_is_hash_container(
                func.value, self._effective_hash_vars()
            )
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

        # 1b. LOOP_INSERT_ZERO: list.insert(i, x) in a loop shifts the tail.
        # Risky when i is 0 / a non-negative constant / a variable index;
        # a negative constant index or insert(len(seq), x) appends at the
        # end and is not flagged. Hash containers have no insert().
        if (
            in_loop
            and isinstance(func, ast.Attribute)
            and func.attr == "insert"
            and len(node.args) >= 1
            and not _expr_is_hash_container(
                func.value, self._effective_hash_vars()
            )
        ):
            index_arg = node.args[0]
            risky_insert = True
            if (
                isinstance(index_arg, ast.Call)
                and isinstance(index_arg.func, ast.Name)
                and index_arg.func.id == "len"
                and len(index_arg.args) == 1
                and _node_symbol(index_arg.args[0]) == _node_symbol(func.value)
            ):
                risky_insert = False
            elif isinstance(index_arg, ast.Constant) and type(index_arg.value) is int:
                risky_insert = index_arg.value >= 0
            elif (
                isinstance(index_arg, ast.UnaryOp)
                and isinstance(index_arg.op, ast.USub)
                and isinstance(index_arg.operand, ast.Constant)
                and type(index_arg.operand.value) is int
            ):
                # Negative constant index: inserts a fixed distance from
                # the end, so the shift is O(1).
                risky_insert = False
            elif (
                isinstance(index_arg, ast.UnaryOp)
                and isinstance(index_arg.op, ast.UAdd)
                and isinstance(index_arg.operand, ast.Constant)
                and type(index_arg.operand.value) is int
            ):
                risky_insert = index_arg.operand.value >= 0
            if risky_insert:
                self._emit(
                    code="LOOP_INSERT_ZERO",
                    severity="warning",
                    node=node,
                    symbol=_node_symbol(node),
                    message="Calling .insert(...) inside a loop shifts elements (O(N) per call) for a 0, non-negative, or variable index.",
                    explanation=(
                        "list.insert(i, x) shifts every element at or after position i, so "
                        "insert(0, x) -- and insert at a variable or non-negative index -- "
                        "costs O(N) per call inside a loop. Append at the end, or use "
                        "collections.deque for queue-style insertion."
                    ),
                )

        # 1c. LOOP_LINEAR_SCAN: .index()/.count() searches and
        # sum()/min()/max() reductions each scan O(N) per iteration.
        # min(a, b) with 2+ positional args compares scalars in O(1) and is
        # not flagged; small constant literals are exempt.
        if in_loop:
            scan_name: str | None = None
            receiver = func.value if isinstance(func, ast.Attribute) else None
            if (
                isinstance(func, ast.Attribute)
                and func.attr in ("index", "count")
                and receiver is not None
                and not _is_small_constant_membership_container(receiver)
                and not (
                    isinstance(receiver, ast.Call)
                    and isinstance(receiver.func, ast.Name)
                    and receiver.func.id == "range"
                )
            ):
                scan_name = func.attr
            elif (
                isinstance(func, ast.Name)
                and (
                    (func.id == "sum" and len(node.args) >= 1)
                    or (func.id in ("min", "max") and len(node.args) == 1)
                )
                and not _is_small_constant_membership_container(node.args[0])
            ):
                scan_name = func.id
            if scan_name is not None:
                self._emit(
                    code="LOOP_LINEAR_SCAN",
                    severity="warning",
                    node=node,
                    symbol=_node_symbol(node),
                    message=f"Calling {scan_name}() inside a loop scans the container linearly (O(N) per iteration).",
                    explanation=(
                        f"{scan_name}() visits every element of its container. Inside a loop "
                        "that turns an O(N) scan into O(N^2) total work; hoist the call out "
                        "of the loop, maintain a running aggregate/index, or precompute it once."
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
            is_copy_call = (
                (
                    isinstance(func, ast.Attribute)
                    and isinstance(func.value, ast.Name)
                    and func.value.id == "copy"
                    and func.attr in ("copy", "deepcopy")
                )
                or (isinstance(func, ast.Name) and func.id in ("copy", "deepcopy"))
                or (
                    isinstance(func, ast.Attribute)
                    and func.attr == "copy"
                    and not node.args
                    and not node.keywords
                )
                or (
                    isinstance(func, ast.Name)
                    and func.id == "list"
                    and len(node.args) == 1
                    and not node.keywords
                )
            )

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
            hvars = self._effective_hash_vars()
            for op, comparator in zip(node.ops, node.comparators, strict=True):
                if isinstance(op, (ast.In, ast.NotIn)) and not _expr_is_membership_exempt(
                    comparator, hvars
                ):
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

    def _visit_comprehension(
        self,
        node: ast.ListComp | ast.SetComp | ast.DictComp | ast.GeneratorExp,
        elt_nodes: list[ast.expr],
        *,
        allocation_label: str | None,
    ) -> None:
        # Preserve the existing LOOP_ALLOCATION info when a comprehension
        # is allocated inside an enclosing loop.
        if self._loop_depth > 0 and allocation_label is not None:
            title = allocation_label[0].upper() + allocation_label[1:]
            self._emit(
                code="LOOP_ALLOCATION",
                severity="info",
                node=node,
                symbol=allocation_label,
                message=f"{title} allocated inside a loop.",
                explanation=(
                    "Allocating new containers inside a loop increases allocation pressure and may add O(N) work."
                ),
            )
        generators = node.generators
        if not generators:
            self._loop_depth += 1
            try:
                for elt in elt_nodes:
                    self.visit(elt)
            finally:
                self._loop_depth -= 1
            return
        # The first generator's iterable is evaluated once in the enclosing
        # scope; everything after it (ifs, later iterables, elt/key/value)
        # runs per iteration, so visit those at loop depth > 0. This makes
        # membership in a comp ``if``, slices/sorts in the elt, nested
        # generators, etc. report exactly as the same code in a for-loop.
        self.visit(generators[0].iter)
        self._loop_depth += 1
        try:
            self.visit(generators[0].target)
            for cond in generators[0].ifs:
                self.visit(cond)
            for gen in generators[1:]:
                self.visit(gen.iter)
                self.visit(gen.target)
                for cond in gen.ifs:
                    self.visit(cond)
            for elt in elt_nodes:
                self.visit(elt)
        finally:
            self._loop_depth -= 1

    def visit_ListComp(self, node: ast.ListComp) -> None:
        self._visit_comprehension(
            node, [node.elt], allocation_label="list comprehension"
        )

    def visit_SetComp(self, node: ast.SetComp) -> None:
        self._visit_comprehension(
            node, [node.elt], allocation_label="set comprehension"
        )

    def visit_DictComp(self, node: ast.DictComp) -> None:
        self._visit_comprehension(
            node,
            [node.key, node.value],
            allocation_label="dict comprehension",
        )

    def visit_GeneratorExp(self, node: ast.GeneratorExp) -> None:
        self._visit_comprehension(node, [node.elt], allocation_label=None)

    def visit_BinOp(self, node: ast.BinOp) -> None:
        if (
            self._loop_depth > 0
            and isinstance(node.op, ast.Mult)
            and (isinstance(node.left, ast.List) or isinstance(node.right, ast.List))
        ):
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


def analyze_ast_source(
    source: str,
    filename: str = "<solution>",
) -> list[DiagnosticWarning]:
    """Run static AST heuristic diagnostics on Python solution source text."""
    try:
        tree = ast.parse(source, filename=filename)
    except SyntaxError as exc:
        raise SolutionDiscoveryError(
            f"Syntax error while parsing {filename}: {exc}"
        ) from exc

    analyzer = _ScopeAnalyzer()
    analyzer.visit(tree)
    analyzer.warnings.sort(key=lambda w: (w.line, w.col, w.code))
    return analyzer.warnings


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

    return analyze_ast_source(source, filename=str(resolved))
