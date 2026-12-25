from __future__ import annotations

import dataclasses
import importlib
import importlib.metadata
import re
from typing import Final
from urllib.parse import urlparse

from leetbench.models import ConfigValidationError
from leetbench.problems.spec import (
    ProblemMeta,
    ProblemNotFoundError,
    ProblemSpec,
    _select_unordered_comparator,
)

_ALLOWED_HOSTS: Final[frozenset[str]] = frozenset(
    {"leetcode.com", "www.leetcode.com", "leetcode.cn", "www.leetcode.cn"}
)
_SCHEMELESS_PREFIXES: Final[tuple[str, ...]] = (
    "leetcode.com/",
    "www.leetcode.com/",
    "leetcode.cn/",
    "www.leetcode.cn/",
)
_PROBLEMS_PATH_RE: Final[re.Pattern[str]] = re.compile(
    r"^/problems/([a-z0-9-]+)(?:/.*)?$"
)
_ID_REF_RE: Final[re.Pattern[str]] = re.compile(
    r"^(?:#|lc-?)?0*([1-9][0-9]*)$", re.IGNORECASE
)

_META_ENTRIES: Final[tuple[ProblemMeta, ...]] = (
    ProblemMeta(
        id=1,
        slug="two-sum",
        title="Two Sum",
        difficulty="Easy",
        kind="hash-table",
        tags=("array", "hash-table"),
        lists=("blind-75", "neetcode-150", "grind-75", "top-interview-150"),
        aliases=("two_sum", "twoSum"),
        module_path="leetbench.problems.p0001_two_sum",
        method="twoSum",
        min_n=2,
        official_max_n=10_000,
    ),
    ProblemMeta(
        id=15,
        slug="3sum",
        title="3Sum",
        difficulty="Medium",
        kind="two-pointers",
        tags=("array", "two-pointers", "sorting"),
        lists=("blind-75", "neetcode-150", "grind-75", "top-interview-150"),
        aliases=("three-sum", "three_sum", "threeSum"),
        module_path="leetbench.problems.p0015_three_sum",
        method="threeSum",
        min_n=3,
        official_max_n=3000,
    ),
    ProblemMeta(
        id=20,
        slug="valid-parentheses",
        title="Valid Parentheses",
        difficulty="Easy",
        kind="stack",
        tags=("string", "stack"),
        lists=("blind-75", "neetcode-150", "grind-75", "top-interview-150"),
        aliases=("valid_parentheses", "isValid"),
        module_path="leetbench.problems.p0020_valid_parentheses",
        method="isValid",
        min_n=1,
        official_max_n=10_000,
    ),
    ProblemMeta(
        id=21,
        slug="merge-two-sorted-lists",
        title="Merge Two Sorted Lists",
        difficulty="Easy",
        kind="linked-list",
        tags=("linked-list", "recursion"),
        lists=("blind-75", "neetcode-150", "grind-75", "top-interview-150"),
        aliases=("merge_two_sorted_lists", "mergeTwoLists"),
        module_path="leetbench.problems.p0021_merge_two_sorted_lists",
        method="mergeTwoLists",
        min_n=1,
        official_max_n=100,
    ),
    ProblemMeta(
        id=26,
        slug="remove-duplicates-from-sorted-array",
        title="Remove Duplicates from Sorted Array",
        difficulty="Easy",
        kind="two-pointers",
        tags=("array", "two-pointers"),
        lists=("top-interview-150",),
        aliases=("remove_duplicates", "removeDuplicates"),
        module_path="leetbench.problems.p0026_remove_duplicates",
        method="removeDuplicates",
        min_n=1,
        official_max_n=30_000,
    ),
    ProblemMeta(
        id=33,
        slug="search-in-rotated-sorted-array",
        title="Search in Rotated Sorted Array",
        difficulty="Medium",
        kind="binary-search",
        tags=("array", "binary-search"),
        lists=("blind-75", "neetcode-150", "grind-75", "top-interview-150"),
        aliases=("search_rotated", "search-rotated"),
        module_path="leetbench.problems.p0033_search_rotated",
        method="search",
        min_n=1,
        official_max_n=5000,
    ),
    ProblemMeta(
        id=49,
        slug="group-anagrams",
        title="Group Anagrams",
        difficulty="Medium",
        kind="hash-table",
        tags=("array", "hash-table", "string", "sorting"),
        lists=("blind-75", "neetcode-150", "grind-75", "top-interview-150"),
        aliases=("group_anagrams", "groupAnagrams"),
        module_path="leetbench.problems.p0049_group_anagrams",
        method="groupAnagrams",
        min_n=1,
        official_max_n=10_000,
    ),
    ProblemMeta(
        id=53,
        slug="maximum-subarray",
        title="Maximum Subarray",
        difficulty="Medium",
        kind="dynamic-programming",
        tags=("array", "divide-and-conquer", "dynamic-programming"),
        lists=("blind-75", "neetcode-150", "grind-75", "top-interview-150"),
        aliases=("maximum_subarray", "maxSubArray"),
        module_path="leetbench.problems.p0053_maximum_subarray",
        method="maxSubArray",
        min_n=1,
        official_max_n=100_000,
    ),
    ProblemMeta(
        id=56,
        slug="merge-intervals",
        title="Merge Intervals",
        difficulty="Medium",
        kind="intervals",
        tags=("array", "sorting", "intervals"),
        lists=("blind-75", "neetcode-150", "grind-75", "top-interview-150"),
        aliases=("merge_intervals",),
        module_path="leetbench.problems.p0056_merge_intervals",
        method="merge",
        min_n=1,
        official_max_n=10_000,
    ),
    ProblemMeta(
        id=98,
        slug="validate-binary-search-tree",
        title="Validate Binary Search Tree",
        difficulty="Medium",
        kind="tree",
        tags=("tree", "depth-first-search", "binary-search-tree", "binary-tree"),
        lists=("blind-75", "neetcode-150", "grind-75", "top-interview-150"),
        aliases=("validate_bst", "isValidBST"),
        module_path="leetbench.problems.p0098_validate_bst",
        method="isValidBST",
        min_n=1,
        official_max_n=10_000,
    ),
    ProblemMeta(
        id=104,
        slug="maximum-depth-of-binary-tree",
        title="Maximum Depth of Binary Tree",
        difficulty="Easy",
        kind="tree",
        tags=("tree", "depth-first-search", "breadth-first-search", "binary-tree"),
        lists=("blind-75", "neetcode-150", "grind-75", "top-interview-150"),
        aliases=("max_depth", "maxDepth"),
        module_path="leetbench.problems.p0104_max_depth",
        method="maxDepth",
        min_n=1,
        official_max_n=10_000,
    ),
    ProblemMeta(
        id=121,
        slug="best-time-to-buy-and-sell-stock",
        title="Best Time to Buy and Sell Stock",
        difficulty="Easy",
        kind="sliding-window",
        tags=("array", "dynamic-programming", "greedy"),
        lists=("blind-75", "neetcode-150", "grind-75", "top-interview-150"),
        aliases=("buy_sell_stock", "maxProfit"),
        module_path="leetbench.problems.p0121_buy_sell_stock",
        method="maxProfit",
        min_n=1,
        official_max_n=100_000,
    ),
    ProblemMeta(
        id=141,
        slug="linked-list-cycle",
        title="Linked List Cycle",
        difficulty="Easy",
        kind="linked-list",
        tags=("hash-table", "linked-list", "two-pointers"),
        lists=("blind-75", "neetcode-150", "grind-75", "top-interview-150"),
        aliases=("linked_list_cycle", "hasCycle"),
        module_path="leetbench.problems.p0141_linked_list_cycle",
        method="hasCycle",
        min_n=1,
        official_max_n=10_000,
    ),
    ProblemMeta(
        id=198,
        slug="house-robber",
        title="House Robber",
        difficulty="Medium",
        kind="dynamic-programming",
        tags=("array", "dynamic-programming"),
        lists=("blind-75", "neetcode-150", "grind-75", "top-interview-150"),
        aliases=("house_robber", "rob"),
        module_path="leetbench.problems.p0198_house_robber",
        method="rob",
        min_n=1,
        official_max_n=100,
    ),
    ProblemMeta(
        id=200,
        slug="number-of-islands",
        title="Number of Islands",
        difficulty="Medium",
        kind="grid",
        tags=(
            "array",
            "depth-first-search",
            "breadth-first-search",
            "union-find",
            "matrix",
        ),
        lists=("blind-75", "neetcode-150", "grind-75", "top-interview-150"),
        aliases=("number_of_islands", "numIslands"),
        module_path="leetbench.problems.p0200_number_of_islands",
        method="numIslands",
        min_n=1,
        official_max_n=90_000,
    ),
    ProblemMeta(
        id=206,
        slug="reverse-linked-list",
        title="Reverse Linked List",
        difficulty="Easy",
        kind="linked-list",
        tags=("linked-list", "recursion"),
        lists=("blind-75", "neetcode-150", "grind-75"),
        aliases=("reverse_linked_list", "reverseList"),
        module_path="leetbench.problems.p0206_reverse_linked_list",
        method="reverseList",
        min_n=1,
        official_max_n=5000,
    ),
    ProblemMeta(
        id=207,
        slug="course-schedule",
        title="Course Schedule",
        difficulty="Medium",
        kind="graph",
        tags=("depth-first-search", "breadth-first-search", "graph", "topological-sort"),
        lists=("blind-75", "neetcode-150", "grind-75", "top-interview-150"),
        aliases=("course_schedule", "canFinish"),
        module_path="leetbench.problems.p0207_course_schedule",
        method="canFinish",
        min_n=1,
        official_max_n=2000,
    ),
    ProblemMeta(
        id=210,
        slug="course-schedule-ii",
        title="Course Schedule II",
        difficulty="Medium",
        kind="graph",
        tags=("depth-first-search", "breadth-first-search", "graph", "topological-sort"),
        lists=("neetcode-150", "top-interview-150"),
        aliases=("course_schedule_ii", "findOrder"),
        module_path="leetbench.problems.p0210_course_schedule_ii",
        method="findOrder",
        min_n=1,
        official_max_n=2000,
    ),
    ProblemMeta(
        id=215,
        slug="kth-largest-element-in-an-array",
        title="Kth Largest Element in an Array",
        difficulty="Medium",
        kind="heap",
        tags=("array", "divide-and-conquer", "sorting", "heap", "quickselect"),
        lists=("neetcode-150", "top-interview-150"),
        aliases=("kth_largest", "findKthLargest"),
        module_path="leetbench.problems.p0215_kth_largest",
        method="findKthLargest",
        min_n=1,
        official_max_n=100_000,
    ),
    ProblemMeta(
        id=217,
        slug="contains-duplicate",
        title="Contains Duplicate",
        difficulty="Easy",
        kind="hash-table",
        tags=("array", "hash-table", "sorting"),
        lists=("blind-75", "neetcode-150", "grind-75"),
        aliases=("contains_duplicate", "containsDuplicate"),
        module_path="leetbench.problems.p0217_contains_duplicate",
        method="containsDuplicate",
        min_n=1,
        official_max_n=100_000,
    ),
    ProblemMeta(
        id=238,
        slug="product-of-array-except-self",
        title="Product of Array Except Self",
        difficulty="Medium",
        kind="array",
        tags=("array", "prefix-sum"),
        lists=("blind-75", "neetcode-150", "grind-75", "top-interview-150"),
        aliases=("product_except_self", "productExceptSelf"),
        module_path="leetbench.problems.p0238_product_except_self",
        method="productExceptSelf",
        min_n=2,
        official_max_n=100_000,
    ),
    ProblemMeta(
        id=283,
        slug="move-zeroes",
        title="Move Zeroes",
        difficulty="Easy",
        kind="two-pointers",
        tags=("array", "two-pointers"),
        lists=("top-interview-150",),
        aliases=("move_zeroes", "moveZeroes"),
        module_path="leetbench.problems.p0283_move_zeroes",
        method="moveZeroes",
        min_n=1,
        official_max_n=10_000,
    ),
    ProblemMeta(
        id=300,
        slug="longest-increasing-subsequence",
        title="Longest Increasing Subsequence",
        difficulty="Medium",
        kind="dynamic-programming",
        tags=("array", "binary-search", "dynamic-programming"),
        lists=("blind-75", "neetcode-150", "grind-75", "top-interview-150"),
        aliases=("lis", "lengthOfLIS"),
        module_path="leetbench.problems.p0300_lis",
        method="lengthOfLIS",
        min_n=1,
        official_max_n=2500,
    ),
    ProblemMeta(
        id=704,
        slug="binary-search",
        title="Binary Search",
        difficulty="Easy",
        kind="binary-search",
        tags=("array", "binary-search"),
        lists=("neetcode-150", "grind-75"),
        aliases=("binary_search",),
        module_path="leetbench.problems.p0704_binary_search",
        method="search",
        min_n=1,
        official_max_n=10_000,
    ),
    ProblemMeta(
        id=739,
        slug="daily-temperatures",
        title="Daily Temperatures",
        difficulty="Medium",
        kind="stack",
        tags=("array", "stack", "monotonic-stack"),
        lists=("neetcode-150", "grind-75"),
        aliases=("daily_temperatures", "dailyTemperatures"),
        module_path="leetbench.problems.p0739_daily_temperatures",
        method="dailyTemperatures",
        min_n=1,
        official_max_n=100_000,
    ),
    ProblemMeta(
        id=784,
        slug="letter-case-permutation",
        title="Letter Case Permutation",
        difficulty="Medium",
        kind="backtracking",
        tags=("string", "backtracking", "bit-manipulation"),
        lists=(),
        aliases=("letter_case_permutation", "letterCasePermutation"),
        module_path="leetbench.problems.p0784_letter_case_permutation",
        method="letterCasePermutation",
        min_n=1,
        official_max_n=12,
    ),
)

_INDEX: Final[dict[str, ProblemMeta]] = {m.slug: m for m in _META_ENTRIES}
_BY_ID: Final[dict[int, ProblemMeta]] = {m.id: m for m in _META_ENTRIES}


def _normalize_alias_key(raw: str) -> str:
    return re.sub(r"[\s_]+", "-", raw.strip().lower())


def _build_alias_map() -> dict[str, str]:
    mapping: dict[str, str] = {}
    for meta in _META_ENTRIES:
        candidates = [
            meta.slug,
            meta.slug.replace("-", "_"),
            meta.slug.replace("-", ""),
            f"{meta.id}-{meta.slug}",
            f"{meta.id:04d}-{meta.slug}",
            meta.title,
            *meta.aliases,
        ]
        for cand in candidates:
            lowered = cand.strip().lower()
            normalized = _normalize_alias_key(cand)
            compact = normalized.replace("-", "")
            for key in (lowered, normalized, compact):
                if key:
                    mapping.setdefault(key, meta.slug)
    return mapping


_ALIAS_MAP: Final[dict[str, str]] = _build_alias_map()
_LOADED_CACHE: dict[str, ProblemSpec] = {}
_EP_CACHE: dict[str, ProblemSpec] = {}
_DATASET_CACHE: (
    tuple[
        dict[str, ProblemMeta],
        dict[int, ProblemMeta],
        dict[str, str],
        tuple[ProblemMeta, ...],
    ]
    | None
) = None
_DATASET_SPEC_CACHE: dict[tuple[str, int, str, bool], ProblemSpec] = {}


def _ensure_dataset_catalog() -> tuple[
    dict[str, ProblemMeta],
    dict[int, ProblemMeta],
    dict[str, str],
    tuple[ProblemMeta, ...],
]:
    global _DATASET_CACHE
    if _DATASET_CACHE is not None:
        return _DATASET_CACHE

    from leetbench.datasets import DATASET_REPO, load_dataset_catalog

    raw_catalog = load_dataset_catalog()
    method_counts: dict[str, int] = {}

    def _bump_method(raw_method: str) -> None:
        m = raw_method.strip()
        if not m:
            return
        for key in (m.lower(), _normalize_alias_key(m), _normalize_alias_key(m).replace("-", "")):
            if key:
                method_counts[key] = method_counts.get(key, 0) + 1

    for curated_meta in _META_ENTRIES:
        _bump_method(curated_meta.method)

    seen_pre_ids: set[int] = set()
    seen_pre_slugs: set[str] = set()
    for entry in raw_catalog:
        pid = int(entry["id"])
        slug = str(entry["slug"])
        if pid in _BY_ID or slug in _INDEX or pid in seen_pre_ids or slug in seen_pre_slugs:
            continue
        seen_pre_ids.add(pid)
        seen_pre_slugs.add(slug)
        _bump_method(str(entry.get("method") or "solve"))

    def _is_ambiguous_method(raw_method: str) -> bool:
        m = raw_method.strip()
        if not m:
            return True
        return any(
            method_counts.get(key, 0) > 1
            for key in (m.lower(), _normalize_alias_key(m), _normalize_alias_key(m).replace("-", ""))
            if key
        )

    by_slug: dict[str, ProblemMeta] = {}
    by_id: dict[int, ProblemMeta] = {}
    alias_map: dict[str, str] = {}
    metas: list[ProblemMeta] = []

    for entry in raw_catalog:
        pid = int(entry["id"])
        slug = str(entry["slug"])
        if pid in _BY_ID or slug in _INDEX or pid in by_id or slug in by_slug:
            continue
        method = str(entry.get("method") or "solve")
        alias_candidates = [slug.replace("-", "_")]
        if not _is_ambiguous_method(method):
            alias_candidates.append(method)
        aliases = tuple(
            dict.fromkeys(
                cand
                for cand in alias_candidates
                if cand and cand != slug
            )
        )
        meta = ProblemMeta(
            id=pid,
            slug=slug,
            title=str(entry.get("title") or slug),
            difficulty=str(entry.get("difficulty") or "Medium"),
            kind=str(entry.get("kind") or "dataset"),
            tags=tuple(str(t) for t in entry.get("tags", ())),
            lists=(),
            aliases=aliases,
            module_path=None,
            method=method,
            min_n=1,
            official_max_n=None,
            tier="dataset",
            source=DATASET_REPO,
            split=str(entry["split"]) if entry.get("split") else None,
            case_count=(
                int(entry["case_count"])
                if entry.get("case_count") is not None
                else None
            ),
            param_names=tuple(str(x) for x in entry.get("param_names", ())),
            param_types=tuple(str(x) for x in entry.get("param_types", ())),
            return_type=str(entry.get("return_type") or "Any"),
            prelude=tuple(str(x) for x in entry.get("prelude", ())),
        )
        by_slug[slug] = meta
        by_id[pid] = meta
        metas.append(meta)

    for meta in metas:
        primary_cands = (
            meta.slug,
            meta.slug.replace("-", "_"),
            meta.slug.replace("-", ""),
            f"{meta.id}-{meta.slug}",
            f"{meta.id:04d}-{meta.slug}",
            meta.title,
        )
        for cand in primary_cands:
            lowered = cand.strip().lower()
            normalized = _normalize_alias_key(cand)
            compact = normalized.replace("-", "")
            for key in (lowered, normalized, compact):
                if key:
                    alias_map.setdefault(key, meta.slug)

    for meta in metas:
        for cand in meta.aliases:
            lowered = cand.strip().lower()
            normalized = _normalize_alias_key(cand)
            compact = normalized.replace("-", "")
            for key in (lowered, normalized, compact):
                if key:
                    alias_map.setdefault(key, meta.slug)

    _DATASET_CACHE = (by_slug, by_id, alias_map, tuple(metas))
    return _DATASET_CACHE


def parse_leetcode_url(url: str) -> str | None:
    """Locally parse a LeetCode problem URL and return its lowercase slug or None."""
    if not isinstance(url, str):
        return None
    raw = url.strip()
    if not raw:
        return None
    lowered = raw.lower()
    if lowered.startswith(_SCHEMELESS_PREFIXES):
        raw = f"https://{raw}"
    try:
        parsed = urlparse(raw)
    except ValueError:
        return None
    if parsed.scheme.lower() not in ("http", "https"):
        return None
    if parsed.netloc.lower() not in _ALLOWED_HOSTS:
        return None
    match = _PROBLEMS_PATH_RE.match(parsed.path.lower())
    if match is None:
        return None
    return match.group(1)


def resolve_problem_ref(ref: str | int) -> ProblemMeta:
    """Resolve an ID, slug, alias, or URL checking Tier-1 then Tier-2."""
    if isinstance(ref, bool):
        raise ProblemNotFoundError(f"Invalid problem reference: {ref!r}")
    if isinstance(ref, int):
        meta = _BY_ID.get(ref)
        if meta is not None:
            return meta
        _, ds_by_id, _, _ = _ensure_dataset_catalog()
        meta = ds_by_id.get(ref)
        if meta is not None:
            return meta
        raise ProblemNotFoundError(f"Unknown problem ID: {ref}")
    if not isinstance(ref, str):
        raise ProblemNotFoundError(f"Invalid problem reference: {ref!r}")

    raw = ref.strip()
    if not raw:
        raise ProblemNotFoundError("Problem reference must not be empty")

    lowered = raw.lower()
    if "://" in raw or lowered.startswith(_SCHEMELESS_PREFIXES):
        slug = parse_leetcode_url(raw)
        if slug is not None:
            if slug in _INDEX:
                return _INDEX[slug]
            ds_index, _, _, _ = _ensure_dataset_catalog()
            if slug in ds_index:
                return ds_index[slug]
        raise ProblemNotFoundError(f"Unknown or unsupported LeetCode URL: {ref!r}")

    id_match = _ID_REF_RE.match(raw)
    if id_match is not None:
        pid = int(id_match.group(1))
        meta = _BY_ID.get(pid)
        if meta is not None:
            return meta
        _, ds_by_id, _, _ = _ensure_dataset_catalog()
        meta = ds_by_id.get(pid)
        if meta is not None:
            return meta
        raise ProblemNotFoundError(f"Unknown problem ID: {ref!r}")

    norm = _normalize_alias_key(raw)
    keys = (lowered, norm, norm.replace("-", ""))
    for key in keys:
        slug = _ALIAS_MAP.get(key)
        if slug is not None:
            return _INDEX[slug]

    ds_index, _, ds_aliases, _ = _ensure_dataset_catalog()
    for key in keys:
        slug = ds_aliases.get(key)
        if slug is not None:
            return ds_index[slug]

    raise ProblemNotFoundError(f"Unknown problem reference: {ref!r}")


def list_problems(
    *,
    tag: str | None = None,
    list_name: str | None = None,
    kind: str | None = None,
    tier: str | None = None,
    difficulty: str | None = None,
    search: str | None = None,
) -> list[ProblemMeta]:
    """List problem metadata filtered case-insensitively without loading modules."""
    tier_norm = tier.strip().lower() if isinstance(tier, str) and tier.strip() else "all"
    if tier_norm not in ("all", "curated", "dataset"):
        raise ConfigValidationError(
            f"Invalid tier {tier!r}; expected 'all', 'curated', or 'dataset'"
        )

    tag_norm = tag.strip().lower() if isinstance(tag, str) and tag.strip() else None
    list_norm = (
        list_name.strip().lower()
        if isinstance(list_name, str) and list_name.strip()
        else None
    )
    kind_norm = kind.strip().lower() if isinstance(kind, str) and kind.strip() else None
    diff_norm = (
        difficulty.strip().lower()
        if isinstance(difficulty, str) and difficulty.strip()
        else None
    )
    search_norm = (
        search.strip().lower() if isinstance(search, str) and search.strip() else None
    )

    pool: list[ProblemMeta] = []
    if tier_norm in ("all", "curated"):
        pool.extend(_INDEX.values())
    if tier_norm in ("all", "dataset"):
        _, _, _, ds_metas = _ensure_dataset_catalog()
        pool.extend(ds_metas)

    results: list[ProblemMeta] = []
    for meta in pool:
        if tag_norm is not None and tag_norm not in (t.lower() for t in meta.tags):
            continue
        if list_norm is not None and list_norm not in (l.lower() for l in meta.lists):
            continue
        if kind_norm is not None and meta.kind.lower() != kind_norm:
            continue
        if diff_norm is not None and meta.difficulty.lower() != diff_norm:
            continue
        if search_norm is not None:
            matched = (
                search_norm == str(meta.id)
                or search_norm in meta.slug.lower()
                or search_norm in meta.title.lower()
                or search_norm in meta.method.lower()
                or any(search_norm in a.lower() for a in meta.aliases)
            )
            if not matched:
                continue
        results.append(meta)

    results.sort(key=lambda m: m.id)
    return results


def _entry_point_lookup_keys(ref: str | int) -> set[str]:
    if isinstance(ref, bool):
        return set()
    if isinstance(ref, int):
        return {str(ref)}
    if not isinstance(ref, str):
        return set()
    raw = ref.strip()
    if not raw:
        return set()
    url_slug = parse_leetcode_url(raw)
    base = url_slug if url_slug is not None else raw.lower()
    norm = _normalize_alias_key(base)
    return {
        base,
        norm,
        norm.replace("-", "_"),
    }


def _apply_unordered(spec: ProblemSpec, unordered: bool) -> ProblemSpec:
    if not unordered or spec.unordered:
        return spec
    cmp_fn = spec.compare_outputs
    if cmp_fn is None:
        cmp_fn = _select_unordered_comparator(
            spec.return_type, input_type=spec.input_type, slug=spec.slug
        )
    return dataclasses.replace(spec, unordered=True, compare_outputs=cmp_fn)


def _load_dataset_spec(
    meta: ProblemMeta,
    *,
    fetch_dataset: bool,
    offline: bool,
    include_cases: bool,
    unordered: bool,
) -> ProblemSpec:
    from leetbench.datasets.cache import DATASET_REPO, get_cache_db_path
    from leetbench.datasets.spec import load_dataset_runtime
    from leetbench.generators import DEFAULT_STRATA

    db_path = get_cache_db_path()
    try:
        db_mtime = db_path.stat().st_mtime_ns if db_path.is_file() else 0
    except OSError:
        db_mtime = 0
    cache_key = (str(db_path), db_mtime, meta.slug, bool(include_cases))
    cached = _DATASET_SPEC_CACHE.get(cache_key)
    if cached is not None:
        return _apply_unordered(cached, unordered)

    generator, schema, cases = load_dataset_runtime(
        meta.slug,
        split=meta.split,
        param_names=meta.param_names,
        param_types=meta.param_types,
        fetch_dataset=fetch_dataset,
        offline=offline,
        include_cases=include_cases,
    )
    param_specs = schema.get("param_specs", [])
    norm_types = tuple(
        str(sp.get("type", "")) for sp in param_specs
    ) or meta.param_types
    default_sizes = tuple(int(x) for x in schema.get("default_sizes", (25, 65, 160, 400)))
    min_n = int(schema.get("min_n", meta.min_n))
    input_type = ", ".join(norm_types) if norm_types else "dataset"
    standalone_imports, _ = generator.to_standalone_source()

    spec = ProblemSpec(
        id=meta.id,
        slug=meta.slug,
        title=meta.title,
        difficulty=meta.difficulty,
        kind=meta.kind,
        tags=meta.tags,
        lists=meta.lists,
        aliases=meta.aliases,
        method=meta.method,
        param_names=meta.param_names,
        param_types=norm_types,
        return_type=meta.return_type,
        prelude=meta.prelude,
        input_type=input_type,
        n_meaning="input scale N",
        official_constraints={
            "source": DATASET_REPO,
            "split": meta.split,
            "case_count": meta.case_count,
        },
        min_n=min_n,
        official_max_n=None,
        default_sizes=default_sizes,
        strata=DEFAULT_STRATA,
        generate=generator,
        validate=None,
        compare_outputs=None,
        recursive_prone=False,
        standalone_imports=standalone_imports,
        tier="dataset",
        source=DATASET_REPO,
        dataset_cases=cases,
        unordered=False,
    )
    try:
        new_mtime = db_path.stat().st_mtime_ns if db_path.is_file() else 0
    except OSError:
        new_mtime = 0
    _DATASET_SPEC_CACHE[(str(db_path), new_mtime, meta.slug, bool(include_cases))] = spec
    return _apply_unordered(spec, unordered)


def get_problem(
    ref: str | int,
    *,
    fetch_dataset: bool = True,
    offline: bool = False,
    include_cases: bool = True,
    unordered: bool = False,
) -> ProblemSpec:
    """Lazily load and return ProblemSpec for Tier-1, Tier-2, or plugin."""
    try:
        meta = resolve_problem_ref(ref)
    except ProblemNotFoundError as not_found_exc:
        keys = _entry_point_lookup_keys(ref)
        if not keys:
            raise
        for key in keys:
            cached_ep = _EP_CACHE.get(key)
            if cached_ep is not None:
                return _apply_unordered(cached_ep, unordered)
        eps = importlib.metadata.entry_points(group="leetbench.problems")
        for ep in eps:
            ep_name_norm = ep.name.strip().lower()
            ep_norm_hyphen = _normalize_alias_key(ep_name_norm)
            if ep_name_norm in keys or ep_norm_hyphen in keys:
                loaded = ep.load()
                if not isinstance(loaded, ProblemSpec):
                    raise ConfigValidationError(
                        f"Entry point {ep.name!r} returned "
                        f"{type(loaded).__name__}, expected ProblemSpec"
                    )
                _EP_CACHE[ep_name_norm] = loaded
                _LOADED_CACHE[loaded.slug] = loaded
                return _apply_unordered(loaded, unordered)
        raise not_found_exc

    if meta.tier == "dataset":
        return _load_dataset_spec(
            meta,
            fetch_dataset=fetch_dataset,
            offline=offline,
            include_cases=include_cases,
            unordered=unordered,
        )

    cached = _LOADED_CACHE.get(meta.slug)
    if cached is not None:
        return _apply_unordered(cached, unordered)

    if not meta.module_path:
        raise ConfigValidationError(
            f"Curated problem {meta.slug!r} is missing module_path"
        )
    module = importlib.import_module(meta.module_path)
    spec = getattr(module, "PROBLEM_SPEC", None)
    if not isinstance(spec, ProblemSpec):
        raise ConfigValidationError(
            f"Preset module {meta.module_path!r} did not define PROBLEM_SPEC"
        )
    _LOADED_CACHE[meta.slug] = spec
    return _apply_unordered(spec, unordered)
