from __future__ import annotations

import gzip
import json
import os
import random
import sqlite3
import subprocess
import sys
import zipfile
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import build_web_assets  # noqa: E402
from leetbench.discovery import clear_loaded_module_cache, load_config  # noqa: E402


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row) + "\n")


def _load_and_verify_config_py(tmp_dir: Path, name: str, source: str) -> None:
    cfg_path = tmp_dir / f"{name}_config.py"
    cfg_path.write_text(source, encoding="utf-8")
    try:
        loaded = load_config(cfg_path)
        assert loaded.sizes
        assert loaded.strata
        out = loaded.generate_fn(loaded.sizes[0], random.Random(42), loaded.strata[0])
        assert isinstance(out, tuple)
    finally:
        clear_loaded_module_cache()


def test_build_web_assets_offline_and_nonliteral_fallback(tmp_path: Path) -> None:
    # Point --dataset-dir at a synthetic directory containing:
    # 1) trapping-rain-water with > 100 cases (to test MAX_STATIC_CASES_PER_PROBLEM cap)
    # 2) a problem with non-literal assertions (class/design -> 0 literal cases fallback)
    # 3) powx-n with an inf literal mixed with finite cases
    # All other 2,840 Tier-2 problems have no dataset row (tests graceful offline fallback).
    dataset_dir = tmp_path / "dataset"
    trap_asserts = "\n".join(
        f"    assert candidate([0, 1, 0, {i % 5 + 1}]) == {max(0, 1 - 0)}"
        for i in range(135)
    )
    _write_jsonl(
        dataset_dir / "LeetCodeDataset-train.jsonl",
        [
            {
                "task_id": "trapping-rain-water",
                "question_id": 42,
                "starter_code": "class Solution:\n    def trap(self, height: List[int]) -> int:\n        pass\n",
                "entry_point": "Solution().trap",
                "test": f"def check(candidate):\n{trap_asserts}\n",
            },
            {
                "task_id": "add-two-numbers",
                "question_id": 2,
                "starter_code": "class Solution:\n    def addTwoNumbers(self, l1: Optional[ListNode], l2: Optional[ListNode]) -> Optional[ListNode]:\n        pass\n",
                "entry_point": "Solution().addTwoNumbers",
                "test": "def check(candidate):\n    assert candidate(helper_obj(), helper_obj()) == helper_obj()\n",
            },
            {
                "task_id": "powx-n",
                "question_id": 50,
                "starter_code": "class Solution:\n    def myPow(self, x: float, n: int) -> float:\n        pass\n",
                "entry_point": "Solution().myPow",
                "test": (
                    "def check(candidate):\n"
                    "    assert candidate(2.0, 10) == 1024.0\n"
                    "    assert candidate(10.0, 2147483647) == inf\n"
                ),
            },
        ],
    )

    out_dir = tmp_path / "data"
    py_out_dir = tmp_path / "python"

    summary = build_web_assets.build_web_assets(
        out_dir=out_dir,
        py_out_dir=py_out_dir,
        dataset_dir=dataset_dir,
        fetch_dataset=False,
    )

    # 1. Manifest
    manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["schema_version"] == "1.0"
    assert manifest["generated_at"].endswith("Z")
    assert manifest["counts"]["total"] == 2869
    assert manifest["counts"]["tier1"] == 26
    assert manifest["counts"]["tier2"] == 2843
    assert manifest["counts"]["tier2_with_cases"] == 2
    assert manifest["counts"]["tier3_templates"] == 17
    assert manifest["counts"]["examples"] == 4
    assert sum(manifest["tier2_splits"].values()) == 2843
    assert summary["counts"] == manifest["counts"]

    # 2. Tier-1 index & all 26 chunks + load_config verification
    tier1_index = json.loads((out_dir / "tier1" / "index.json").read_text(encoding="utf-8"))
    assert tier1_index["schema_version"] == "1.0"
    assert len(tier1_index["problems"]) == 26
    cfg_tmp = tmp_path / "cfg_check"
    cfg_tmp.mkdir()
    for entry in tier1_index["problems"]:
        chunk_path = out_dir / entry["chunk"]
        assert chunk_path.is_file()
        chunk = json.loads(chunk_path.read_text(encoding="utf-8"))
        assert chunk["tier"] == "curated"
        assert chunk["starter_code"]
        assert chunk["default_sizes"]
        assert chunk["strata"]
        assert isinstance(chunk["official_constraints"], dict)
        assert isinstance(chunk["has_validate"], bool)
        assert isinstance(chunk["has_compare_outputs"], bool)
        _load_and_verify_config_py(cfg_tmp, f"t1_{entry['slug']}", chunk["standalone_config_py"])

    # 3. Tier-3 templates (all 17)
    tpl_index = json.loads((out_dir / "templates" / "index.json").read_text(encoding="utf-8"))
    assert tpl_index["schema_version"] == "1.0"
    assert len(tpl_index["templates"]) == 17
    for tpl in tpl_index["templates"]:
        assert tpl["starter_code"]
        assert tpl["default_sizes"]
        assert tpl["strata"]
        assert tpl["input_type"]
        _load_and_verify_config_py(cfg_tmp, f"t3_{tpl['name']}", tpl["standalone_config_py"])

    # 4. Examples (all 4)
    ex_index = json.loads((out_dir / "examples" / "index.json").read_text(encoding="utf-8"))
    assert ex_index["schema_version"] == "1.0"
    assert len(ex_index["examples"]) == 4
    assert [e["id"] for e in ex_index["examples"]] == [
        "01_linear_vs_binary_search",
        "02_quadratic_vs_linear",
        "03_list_vs_deque_queue",
        "04_multiple_valid_outputs",
    ]
    for ex in ex_index["examples"]:
        assert ex["solution_a_code"]
        assert ex["solution_b_code"]
        assert ex["config_code"]
        _load_and_verify_config_py(cfg_tmp, f"ex_{ex['id']}", ex["config_code"])

    # 5. Tier-2 lazy index (metadata-only, compact)
    tier2_index_raw = (out_dir / "tier2" / "index.json").read_bytes()
    assert len(gzip.compress(tier2_index_raw)) < 500_000
    tier2_index = json.loads(tier2_index_raw.decode("utf-8"))
    assert tier2_index["schema_version"] == "1.0"
    assert len(tier2_index["problems"]) == 2843

    forbidden_index_keys = {
        "test_code",
        "cases",
        "starter_code",
        "schema",
        "standalone_config_py",
        "problem_description",
        "query",
        "response",
        "completion",
    }
    by_slug = {p["slug"]: p for p in tier2_index["problems"]}
    for p in tier2_index["problems"]:
        assert forbidden_index_keys.isdisjoint(p.keys())
        assert p["tier"] == "dataset"
        assert p["chunk"].startswith("tier2/problems/")

    # 6. Per-problem Tier-2 chunks:
    # (a) Case cap at 100
    trap_chunk = json.loads((out_dir / by_slug["trapping-rain-water"]["chunk"]).read_text(encoding="utf-8"))
    assert trap_chunk["supported"] is True
    assert trap_chunk["has_cases"] is True
    assert trap_chunk["total_case_count"] == 135
    assert len(trap_chunk["cases"]) == 100
    _load_and_verify_config_py(cfg_tmp, "t2_trap", trap_chunk["standalone_config_py"])

    # (b) Non-literal assertion fallback -> cases=[], has_cases=False, valid schema + config
    add_chunk = json.loads((out_dir / by_slug["add-two-numbers"]["chunk"]).read_text(encoding="utf-8"))
    assert add_chunk["supported"] is True
    assert add_chunk["has_cases"] is False
    assert add_chunk["cases"] == []
    assert add_chunk["schema"] is not None
    _load_and_verify_config_py(cfg_tmp, "t2_add", add_chunk["standalone_config_py"])

    # (c) Inf case filtered cleanly, finite case retained
    pow_chunk = json.loads((out_dir / by_slug["powx-n"]["chunk"]).read_text(encoding="utf-8"))
    assert pow_chunk["has_cases"] is True
    assert pow_chunk["total_case_count"] == 1
    assert pow_chunk["cases"] == [{"args": [2.0, 10], "expected": 1024.0, "compare_kind": "eq"}]
    _load_and_verify_config_py(cfg_tmp, "t2_pow", pow_chunk["standalone_config_py"])

    # (d) Missing split / offline fallback (e.g. a test-split problem with no row)
    missing_chunk_meta = next(p for p in tier2_index["problems"] if p["split"] == "test" and p["supported"])
    missing_chunk = json.loads((out_dir / missing_chunk_meta["chunk"]).read_text(encoding="utf-8"))
    assert missing_chunk["supported"] is True
    assert missing_chunk["has_cases"] is False
    assert missing_chunk["cases"] == []
    assert missing_chunk["schema"] is not None
    assert missing_chunk["starter_code"]
    _load_and_verify_config_py(cfg_tmp, "t2_offline", missing_chunk["standalone_config_py"])

    # (e) Unsupported parameter type problem
    assert by_slug["merge-k-sorted-lists"]["supported"] is False
    unsup_chunk = json.loads((out_dir / by_slug["merge-k-sorted-lists"]["chunk"]).read_text(encoding="utf-8"))
    assert unsup_chunk["supported"] is False
    assert unsup_chunk["unsupported_reason"]
    assert unsup_chunk["has_cases"] is False
    assert unsup_chunk["cases"] == []
    assert unsup_chunk["schema"] is None
    assert unsup_chunk["standalone_config_py"] is None

    # 7. leetbench_web.zip contents & isolated execution
    zip_path = py_out_dir / "leetbench_web.zip"
    assert zip_path.is_file()
    with zipfile.ZipFile(zip_path, "r") as zf:
        names = set(zf.namelist())
    assert "leetbench/__init__.py" in names
    assert "leetbench/browser_runner.py" in names
    assert "leetbench/bench_core.py" in names
    assert "leetbench/stats.py" in names
    assert "leetbench/datasets/spec.py" in names
    assert "leetbench/problems/p0001_two_sum.py" in names
    assert "leetbench/cli.py" not in names
    assert "leetbench/runner.py" not in names
    assert "leetbench/_worker.py" not in names
    assert "leetbench/datasets/cache.py" not in names
    assert "leetbench/datasets/_dataset_catalog.json.gz" not in names

    unpack_dir = tmp_path / "unpacked_py"
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(unpack_dir)

    isolated_script = f"""
import json
import sys

for blocked in ("sqlite3", "subprocess", "urllib.request"):
    sys.modules[blocked] = None

sys.path = [{str(unpack_dir)!r}] + [p for p in sys.path if "cp-bench" not in p]

from leetbench import browser_runner

# Tier-1 run
res_t1 = json.loads(browser_runner.run_browser_benchmark(json.dumps({{
    "id": "zip-t1",
    "type": "run",
    "source": {{"kind": "tier1", "slug": "two-sum"}},
    "solutionACode": '''
class Solution:
    def twoSum(self, nums, target):
        seen = {{}}
        for i, x in enumerate(nums):
            if target - x in seen:
                return [seen[target - x], i]
            seen[x] = i
        return []
''',
    "options": {{"sizes": [20, 60], "strata": ["random"], "samples": 3, "warmup": 1, "profile": False}},
}})))
assert res_t1["kind"] == "result", res_t1

# Tier-2 chunk run
chunk_data = json.loads(open({str(out_dir / by_slug['trapping-rain-water']['chunk'])!r}).read())
res_t2 = json.loads(browser_runner.run_browser_benchmark(json.dumps({{
    "id": "zip-t2",
    "type": "run",
    "source": {{"kind": "tier2", "chunk": chunk_data}},
    "solutionACode": '''
class Solution:
    def trap(self, height):
        if not height:
            return 0
        l, r = 0, len(height) - 1
        lm, rm = height[l], height[r]
        ans = 0
        while l < r:
            if lm < rm:
                l += 1
                lm = max(lm, height[l])
                ans += lm - height[l]
            else:
                r -= 1
                rm = max(rm, height[r])
                ans += rm - height[r]
        return ans
''',
    "options": {{"sizes": [10, 20], "strata": ["random"], "samples": 3, "warmup": 1, "profile": False}},
}})))
assert res_t2["kind"] == "result", res_t2
assert res_t2["report"]["cases_validated"] == 100

# Custom config from Tier-2 standalone_config_py
res_custom = json.loads(browser_runner.run_browser_benchmark(json.dumps({{
    "id": "zip-custom",
    "type": "run",
    "source": {{"kind": "custom", "configCode": chunk_data["standalone_config_py"]}},
    "solutionACode": '''
class Solution:
    def trap(self, height):
        return 0
''',
    "options": {{"sizes": [10, 20], "strata": ["random"], "samples": 3, "warmup": 1, "profile": False}},
}})))
assert res_custom["kind"] == "result", res_custom
"""
    env = dict(os.environ)
    env.pop("PYTHONPATH", None)
    proc = subprocess.run(
        [sys.executable, "-c", isolated_script],
        cwd=str(tmp_path),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"


def test_build_web_assets_cli_and_fetch_dataset(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Verify --fetch-dataset triggers sync_dataset_cache(splits=("train", "test"))
    # and reads from the cache DB path, without making network calls.
    db_path = tmp_path / "cache.sqlite"
    called_splits: list[tuple[str, ...]] = []

    def _fake_sync(*, splits: tuple[str, ...] = ("train", "test"), **_kw: Any) -> dict[str, int]:
        called_splits.append(tuple(splits))
        conn = sqlite3.connect(str(db_path))
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS problems (
                slug TEXT PRIMARY KEY,
                question_id INTEGER NOT NULL,
                split TEXT NOT NULL,
                starter_code TEXT NOT NULL,
                entry_point TEXT NOT NULL,
                test_code TEXT NOT NULL,
                inferred_schema_json TEXT
            )
            """
        )
        conn.execute(
            """
            INSERT OR REPLACE INTO problems (
                slug, question_id, split, starter_code, entry_point, test_code
            ) VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                "trapping-rain-water",
                42,
                "train",
                "class Solution:\n    def trap(self, height: List[int]) -> int:\n        pass\n",
                "Solution().trap",
                "def check(candidate):\n    assert candidate([0,1,0,2,1,0,1,3,2,1,2,1]) == 6\n",
            ),
        )
        conn.commit()
        conn.close()
        return {"train": 1, "test": 0}

    monkeypatch.delenv("LEETBENCH_DATASET_DIR", raising=False)
    monkeypatch.setattr(build_web_assets, "sync_dataset_cache", _fake_sync)
    monkeypatch.setattr(build_web_assets, "get_cache_db_path", lambda: db_path)

    out_dir = tmp_path / "out"
    py_out_dir = tmp_path / "py"
    rc = build_web_assets.main(
        ["--out", str(out_dir), "--py-out", str(py_out_dir), "--fetch-dataset"]
    )
    assert rc == 0
    assert called_splits == [("train", "test")]
    manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["counts"]["tier2_with_cases"] == 1
