from __future__ import annotations

import json
import os
import shutil
import sqlite3
import tempfile
import urllib.request
from pathlib import Path
from typing import Any, Callable, Final, Sequence
from urllib.parse import urlparse

from leetbench.models import ConfigValidationError

DATASET_REPO: Final[str] = "newfacade/LeetCodeDataset"
DATASET_LICENSE: Final[str] = "Apache-2.0"
HF_BASE_URL: Final[str] = (
    "https://huggingface.co/datasets/newfacade/LeetCodeDataset/resolve/main"
)
ALLOWED_DOWNLOAD_HOST: Final[str] = "huggingface.co"
VALID_SPLITS: Final[tuple[str, ...]] = ("train", "test")
_SQLITE_TIMEOUT_S: Final[float] = 30.0
_DOWNLOAD_TIMEOUT_S: Final[int] = 60

_CORRUPT_CACHE_HINT: Final[str] = (
    "Local dataset cache appears corrupted; run 'leetbench problems sync --force' to rebuild."
)


def _validate_split(split: str) -> str:
    if not isinstance(split, str) or split not in VALID_SPLITS:
        raise ConfigValidationError(
            f"Invalid dataset split {split!r}; expected one of {VALID_SPLITS}"
        )
    return split


def _is_allowed_hf_redirect_host(host: str) -> bool:
    h = host.lower().rstrip(".")
    return (
        h == ALLOWED_DOWNLOAD_HOST
        or h.endswith(f".{ALLOWED_DOWNLOAD_HOST}")
        or h == "hf.co"
        or h.endswith(".hf.co")
    )


class _SafeHFRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Allow HTTPS redirects only to HuggingFace CDN / xethub hosts."""

    def redirect_request(
        self,
        req: urllib.request.Request,
        fp: Any,
        code: int,
        msg: str,
        headers: Any,
        newurl: str,
    ) -> urllib.request.Request | None:
        parsed = urlparse(newurl)
        host = (parsed.hostname or "").lower()
        if parsed.scheme.lower() != "https" or not _is_allowed_hf_redirect_host(host):
            raise ConfigValidationError(
                f"Refusing unsafe dataset redirect to {newurl!r}: "
                "only HTTPS redirects to huggingface.co / *.huggingface.co / *.hf.co are permitted."
            )
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _validate_download_url(url: str) -> None:
    """Enforce R3: only HuggingFace dataset URLs are permitted."""
    parsed = urlparse(url)
    host = (parsed.hostname or "").lower()
    if parsed.scheme.lower() != "https" or host != ALLOWED_DOWNLOAD_HOST:
        raise ConfigValidationError(
            f"Refusing non-HuggingFace download URL {url!r}: "
            f"only https://{ALLOWED_DOWNLOAD_HOST}/... is permitted."
        )


def _is_offline_env() -> bool:
    return os.environ.get("LEETBENCH_OFFLINE", "").strip().lower() in (
        "1",
        "true",
        "yes",
    )


def get_cache_dir() -> Path:
    """Resolve the local dataset cache directory safely without failing on missing HOME."""
    env_cache = os.environ.get("LEETBENCH_CACHE_DIR", "").strip()
    if env_cache:
        base = Path(env_cache).expanduser()
    else:
        xdg = os.environ.get("XDG_CACHE_HOME", "").strip()
        if xdg:
            base = Path(xdg).expanduser()
        else:
            try:
                base = Path.home() / ".cache"
            except RuntimeError:
                base = Path(tempfile.gettempdir()) / "leetbench_cache"
    return base / "leetbench" / "datasets" / "newfacade_LeetCodeDataset"


def get_cache_db_path() -> Path:
    """Return the path to the SQLite dataset cache file."""
    return get_cache_dir() / "cache.sqlite"


def _connect(db_path: Path) -> sqlite3.Connection:
    conn = sqlite3.connect(
        str(db_path),
        timeout=_SQLITE_TIMEOUT_S,
        isolation_level=None,
    )
    try:
        conn.execute("PRAGMA journal_mode=WAL")
    except BaseException:
        conn.close()
        raise
    return conn


def _ensure_schema(conn: sqlite3.Connection) -> None:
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
        CREATE TABLE IF NOT EXISTS meta (
            key TEXT PRIMARY KEY,
            value TEXT NOT NULL
        )
        """
    )
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_problems_split ON problems (split)"
    )


def _remove_corrupt_db_files(db_path: Path) -> None:
    for suffix in ("", "-wal", "-shm", "-journal"):
        candidate = Path(f"{db_path}{suffix}")
        candidate.unlink(missing_ok=True)


def is_split_cached(split: str) -> bool:
    """Return True iff the given split has completed atomic ingestion in cache.sqlite."""
    _validate_split(split)
    db_path = get_cache_db_path()
    if not db_path.is_file():
        return False
    conn: sqlite3.Connection | None = None
    try:
        conn = _connect(db_path)
        row = conn.execute(
            "SELECT value FROM meta WHERE key = ?",
            (f"split_ready:{split}",),
        ).fetchone()
        return row is not None and row[0] == "1"
    except sqlite3.OperationalError:
        return False
    except sqlite3.DatabaseError:
        return False
    finally:
        if conn is not None:
            conn.close()


def _resolve_local_split_file(split: str) -> Path | None:
    dataset_dir = os.environ.get("LEETBENCH_DATASET_DIR", "").strip()
    if not dataset_dir:
        return None
    candidate = Path(dataset_dir).expanduser() / f"LeetCodeDataset-{split}.jsonl"
    if candidate.is_file():
        return candidate
    return None


def _ingest_jsonl_into_db(
    db_path: Path,
    jsonl_path: Path,
    *,
    split: str,
    force: bool,
) -> int:
    rows_to_insert: list[tuple[str, int, str, str, str, str]] = []
    try:
        with jsonl_path.open("r", encoding="utf-8") as fh:
            for line_no, line in enumerate(fh, start=1):
                if not line.strip():
                    continue
                try:
                    item = json.loads(line)
                    slug = str(item["task_id"]).strip()
                    qid = int(item["question_id"])
                    starter_code = str(item["starter_code"])
                    entry_point = str(item["entry_point"])
                    test_code = str(item["test"])
                except (
                    ValueError,
                    KeyError,
                    TypeError,
                    AttributeError,
                    OverflowError,
                ) as exc:
                    raise ConfigValidationError(
                        f"Failed to parse dataset JSONL {jsonl_path} "
                        f"at line {line_no}: {exc}"
                    ) from exc
                rows_to_insert.append(
                    (slug, qid, split, starter_code, entry_point, test_code)
                )
    except (OSError, UnicodeDecodeError) as exc:
        raise ConfigValidationError(
            f"Failed to read dataset JSONL {jsonl_path}: {exc}"
        ) from exc

    db_path.parent.mkdir(parents=True, exist_ok=True)
    if force and db_path.is_file():
        probe: sqlite3.Connection | None = None
        try:
            probe = _connect(db_path)
            probe.execute("PRAGMA schema_version").fetchone()
        except sqlite3.DatabaseError:
            if probe is not None:
                probe.close()
                probe = None
            _remove_corrupt_db_files(db_path)
        finally:
            if probe is not None:
                probe.close()

    conn: sqlite3.Connection | None = None
    in_tx = False
    try:
        conn = _connect(db_path)
        conn.execute("PRAGMA busy_timeout = 30000")
        conn.execute("BEGIN IMMEDIATE")
        in_tx = True
        _ensure_schema(conn)
        if force:
            conn.execute("DELETE FROM problems WHERE split = ?", (split,))
            conn.execute("DELETE FROM meta WHERE key = ?", (f"split_ready:{split}",))
        # ON CONFLICT updates only the listed columns, so an existing
        # inferred_schema_json is preserved implicitly (it is absent
        # from both the INSERT column list and the UPDATE SET clause).
        conn.executemany(
            """
            INSERT INTO problems (
                slug, question_id, split, starter_code, entry_point, test_code
            )
            VALUES (?, ?, ?, ?, ?, ?)
            ON CONFLICT(slug) DO UPDATE SET
                question_id = excluded.question_id,
                split = excluded.split,
                starter_code = excluded.starter_code,
                entry_point = excluded.entry_point,
                test_code = excluded.test_code
            """,
            rows_to_insert,
        )
        conn.execute(
            "INSERT OR REPLACE INTO meta (key, value) VALUES (?, '1')",
            (f"split_ready:{split}",),
        )
        conn.execute("COMMIT")
        in_tx = False
    except sqlite3.DatabaseError as exc:
        if conn is not None and in_tx:
            try:
                conn.execute("ROLLBACK")
            except sqlite3.Error:
                pass
        raise ConfigValidationError(f"{_CORRUPT_CACHE_HINT} ({exc})") from exc
    except Exception:
        if conn is not None and in_tx:
            try:
                conn.execute("ROLLBACK")
            except sqlite3.Error:
                pass
        raise
    finally:
        if conn is not None:
            conn.close()

    return len(rows_to_insert)


def ensure_split_cached(
    split: str,
    *,
    force: bool = False,
    progress: Callable[[str], None] | None = None,
    offline: bool = False,
) -> Path:
    """Ensure a dataset split is atomically cached in cache.sqlite and return the DB path."""
    _validate_split(split)
    db_path = get_cache_db_path()

    if not force and db_path.is_file():
        conn: sqlite3.Connection | None = None
        try:
            conn = _connect(db_path)
            row = conn.execute(
                "SELECT value FROM meta WHERE key = ?",
                (f"split_ready:{split}",),
            ).fetchone()
            if row is not None and row[0] == "1":
                return db_path
        except sqlite3.OperationalError:
            pass
        except sqlite3.DatabaseError as exc:
            raise ConfigValidationError(f"{_CORRUPT_CACHE_HINT} ({exc})") from exc
        finally:
            if conn is not None:
                conn.close()

    dataset_dir_env = os.environ.get("LEETBENCH_DATASET_DIR", "").strip()
    local_file = _resolve_local_split_file(split)
    if dataset_dir_env and local_file is None:
        expected_file = (
            Path(dataset_dir_env).expanduser() / f"LeetCodeDataset-{split}.jsonl"
        )
        raise ConfigValidationError(
            f"LEETBENCH_DATASET_DIR is set to {dataset_dir_env!r}, "
            f"but split file {expected_file} was not found. "
            "Place the JSONL split there or unset LEETBENCH_DATASET_DIR."
        )
    if local_file is not None:
        if progress is not None:
            progress(f"Ingesting local {DATASET_REPO} ({split}) from {local_file}...")
        _ingest_jsonl_into_db(db_path, local_file, split=split, force=force)
        return db_path

    if offline or _is_offline_env():
        raise ConfigValidationError(
            f"Dataset split {split!r} is not cached locally. "
            "Run 'leetbench problems sync' while online, or use '--template <name>'."
        )

    filename = f"LeetCodeDataset-{split}.jsonl"
    url = f"{HF_BASE_URL}/{filename}"
    _validate_download_url(url)

    if progress is not None:
        progress(f"Downloading {DATASET_REPO} ({split}) from HuggingFace (Apache-2.0)...")

    db_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=str(db_path.parent),
            prefix=f".{split}_",
            suffix=".jsonl.tmp",
            delete=False,
        ) as tmp:
            tmp_path = Path(tmp.name)
            try:
                opener = urllib.request.build_opener(_SafeHFRedirectHandler())
                with opener.open(url, timeout=_DOWNLOAD_TIMEOUT_S) as resp:
                    shutil.copyfileobj(resp, tmp)
            except ConfigValidationError:
                raise
            except Exception as exc:
                raise ConfigValidationError(
                    f"Failed to download {DATASET_REPO} split {split!r} from {url}: {exc}. "
                    "You can retry later, set LEETBENCH_DATASET_DIR, or use '--template <name>'."
                ) from exc

        if progress is not None:
            progress(f"Caching {DATASET_REPO} ({split}) into {db_path}...")
        _ingest_jsonl_into_db(db_path, tmp_path, split=split, force=force)
    finally:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)

    return db_path


def sync_dataset_cache(
    *,
    splits: Sequence[str] = VALID_SPLITS,
    force: bool = False,
    progress: Callable[[str], None] | None = None,
    offline: bool = False,
) -> dict[str, int]:
    """Pre-warm the local SQLite cache for the requested dataset splits."""
    counts: dict[str, int] = {}
    for split in splits:
        db_path = ensure_split_cached(
            split,
            force=force,
            progress=progress,
            offline=offline,
        )
        conn: sqlite3.Connection | None = None
        try:
            conn = _connect(db_path)
            row = conn.execute(
                "SELECT COUNT(*) FROM problems WHERE split = ?",
                (split,),
            ).fetchone()
            counts[split] = int(row[0]) if row is not None else 0
        except sqlite3.DatabaseError as exc:
            raise ConfigValidationError(f"{_CORRUPT_CACHE_HINT} ({exc})") from exc
        finally:
            if conn is not None:
                conn.close()
    return counts


def _query_problem_row(db_path: Path, slug: str) -> dict[str, Any] | None:
    conn: sqlite3.Connection | None = None
    try:
        conn = _connect(db_path)
        row = conn.execute(
            """
            SELECT slug, question_id, split, starter_code, entry_point, test_code, inferred_schema_json
            FROM problems
            WHERE slug = ?
            """,
            (slug,),
        ).fetchone()
        if row is None:
            return None
        return {
            "slug": row[0],
            "question_id": int(row[1]),
            "split": row[2],
            "starter_code": row[3],
            "entry_point": row[4],
            "test_code": row[5],
            "inferred_schema_json": row[6],
        }
    except sqlite3.DatabaseError as exc:
        raise ConfigValidationError(f"{_CORRUPT_CACHE_HINT} ({exc})") from exc
    finally:
        if conn is not None:
            conn.close()


def get_cached_problem(
    slug: str,
    *,
    split: str | None = None,
    fetch_dataset: bool = True,
    offline: bool = False,
    progress: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Fetch a single Tier-2 problem row from SQLite, populating the split on demand."""
    if split is not None:
        _validate_split(split)
        if not is_split_cached(split):
            db_path = get_cache_db_path()
            if db_path.is_file():
                # Surface DatabaseError immediately if cache file is corrupted.
                conn: sqlite3.Connection | None = None
                try:
                    conn = _connect(db_path)
                    conn.execute("SELECT 1 FROM meta LIMIT 1").fetchone()
                except sqlite3.OperationalError:
                    pass
                except sqlite3.DatabaseError as exc:
                    raise ConfigValidationError(f"{_CORRUPT_CACHE_HINT} ({exc})") from exc
                finally:
                    if conn is not None:
                        conn.close()
            if not fetch_dataset:
                raise ConfigValidationError(
                    f"Dataset split {split!r} is not cached locally. "
                    "Run 'leetbench problems sync' while online, or use '--template <name>'."
                )
            db_path = ensure_split_cached(split, progress=progress, offline=offline)
        else:
            db_path = get_cache_db_path()
        row = _query_problem_row(db_path, slug)
        if row is not None:
            return row
        raise ConfigValidationError(
            f"Problem {slug!r} not found in cached dataset split {split!r}."
        )

    db_path = get_cache_db_path()
    if db_path.is_file():
        row = _query_problem_row(db_path, slug)
        if row is not None:
            return row

    if not fetch_dataset:
        raise ConfigValidationError(
            f"Problem {slug!r} is not cached locally. "
            "Run 'leetbench problems sync' while online, or use '--template <name>'."
        )

    for candidate_split in VALID_SPLITS:
        db_path = ensure_split_cached(
            candidate_split,
            progress=progress,
            offline=offline,
        )
        row = _query_problem_row(db_path, slug)
        if row is not None:
            return row

    raise ConfigValidationError(
        f"Problem {slug!r} not found in {DATASET_REPO}."
    )


def save_inferred_schema(slug: str, schema_json: str) -> None:
    """Persist inferred parameter schema JSON for a cached Tier-2 problem."""
    db_path = get_cache_db_path()
    if not db_path.is_file():
        return
    conn: sqlite3.Connection | None = None
    in_tx = False
    try:
        conn = _connect(db_path)
        conn.execute("PRAGMA busy_timeout = 30000")
        conn.execute("BEGIN IMMEDIATE")
        in_tx = True
        conn.execute(
            "UPDATE problems SET inferred_schema_json = ? WHERE slug = ?",
            (schema_json, slug),
        )
        conn.execute("COMMIT")
        in_tx = False
    except sqlite3.DatabaseError as exc:
        if conn is not None and in_tx:
            try:
                conn.execute("ROLLBACK")
            except sqlite3.Error:
                pass
        raise ConfigValidationError(f"{_CORRUPT_CACHE_HINT} ({exc})") from exc
    finally:
        if conn is not None:
            conn.close()
