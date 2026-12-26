from __future__ import annotations

import subprocess
import sys
from collections import deque
from pathlib import Path

import pytest

from leetbench.discovery import (
    load_config,
    load_solution,
    validate_generator_compatibility,
)
from leetbench.models import SolutionDiscoveryError
from leetbench.structures import (
    GraphNode,
    ListNode,
    TreeNode,
    clone_value,
    linked_list_has_cycle,
    linked_list_to_list,
    list_to_linked_list,
    list_to_tree,
    safe_repr,
    tree_to_list,
    values_equal,
)


def _write_py(tmp_path: Path, name: str, code: str) -> Path:
    path = tmp_path / name
    path.write_text(code, encoding="utf-8")
    return path


# ---------------------------------------------------------------------------
# Import safety
# ---------------------------------------------------------------------------


def test_import_safety_no_benchmarks_on_import(tmp_path: Path) -> None:
    """Importing leetbench and all submodules executes no benchmarks or subprocesses."""
    marker = tmp_path / "unexpected_marker.txt"
    script = (
        "import subprocess, sys\n"
        "def _fail_popen(*a, **kw):\n"
        "    raise AssertionError('subprocess spawned during import')\n"
        "subprocess.Popen = _fail_popen\n"
        "subprocess.run = _fail_popen\n"
        "import leetbench\n"
        "import leetbench.models\n"
        "import leetbench.structures\n"
        "import leetbench.discovery\n"
        "import leetbench.generators\n"
        "import leetbench.runner\n"
        "import leetbench.analysis\n"
        "import leetbench.reporting\n"
        "import leetbench.cli\n"
        "import leetbench._worker\n"
        "assert hasattr(leetbench, 'run_benchmark')\n"
        "assert hasattr(leetbench, 'compare_solutions')\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert not marker.exists()


def test_load_solution_and_config_do_not_run_benchmarks(tmp_path: Path) -> None:
    """load_solution and load_config must not call Solution methods or config.generate."""
    sol_marker = tmp_path / "sol_ran.txt"
    cfg_marker = tmp_path / "cfg_ran.txt"

    sol_path = _write_py(
        tmp_path,
        "sol.py",
        f"""
from pathlib import Path

class Solution:
    def solve(self, nums: list[int]) -> int:
        Path({str(sol_marker)!r}).write_text("ran")
        return len(nums)
""",
    )
    cfg_path = _write_py(
        tmp_path,
        "cfg.py",
        f"""
from pathlib import Path

SIZES = [10, 20, 40, 80]

def generate(n, rng):
    Path({str(cfg_marker)!r}).write_text("generated")
    return (list(range(n)),)
""",
    )

    loaded_sol = load_solution(sol_path)
    loaded_cfg = load_config(cfg_path)

    assert loaded_sol.info.method_name == "solve"
    assert loaded_cfg.sizes == [10, 20, 40, 80]
    assert not sol_marker.exists()
    assert not cfg_marker.exists()


# ---------------------------------------------------------------------------
# Varied LeetCode method signatures & prelude
# ---------------------------------------------------------------------------


def test_signature_single_arg_and_annotations(tmp_path: Path) -> None:
    sol_path = _write_py(
        tmp_path,
        "sol_1arg.py",
        """
class Solution:
    def maxProfit(self, prices: List[int]) -> int:
        return len(prices)
""",
    )
    loaded = load_solution(sol_path)
    assert loaded.info.method_name == "maxProfit"
    assert loaded.info.param_names == ["prices"]
    assert loaded.info.min_args == 1
    assert loaded.info.max_args == 1
    assert loaded.info.has_varargs is False
    assert "prices" in loaded.info.annotations
    assert "return" in loaded.info.annotations


def test_signature_multi_arg_and_defaults(tmp_path: Path) -> None:
    sol_path = _write_py(
        tmp_path,
        "sol_defaults.py",
        """
class Solution:
    def searchRange(self, nums: List[int], target: int, bias: int = 0) -> Tuple[int, int]:
        return (target, bias)
""",
    )
    loaded = load_solution(sol_path)
    assert loaded.info.param_names == ["nums", "target", "bias"]
    assert loaded.info.min_args == 2
    assert loaded.info.max_args == 3
    assert loaded.info.has_varargs is False

    cfg_2 = _write_py(
        tmp_path,
        "cfg_2.py",
        """
SIZES = [10]
def generate(n, rng):
    return (list(range(n)), 5)
""",
    )
    cfg_3 = _write_py(
        tmp_path,
        "cfg_3.py",
        """
SIZES = [10]
def generate(n, rng):
    return (list(range(n)), 5, 1)
""",
    )
    validate_generator_compatibility(loaded.info, load_config(cfg_2))
    validate_generator_compatibility(loaded.info, load_config(cfg_3))


def test_signature_varargs(tmp_path: Path) -> None:
    sol_path = _write_py(
        tmp_path,
        "sol_varargs.py",
        """
class Solution:
    def combine(self, first: int, *rest: int) -> int:
        return first + sum(rest)
""",
    )
    loaded = load_solution(sol_path)
    assert loaded.info.min_args == 1
    assert loaded.info.max_args is None
    assert loaded.info.has_varargs is True
    assert "*rest" in loaded.info.param_names

    cfg_path = _write_py(
        tmp_path,
        "cfg_varargs.py",
        """
SIZES = [5]
def generate(n, rng):
    return (1, 2, 3, 4)
""",
    )
    validate_generator_compatibility(loaded.info, load_config(cfg_path))


def test_leetcode_prelude_available_without_imports(tmp_path: Path) -> None:
    sol_path = _write_py(
        tmp_path,
        "sol_prelude.py",
        """
class Solution:
    def inspect_prelude(
        self,
        head: Optional[ListNode],
        root: Optional[TreeNode],
        graph: Optional[GraphNode],
        items: List[int],
        mapping: Dict[str, Set[int]],
        pair: Tuple[int, int],
        extra: Any,
        seq: Sequence[int],
        cb: Callable[[int], int],
    ) -> int:
        q = deque([1, 2])
        d = defaultdict(int)
        c = Counter(items)
        heapq.heapify(items)
        idx = bisect.bisect_left(items, 1)
        return len(q) + len(d) + len(c) + int(math.sqrt(4)) + idx
""",
    )
    loaded = load_solution(sol_path)
    inst = loaded.solution_cls()
    res = inst.inspect_prelude(None, None, None, [2, 1], {}, (1, 2), None, [1], lambda x: x)
    assert res == 6


def test_user_overrides_prelude_classes(tmp_path: Path) -> None:
    sol_path = _write_py(
        tmp_path,
        "sol_custom_nodes.py",
        """
class ListNode:
    def __init__(self, val=99, next=None, tag="custom"):
        self.val = val
        self.next = next
        self.tag = tag

class TreeNode:
    def __init__(self, val=77, left=None, right=None):
        self.val = val
        self.left = left
        self.right = right

class Solution:
    def check(self) -> tuple[str, int]:
        ln = ListNode()
        tn = TreeNode()
        return (ln.tag, tn.val)
""",
    )
    loaded = load_solution(sol_path)
    assert loaded.module.ListNode is not ListNode
    assert loaded.module.TreeNode is not TreeNode
    assert loaded.solution_cls().check() == ("custom", 77)


# ---------------------------------------------------------------------------
# Discovery error cases & stateful Solution
# ---------------------------------------------------------------------------


def test_discovery_errors(tmp_path: Path) -> None:
    # Missing file
    with pytest.raises(SolutionDiscoveryError):
        load_solution(tmp_path / "does_not_exist.py")

    # Directory instead of file
    with pytest.raises(SolutionDiscoveryError):
        load_solution(tmp_path)

    # Syntax error
    bad_syntax = _write_py(tmp_path, "bad_syntax.py", "class Solution:\n    def f(:\n")
    with pytest.raises(SolutionDiscoveryError):
        load_solution(bad_syntax)

    # No Solution class
    no_cls = _write_py(tmp_path, "no_cls.py", "def helper():\n    return 1\n")
    with pytest.raises(SolutionDiscoveryError, match="Solution"):
        load_solution(no_cls)

    # 0 public methods (private & nested class only)
    zero_methods = _write_py(
        tmp_path,
        "zero_methods.py",
        """
class Solution:
    class HelperNode:
        pass
    def _helper(self, x):
        return x
""",
    )
    with pytest.raises(SolutionDiscoveryError, match="No public methods"):
        load_solution(zero_methods)

    # Multiple public methods without --method
    multi = _write_py(
        tmp_path,
        "multi.py",
        """
class Solution:
    class Inner:
        pass
    def _priv(self):
        return 0
    def solveA(self, x: int) -> int:
        return x
    def solveB(self, x: int) -> int:
        return x + 1
""",
    )
    with pytest.raises(SolutionDiscoveryError, match="Multiple public methods"):
        load_solution(multi)

    # Explicit --method selects target; nested class is ignored
    selected = load_solution(multi, method="solveB")
    assert selected.info.method_name == "solveB"

    # Requesting non-existent or private or nested class via --method
    with pytest.raises(SolutionDiscoveryError):
        load_solution(multi, method="missing")
    with pytest.raises(SolutionDiscoveryError):
        load_solution(multi, method="_priv")
    with pytest.raises(SolutionDiscoveryError):
        load_solution(multi, method="Inner")

    # Required keyword-only parameter rejected
    kwonly = _write_py(
        tmp_path,
        "kwonly.py",
        """
class Solution:
    def solve(self, x: int, *, flag: bool) -> int:
        return x
""",
    )
    with pytest.raises(SolutionDiscoveryError, match="keyword-only"):
        load_solution(kwonly)

    # Optional keyword-only parameter is accepted
    kwonly_opt = _write_py(
        tmp_path,
        "kwonly_opt.py",
        """
class Solution:
    def solve(self, x: int, *, flag: bool = True) -> int:
        return x
""",
    )
    assert load_solution(kwonly_opt).info.min_args == 1


def test_discovery_nested_class_not_mistaken_for_method(tmp_path: Path) -> None:
    sol_path = _write_py(
        tmp_path,
        "nested.py",
        """
class Solution:
    class Node:
        def __init__(self, v):
            self.v = v

    def run(self, x: int) -> int:
        return self.Node(x).v
""",
    )
    loaded = load_solution(sol_path)
    assert loaded.info.method_name == "run"


def test_stateful_solution_class_discovery(tmp_path: Path) -> None:
    sol_path = _write_py(
        tmp_path,
        "stateful.py",
        """
class Solution:
    def __init__(self):
        self.count = 0

    def increment(self, x: int) -> int:
        self.count += x
        return self.count
""",
    )
    loaded = load_solution(sol_path)
    assert loaded.info.method_name == "increment"
    a = loaded.solution_cls()
    b = loaded.solution_cls()
    assert a.increment(5) == 5
    assert b.increment(5) == 5


# ---------------------------------------------------------------------------
# Structures, conversions, clone_value, values_equal, safe_repr
# ---------------------------------------------------------------------------


def test_linked_list_conversions_and_cycles() -> None:
    assert list_to_linked_list([]) is None
    assert linked_list_to_list(None) == []
    assert linked_list_has_cycle(None) is False

    head = list_to_linked_list([1, 2, 3, 4])
    assert linked_list_has_cycle(head) is False
    assert linked_list_to_list(head) == [1, 2, 3, 4]
    assert "ListNode" in repr(head)

    cyc = list_to_linked_list([10, 20, 30], cycle_pos=1)
    assert linked_list_has_cycle(cyc) is True
    assert "cycle" in repr(cyc)
    with pytest.raises(ValueError, match="Cycle"):
        linked_list_to_list(cyc)

    with pytest.raises(ValueError):
        list_to_linked_list([], cycle_pos=0)
    with pytest.raises(ValueError):
        list_to_linked_list([1, 2], cycle_pos=2)


def test_tree_conversions_and_repr() -> None:
    assert list_to_tree([]) is None
    assert list_to_tree([None]) is None
    assert tree_to_list(None) == []

    vals = [1, 2, 3, None, 4, 5, None]
    root = list_to_tree(vals)
    assert tree_to_list(root) == [1, 2, 3, None, 4, 5]
    assert "TreeNode" in repr(root)

    # Cycle detection in tree_to_list
    a = TreeNode(1)
    a.left = a
    with pytest.raises(ValueError, match="Cycle"):
        tree_to_list(a)


def test_graph_node_repr() -> None:
    g1 = GraphNode(1)
    g2 = GraphNode(2)
    g1.neighbors = [g2]
    g2.neighbors = [g1]
    r = repr(g1)
    assert "GraphNode" in r
    assert "1->" in r


def test_clone_value_deep_50k_linked_list_and_skewed_tree() -> None:
    n = 50_000
    # 50,000-node linked list
    ll = list_to_linked_list(range(n))
    ll_clone = clone_value(ll)
    assert ll_clone is not ll
    assert values_equal(ll, ll_clone)
    # Mutate clone and verify original untouched
    assert ll_clone is not None and ll is not None
    ll_clone.val = -999
    assert ll.val == 0

    # 50,000-node skewed binary tree
    root = TreeNode(0)
    curr = root
    for i in range(1, n):
        curr.right = TreeNode(i)
        curr = curr.right
    tree_clone = clone_value(root)
    assert tree_clone is not root
    assert values_equal(root, tree_clone)
    assert tree_clone.right is not None and root.right is not None
    tree_clone.right.val = -12345
    assert root.right.val == 1


def test_clone_value_containers_and_cycles_and_duck_types() -> None:
    class CustomListNode:
        def __init__(self, val=0, next=None):
            self.val = val
            self.next = next

    c1 = CustomListNode(1)
    c2 = CustomListNode(2)
    c1.next = c2
    c2.next = c1

    payload = {
        "list": [1, [2, 3]],
        "tuple": (10, [20, 30]),
        "deque": deque([[1], [2]], maxlen=5),
        "set": {1, 2, 3},
        "custom": c1,
    }
    cloned = clone_value(payload)
    assert cloned is not payload
    assert cloned["list"] is not payload["list"]
    assert cloned["tuple"][1] is not payload["tuple"][1]
    assert isinstance(cloned["deque"], deque) and cloned["deque"].maxlen == 5
    assert cloned["deque"][0] is not payload["deque"][0]
    assert cloned["custom"] is not c1
    assert cloned["custom"].next.next is cloned["custom"]
    assert values_equal(payload, cloned)


def test_values_equal_edge_cases() -> None:
    # Float tolerances and NaN
    assert values_equal(1.0, 1.0 + 1e-10)
    assert not values_equal(1.0, 1.0 + 1e-5)
    assert not values_equal(float("nan"), float("nan"))
    assert not values_equal(True, 1)
    assert not values_equal(False, 0)

    # Containers
    assert values_equal([1, (2, 3.0)], [1, (2, 3.0 + 1e-13)])
    assert values_equal(deque([1, 2]), deque([1, 2]))
    assert not values_equal(deque([1, 2]), [1, 2])
    assert values_equal({"a": [1, 2]}, {"a": [1, 2]})
    assert not values_equal({"a": 1}, {"a": 1, "b": 2})

    # 1-node cycle (1 -> 1) != 2-node cycle (1 -> 1 -> 1)
    one_a = ListNode(1)
    one_a.next = one_a

    two_a = ListNode(1)
    two_b = ListNode(1)
    two_a.next = two_b
    two_b.next = two_a

    assert values_equal(one_a, clone_value(one_a))
    assert not values_equal(one_a, two_a)
    assert not values_equal(two_a, one_a)

    # Duck-typed node equality against ListNode
    class DuckListNode:
        def __init__(self, val=0, next=None):
            self.val = val
            self.next = next

    duck = DuckListNode(1, DuckListNode(2))
    std = list_to_linked_list([1, 2])
    assert values_equal(duck, std)

    # GraphNode cycle isomorphism
    g1 = GraphNode(1)
    g2 = GraphNode(2)
    g1.neighbors = [g2]
    g2.neighbors = [g1]
    assert values_equal(g1, clone_value(g1))


def test_safe_repr_handles_cycles_and_truncation() -> None:
    cyclic_list: list[object] = [1, 2]
    cyclic_list.append(cyclic_list)
    r1 = safe_repr(cyclic_list, max_len=60)
    assert len(r1) <= 60
    assert "..." in r1

    cyclic_dict: dict[str, object] = {"a": 1}
    cyclic_dict["self"] = cyclic_dict
    r2 = safe_repr(cyclic_dict, max_len=60)
    assert len(r2) <= 60

    cyc_ll = list_to_linked_list([1, 2, 3], cycle_pos=0)
    r3 = safe_repr(cyc_ll, max_len=80)
    assert "cycle" in r3
    assert len(r3) <= 80

    assert len(safe_repr(list(range(1000)), max_len=40)) <= 40


def test_regression_safe_repr_indirect_cycles_and_shared_dag() -> None:
    # Indirect cyclic list: a = [[]]; a[0].append(a)
    a: list[object] = [[]]
    a[0].append(a)  # type: ignore[union-attr]
    r_list = safe_repr(a, max_len=120)
    assert "[...]" in r_list
    assert len(r_list) <= 120

    # Indirect cyclic dict: d = {"x": {}}; d["x"]["p"] = d
    d: dict[str, object] = {"x": {}}
    d["x"]["p"] = d  # type: ignore[index]
    r_dict = safe_repr(d, max_len=120)
    assert "{...}" in r_dict
    assert len(r_dict) <= 120

    # Shared non-cyclic references: [shared, shared] should render both entries, not <cycle>
    shared = [1, 2]
    r_shared = safe_repr([shared, shared], max_len=120)
    assert r_shared == "[[1, 2], [1, 2]]"


def test_regression_clone_value_cyclic_deque_slots_dict_subclass_and_frozenset() -> None:
    # 1. Cyclic deque
    dq: deque[object] = deque()
    dq.append(dq)
    dq_clone = clone_value(dq)
    assert isinstance(dq_clone, deque)
    assert dq_clone is not dq
    assert dq_clone[0] is dq_clone

    # 2. Subclass with base __slots__ + subclass __dict__
    class BaseSlotted:
        __slots__ = ("slot_val",)

        def __init__(self, slot_val: list[int]) -> None:
            self.slot_val = slot_val

    class SubWithDict(BaseSlotted):
        def __init__(self, slot_val: list[int], extra: dict[str, int]) -> None:
            super().__init__(slot_val)
            self.extra = extra

    obj = SubWithDict([1, 2], {"k": 3})
    obj_clone = clone_value(obj)
    assert obj_clone is not obj
    assert obj_clone.slot_val == [1, 2] and obj_clone.slot_val is not obj.slot_val
    assert obj_clone.extra == {"k": 3} and obj_clone.extra is not obj.extra

    # 3. frozenset containing a deep 2000-node linked list (no RecursionError)
    head = list_to_linked_list(range(2000))
    fs = frozenset([head])
    fs_clone = clone_value(fs)
    assert isinstance(fs_clone, frozenset)
    assert len(fs_clone) == 1
    cloned_head = next(iter(fs_clone))
    assert cloned_head is not head
    assert values_equal(head, cloned_head)


def test_regression_values_equal_cyclic_containers_and_bool_int_keys() -> None:
    # Cyclic list: equal 1-step cycles vs unequal 1-step vs 2-step cycles
    l1_a: list[object] = []
    l1_a.append(l1_a)
    l1_b: list[object] = []
    l1_b.append(l1_b)
    assert values_equal(l1_a, l1_b)

    l2_outer: list[object] = []
    l2_inner: list[object] = [l2_outer]
    l2_outer.append(l2_inner)
    assert not values_equal(l1_a, l2_outer)

    # Cyclic dict: equal 1-step vs unequal 2-step
    d1_a: dict[str, object] = {}
    d1_a["self"] = d1_a
    d1_b: dict[str, object] = {}
    d1_b["self"] = d1_b
    assert values_equal(d1_a, d1_b)

    d2_a: dict[str, object] = {}
    d2_b: dict[str, object] = {"self": d2_a}
    d2_a["self"] = d2_b
    assert not values_equal(d1_a, d2_a)

    # Cyclic deque: equal 1-step vs unequal 2-step
    q1_a: deque[object] = deque()
    q1_a.append(q1_a)
    q1_b: deque[object] = deque()
    q1_b.append(q1_b)
    assert values_equal(q1_a, q1_b)

    q2_a: deque[object] = deque()
    q2_b: deque[object] = deque([q2_a])
    q2_a.append(q2_b)
    assert not values_equal(q1_a, q2_a)

    # Shared DAG non-cyclic references
    shared_dag = [10, 20]
    assert values_equal([shared_dag, shared_dag], [[10, 20], [10, 20]])

    # bool vs int/float in dict keys and set/frozenset elements
    assert not values_equal({True: "a"}, {1: "a"})
    assert not values_equal({False: "a"}, {0: "a"})
    assert not values_equal({True: "a"}, {1.0: "a"})
    assert not values_equal({True}, {1})
    assert not values_equal({False}, {0})
    assert not values_equal(frozenset({True}), frozenset({1}))
    assert values_equal({True: "a", 2: "b"}, {True: "a", 2: "b"})


def test_audit_regressions_structures_validators_and_unordered_return_type(
    tmp_path: Path,
) -> None:
    from collections import Counter, OrderedDict, defaultdict
    from enum import Enum, IntEnum
    from leetbench.discovery import _apply_unordered_to_loaded, load_config
    from leetbench.validators import (
        compare_unordered_elements,
        compare_unordered_lists_of_lists,
        validate_bst,
        validate_letter_case_permutation,
        validate_max_depth,
    )

    # 1. Direct node.val = node self-cycles in values_equal
    a1 = ListNode()
    a1.val = a1
    b1 = ListNode()
    b1.val = b1
    assert values_equal(a1, b1)

    c1 = ListNode()
    c2 = ListNode()
    c1.val = c2
    c2.val = c1
    d1 = ListNode()
    d2 = ListNode()
    d1.val = d2
    d2.val = d1
    assert values_equal(c1, d1)
    assert not values_equal(a1, c1)

    # 2. clone_value preserves built-in container subclasses, Enum/IntEnum, and custom __new__
    class MyDict(dict):
        pass

    class MyList(list):
        pass

    class Color(Enum):
        RED = 1

    class Code(IntEnum):
        OK = 200

    class CustomNew:
        def __new__(cls, x: int) -> "CustomNew":
            inst = super().__new__(cls)
            inst.x = x
            return inst

        def __init__(self, x: int) -> None:
            self.x = x

        def __getnewargs__(self) -> tuple[int]:
            return (self.x,)

    class CustomNewNoGetNewArgs:
        def __new__(cls, x: int) -> "CustomNewNoGetNewArgs":
            inst = super().__new__(cls)
            inst.x = x
            return inst

        def __init__(self, x: int) -> None:
            self.x = x

    md = MyDict({"a": [1, 2]})
    md_c = clone_value(md)
    assert isinstance(md_c, MyDict) and md_c == {"a": [1, 2]} and md_c["a"] is not md["a"]

    ml = MyList([[1]])
    ml_c = clone_value(ml)
    assert isinstance(ml_c, MyList) and ml_c == [[1]] and ml_c[0] is not ml[0]

    cnt_c = clone_value(Counter({"a": 3}))
    assert isinstance(cnt_c, Counter) and cnt_c["a"] == 3

    od_c = clone_value(OrderedDict([("b", 1), ("a", 2)]))
    assert isinstance(od_c, OrderedDict) and list(od_c.items()) == [("b", 1), ("a", 2)]

    dd = defaultdict(list)
    dd["k"].append(1)
    dd_c = clone_value(dd)
    assert isinstance(dd_c, defaultdict) and dd_c["k"] == [1] and dd_c["k"] is not dd["k"]

    assert clone_value(Color.RED) is Color.RED
    assert clone_value(Code.OK) is Code.OK
    cn = CustomNew(7)
    cn_c = clone_value(cn)
    assert isinstance(cn_c, CustomNew) and cn_c is not cn and cn_c.x == 7
    with pytest.raises(TypeError):
        clone_value(CustomNewNoGetNewArgs(7))

    # 3. clone_value preserves tuple root-cycle and nested tuple-cycle topology
    lst: list[object] = []
    tup = (lst,)
    lst.append(tup)
    tup_c = clone_value(tup)
    assert isinstance(tup_c, tuple) and tup_c[0] is not lst and tup_c[0][0] is tup_c

    lst2: list[object] = []
    t1 = (lst2, [1, 2])
    t2 = (t1,)
    lst2.append(t2)
    t1_c = clone_value(t1)
    assert t1_c[0][0][0] is t1_c and t1_c[1] == [1, 2] and t1_c[1] is not t1[1]

    # Deeper deferred tuple graphs (t2=(t1,[1,2]), t3->t2->outer, dict with prim/non-prim keys, deque order)
    from collections import deque as _deque

    a_deep: list[object] = []
    td1 = (a_deep,)
    td2 = (td1, [1, 2])
    a_deep.append(td2)
    td2_c = clone_value(td2)
    assert td2_c[0][0][0] is td2_c and td2_c[1] == [1, 2] and td2_c[1] is not td2[1]

    lst3: list[object] = []
    outer_t = (lst3, [9])
    nt2 = (outer_t,)
    nt3 = (nt2,)
    lst3.append(nt3)
    outer_c = clone_value(outer_t)
    assert outer_c[0][0][0][0] is outer_c and outer_c[1] == [9] and outer_c[1] is not outer_t[1]

    class _HashKey:
        def __init__(self, k: str) -> None:
            self.k = k

        def __hash__(self) -> int:
            return hash(self.k)

        def __eq__(self, other: object) -> bool:
            return isinstance(other, _HashKey) and self.k == other.k

    lst4: list[object] = []
    ot4 = (lst4, [7])
    hk = _HashKey("a")
    d4 = {hk: (ot4,), "p": ((ot4,),)}
    lst4.append(d4)
    ot4_c = clone_value(ot4)
    cd4 = ot4_c[0][0]
    ck_list = [k for k in cd4 if isinstance(k, _HashKey)]
    assert len(ck_list) == 1 and ck_list[0] is not hk and cd4[ck_list[0]][0] is ot4_c
    assert cd4["p"][0][0] is ot4_c

    dq_ord: _deque[object] = _deque()
    t_dq = (dq_ord,)
    dq_ord.extend([t_dq, 99])
    dq_ord_c = clone_value(dq_ord)
    assert isinstance(dq_ord_c, _deque) and dq_ord_c[1] == 99 and dq_ord_c[0][0] is dq_ord_c

    # 4. NaN consistency across lists, dicts, sets, frozensets
    nan_val = float("nan")
    assert not values_equal([nan_val], [nan_val])
    assert not values_equal({nan_val}, {nan_val})
    assert not values_equal({nan_val: 1}, {nan_val: 1})
    assert not values_equal(frozenset({nan_val}), frozenset({nan_val}))

    # 5. DAG-shared TreeNode consistency across tree_to_list, validate_max_depth, validate_bst
    shared = TreeNode(3)
    diamond = TreeNode(2, left=shared, right=shared)
    with pytest.raises(ValueError, match="Cycle"):
        tree_to_list(diamond)
    assert validate_max_depth((diamond,), 2) is False
    assert validate_bst((diamond,), False) is False

    # 6. Kelvin sign U+212A must NOT cross-fold with ASCII k/K
    assert validate_letter_case_permutation(("\u212a",), ["\u212a"]) is True
    assert validate_letter_case_permutation(("\u212a",), ["k", "K"]) is False

    # 7. compare_unordered_elements / compare_unordered_lists_of_lists: long ListNode, dict order, cyclic isomorphism, acyclic vs cyclic ListNode sorting
    l1 = list_to_linked_list([*range(80), 999])
    l2 = list_to_linked_list([*range(80), 888])
    assert compare_unordered_elements((), [l1], [l2]) is False
    assert compare_unordered_elements((), [l1], [clone_value(l1)]) is True
    acyc_ln = ListNode(1)
    cyc_ln = ListNode(1)
    cyc_ln.next = cyc_ln
    assert compare_unordered_lists_of_lists((), [[acyc_ln, cyc_ln]], [[cyc_ln, acyc_ln]]) is True
    assert compare_unordered_elements((), [{"a": 1, "b": 2}], [{"b": 2, "a": 1}]) is True
    cyc_a: list[object] = []
    cyc_a.append(cyc_a)
    cyc_b: list[object] = []
    cyc_b.append(cyc_b)
    cyc_2a: list[object] = []
    cyc_2b: list[object] = [cyc_2a]
    cyc_2a.append(cyc_2b)
    assert compare_unordered_elements((), [cyc_a], [cyc_b]) is True
    assert compare_unordered_elements((), [cyc_a], [cyc_2a]) is False

    # 8. Plain config.py --unordered respects RETURN_TYPE vs interval_list
    cfg_ll = tmp_path / "cfg_ll.py"
    cfg_ll.write_text(
        "RETURN_TYPE = 'List[List[int]]'\nSIZES = [2, 4]\ndef generate(n, rng): return ([1]*n,)\n",
        encoding="utf-8",
    )
    loaded_ll = _apply_unordered_to_loaded(load_config(cfg_ll), True)
    assert loaded_ll.compare_outputs_fn is compare_unordered_lists_of_lists

    cfg_iv = tmp_path / "cfg_iv.py"
    cfg_iv.write_text(
        "RETURN_TYPE = 'List[List[int]]'\nINPUT_TYPE = 'interval_list'\nSIZES = [2, 4]\ndef generate(n, rng): return ([1]*n,)\n",
        encoding="utf-8",
    )
    loaded_iv = _apply_unordered_to_loaded(load_config(cfg_iv), True)
    assert loaded_iv.compare_outputs_fn is compare_unordered_elements


def test_load_module_cache_reuse_reload_on_edit_and_bound(tmp_path: Path) -> None:
    from leetbench.discovery import _load_module
    from leetbench.models import ConfigValidationError

    sol_path = _write_py(
        tmp_path, "cached_sol.py",
        "class Solution:\n    def solve(self, xs):\n        return len(xs)\n",
    )
    _, mod1 = _load_module(sol_path, kind="solution", error_cls=ConfigValidationError, inject_prelude=True)
    _, mod2 = _load_module(sol_path, kind="solution", error_cls=ConfigValidationError, inject_prelude=True)
    assert mod1 is mod2
    assert sys.modules[mod1.__name__] is mod1

    # Editing the file (size/mtime change) reloads and evicts the stale module.
    sol_path.write_text(
        "class Solution:\n    def solve(self, xs):\n        return len(xs) + 1  # edited\n",
        encoding="utf-8",
    )
    _, mod3 = _load_module(sol_path, kind="solution", error_cls=ConfigValidationError, inject_prelude=True)
    assert mod3 is not mod1
    assert sys.modules.get(mod1.__name__) is not mod1
    assert mod3.Solution().solve([1]) == 2

    # Cache is bounded: loading many distinct files evicts LRU sys.modules entries.
    loaded_mods = []
    for i in range(40):
        p = _write_py(tmp_path, f"cached_cfg_{i}.py", f"V = {i}\n")
        _, mm = _load_module(p, kind="config", error_cls=ConfigValidationError)
        loaded_mods.append(mm)
    still_registered = [m for m in loaded_mods if sys.modules.get(m.__name__) is m]
    assert len(still_registered) <= 32
    assert sys.modules.get(loaded_mods[0].__name__) is not loaded_mods[0]
    assert sys.modules.get(loaded_mods[-1].__name__) is loaded_mods[-1]
