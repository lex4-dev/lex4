"""Lexicon Thinking-Efficiency Benchmark & Calibration Suite.

Strictly separates:
  - EVAL_SUITE (40 held-out tasks across 4 real workload buckets):
      1. chat (8 prompts, matching v2_chat_bench)
      2. tools (8 tasks loaded from spark-moe-bench/tasks/tools.jsonl, exact JSON + arg grading)
      3. coding (10 real Python tasks graded by automated executable unit-test suites!)
      4. hard_math (14 competition-grade multi-step math & logic problems with verified exact answers)
  - CALIB_PROMPTS (32 strictly disjoint prompts for RTAQ termination-expert & Routes-of-Reasoning extraction)
"""
from __future__ import annotations

import json
import math
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

# ---------------------------------------------------------------------------
# Bucket 1: Casual Chat (8 prompts, matching v2_chat_bench)
# ---------------------------------------------------------------------------
CHAT_TASKS: list[dict[str, Any]] = [
    {"id": "chat-nutrition", "category": "chat", "max_tokens": 1024,
     "messages": [{"role": "user", "content": "Give me a practical high-protein vegetarian grocery list for one week, grouped by aisle."}]},
    {"id": "chat-explain", "category": "chat", "max_tokens": 1024,
     "messages": [{"role": "user", "content": "Explain how DNS works from typing a URL to loading a web page, in plain clear English."}]},
    {"id": "chat-weekend", "category": "chat", "max_tokens": 1024,
     "messages": [{"role": "user", "content": "Plan a relaxed 2-day weekend itinerary in Lisbon focusing on walkable neighborhoods and good food."}]},
    {"id": "chat-email", "category": "chat", "max_tokens": 1024,
     "messages": [{"role": "user", "content": "Draft a polite, concise email rescheduling a Thursday product review meeting to next Tuesday morning."}]},
    {"id": "chat-tradeoffs", "category": "chat", "max_tokens": 1024,
     "messages": [{"role": "user", "content": "Compare SQLite vs PostgreSQL for a small internal dashboard with 15 users. Give a concrete recommendation."}]},
    {"id": "chat-sleep", "category": "chat", "max_tokens": 1024,
     "messages": [{"role": "user", "content": "Give me 5 evidence-backed habits to fall asleep faster without medication."}]},
    {"id": "chat-troubleshoot", "category": "chat", "max_tokens": 1024,
     "messages": [{"role": "user", "content": "My Linux server is slow even though CPU usage is under 20%. Walk me through the top 4 diagnostic commands to run first."}]},
    {"id": "chat-summary", "category": "chat", "max_tokens": 1024,
     "messages": [{"role": "user", "content": "Summarize the main differences between TCP and UDP and give 3 real-world examples of each."}]},
]

# ---------------------------------------------------------------------------
# Bucket 3: Real Executable Coding (10 algorithmic/systems tasks with strict unit tests)
# ---------------------------------------------------------------------------
CODING_TASKS: list[dict[str, Any]] = [
    {
        "id": "exec-lru-ttl",
        "category": "coding",
        "max_tokens": 2048,
        "prompt": (
            "Write a Python class `TTLLRUCache(capacity: int, clock=time.monotonic)` in a single ```python``` block.\n"
            "Methods:\n"
            "- `put(key, value, ttl: float | None = None)`: inserts/updates key (if ttl is not None, expires at clock() + ttl). "
            "Evicts expired entries first if at capacity, otherwise evicts least-recently-used non-expired entry. If capacity <= 0, no-op.\n"
            "- `get(key, default=None)`: returns value and marks key as most-recently-used if present and not expired (clock() < expire_at); "
            "if expired, deletes it and returns default.\n"
            "- `__len__()`: returns count of currently non-expired entries."
        ),
        "tests": """
t = [0.0]
clk = lambda: t[0]
c = TTLLRUCache(2, clock=clk)
c.put("a", 1, ttl=5.0)
c.put("b", 2, ttl=10.0)
assert c.get("a") == 1 and len(c) == 2
t[0] = 6.0
assert c.get("a", -1) == -1 and len(c) == 1
c.put("c", 3, ttl=10.0)
assert c.get("c") == 3 and c.get("b") == 2
c.put("d", 4, ttl=10.0)  # evicts c (b was just accessed)
assert c.get("c") is None and c.get("b") == 2 and c.get("d") == 4
c.put("b", 20, ttl=1.0)
t[0] = 7.5
assert c.get("b") is None and len(c) == 1
c0 = TTLLRUCache(0, clock=clk)
c0.put("x", 1)
assert c0.get("x") is None and len(c0) == 0
""",
    },
    {
        "id": "exec-expr-eval",
        "category": "coding",
        "max_tokens": 2048,
        "prompt": (
            "Write a Python function `eval_expr(s: str) -> float` in a single ```python``` block "
            "that parses and evaluates arithmetic expressions with `+`, `-`, `*`, `/`, unary `+`/`-`, "
            "parentheses `(...)`, and integer/float literals, WITHOUT using Python's `eval` or `exec` or `ast`."
        ),
        "tests": """
assert abs(eval_expr("3 + 4 * 2 / (1 - 5)") - 1.0) < 1e-9
assert abs(eval_expr("-3 + 5 * -(2 - 6)") - 17.0) < 1e-9
assert abs(eval_expr("((2.5 + 1.5) * -2) / 4") - (-2.0)) < 1e-9
assert abs(eval_expr("--5 + +3") - 8.0) < 1e-9
assert abs(eval_expr("10 - 3 - 2") - 5.0) < 1e-9
assert abs(eval_expr("24 / 6 / 2") - 2.0) < 1e-9
assert abs(eval_expr("-(1 + (2 * (3 + 4)))") - (-15.0)) < 1e-9
""",
        "forbid": ["eval(", "exec(", "import ast"],
    },
    {
        "id": "exec-topo-lex",
        "category": "coding",
        "max_tokens": 2048,
        "prompt": (
            "Write a Python function `lex_topo_sort(nodes: list[str], edges: list[tuple[str, str]]) -> list[str] | None` "
            "in a single ```python``` block. Each edge `(u, v)` means `u` must appear before `v`. "
            "Return the lexicographically smallest valid topological ordering of all `nodes`, or `None` if a cycle exists. "
            "Ignore duplicate edges."
        ),
        "tests": """
assert lex_topo_sort(["c", "b", "a"], [("c", "a"), ("b", "a")]) == ["b", "c", "a"]
assert lex_topo_sort(["a", "b", "c"], [("a", "b"), ("b", "c"), ("c", "a")]) is None
assert lex_topo_sort(["d", "c", "b", "a"], [("d", "b"), ("c", "a"), ("d", "b")]) == ["c", "a", "d", "b"]
assert lex_topo_sort(["x"], []) == ["x"]
assert lex_topo_sort(["a", "b"], [("a", "a")]) is None
""",
    },
    {
        "id": "exec-interval-weighted",
        "category": "coding",
        "max_tokens": 2048,
        "prompt": (
            "Write a Python function `max_weighted_intervals(intervals: list[tuple[int, int, int]]) -> int` "
            "in a single ```python``` block. Each tuple is `(start, end, weight)` with `start < end`. "
            "Two intervals `[s1, e1]` and `[s2, e2]` are non-overlapping if `e1 <= s2` or `e2 <= s1`. "
            "Return the maximum sum of weights of a non-overlapping subset (handle up to 50,000 intervals in O(n log n))."
        ),
        "tests": """
assert max_weighted_intervals([]) == 0
assert max_weighted_intervals([(1, 3, 5), (2, 5, 6), (4, 6, 5), (6, 7, 4), (5, 8, 11), (7, 9, 2)]) == 17
assert max_weighted_intervals([(1, 2, 10), (2, 3, 20), (1, 3, 25)]) == 30
assert max_weighted_intervals([(0, 10, 100), (1, 2, 50), (3, 4, 49)]) == 100
assert max_weighted_intervals([(i, i + 2, 1) for i in range(0, 1000, 1)]) == 500
""",
    },
    {
        "id": "exec-regex-dp",
        "category": "coding",
        "max_tokens": 2048,
        "prompt": (
            "Write a Python function `is_match(s: str, p: str) -> bool` in a single ```python``` block "
            "implementing full-string regular expression matching supporting `.` (any single char) and `*` "
            "(zero or more of the preceding element), WITHOUT importing `re`."
        ),
        "tests": """
assert is_match("aa", "a") is False
assert is_match("aa", "a*") is True
assert is_match("ab", ".*") is True
assert is_match("aab", "c*a*b") is True
assert is_match("mississippi", "mis*is*p*.") is False
assert is_match("mississippi", "mis*is*ip*.") is True
assert is_match("", "a*b*c*") is True
assert is_match("ab", ".*c") is False
assert is_match("aaaaaaaaaaaaaaaaaaaa", "a*a*a*a*a*a*a*a*a*b") is False
""",
        "forbid": ["import re", "from re "],
    },
    {
        "id": "exec-dijkstra-k-stops",
        "category": "coding",
        "max_tokens": 2048,
        "prompt": (
            "Write a Python function `cheapest_path(n: int, edges: list[tuple[int, int, int]], src: int, dst: int, max_edges: int) -> int` "
            "in a single ```python``` block. Directed weighted graph on nodes `0..n-1` with non-negative edge weights `(u, v, w)`. "
            "Return the minimum total cost from `src` to `dst` using AT MOST `max_edges` edges, or `-1` if unreachable."
        ),
        "tests": """
assert cheapest_path(4, [(0,1,100),(1,2,100),(2,0,100),(1,3,600),(2,3,200)], 0, 3, 2) == 700
assert cheapest_path(4, [(0,1,100),(1,2,100),(2,0,100),(1,3,600),(2,3,200)], 0, 3, 3) == 400
assert cheapest_path(3, [(0,1,1),(1,2,1),(0,2,5)], 0, 2, 1) == 5
assert cheapest_path(3, [(0,1,1),(1,2,1),(0,2,5)], 0, 2, 2) == 2
assert cheapest_path(3, [(0,1,5)], 0, 2, 5) == -1
assert cheapest_path(3, [], 1, 1, 0) == 0
""",
    },
    {
        "id": "exec-sliding-median",
        "category": "coding",
        "max_tokens": 2048,
        "prompt": (
            "Write a Python function `sliding_window_median(nums: list[int], k: int) -> list[float]` "
            "in a single ```python``` block returning the median of every contiguous window of length `k` "
            "in O(n log k) time (for even `k`, return the average of the two middle elements as float)."
        ),
        "tests": """
assert sliding_window_median([1, 3, -1, -3, 5, 3, 6, 7], 3) == [1.0, -1.0, -1.0, 3.0, 5.0, 6.0]
assert sliding_window_median([1, 2, 3, 4, 2, 3, 1, 4, 2], 4) == [2.5, 2.5, 3.0, 2.5, 2.5, 2.5]
assert sliding_window_median([5, 5, 5, 5], 2) == [5.0, 5.0, 5.0]
assert sliding_window_median([10], 1) == [10.0]
res = sliding_window_median(list(range(2000)), 50)
assert len(res) == 1951 and res[0] == 24.5 and res[-1] == 1974.5
""",
    },
    {
        "id": "exec-trie-wildcard",
        "category": "coding",
        "max_tokens": 2048,
        "prompt": (
            "Write a Python class `WildcardTrie` in a single ```python``` block with:\n"
            "- `insert(word: str)`: inserts lowercase ASCII word.\n"
            "- `search(pattern: str) -> bool`: returns True iff any inserted word matches `pattern`, where `?` matches any single char and `*` matches zero or more chars.\n"
            "- `count_prefix(prefix: str) -> int`: returns number of distinct inserted words starting with `prefix`."
        ),
        "tests": """
wt = WildcardTrie()
for w in ["apple", "app", "apricot", "banana", "band", "app"]:
    wt.insert(w)
assert wt.count_prefix("app") == 2
assert wt.count_prefix("ap") == 3
assert wt.count_prefix("ban") == 2
assert wt.count_prefix("z") == 0
assert wt.search("a?p") is True
assert wt.search("a?pl?") is True
assert wt.search("a*t") is True
assert wt.search("b*d") is True
assert wt.search("b*z") is False
assert wt.search("*n*") is True
assert wt.search("?????") is True
""",
    },
    {
        "id": "exec-rate-limiter",
        "category": "coding",
        "max_tokens": 2048,
        "prompt": (
            "Write a Python class `TokenBucketLimiter(rate: float, capacity: float, clock=time.monotonic)` "
            "in a single ```python``` block. Starts full (`tokens = capacity`).\n"
            "Methods:\n"
            "- `allow(cost: float = 1.0) -> bool`: refills `rate * elapsed` tokens capped at `capacity`. "
            "If `tokens >= cost`, subtracts `cost` and returns True; else returns False without consuming tokens.\n"
            "- `wait_time(cost: float = 1.0) -> float`: returns seconds until `cost` tokens would be available "
            "(`0.0` if available now; `float('inf')` if `cost > capacity` or (`rate <= 0` and `tokens < cost`))."
        ),
        "tests": """
t = [0.0]
lim = TokenBucketLimiter(rate=2.0, capacity=5.0, clock=lambda: t[0])
assert lim.allow(3.0) is True
assert lim.allow(3.0) is False
assert abs(lim.wait_time(3.0) - 0.5) < 1e-9
t[0] = 0.5
assert lim.allow(3.0) is True
assert abs(lim.wait_time(1.0) - 0.5) < 1e-9
t[0] = 100.0
assert lim.allow(5.0) is True
assert lim.allow(0.1) is False
assert lim.wait_time(6.0) == float("inf")
""",
    },
    {
        "id": "exec-min-window-subseq",
        "category": "coding",
        "max_tokens": 2048,
        "prompt": (
            "Write a Python function `min_window_subseq(s: str, t: str) -> str` in a single ```python``` block "
            "returning the shortest contiguous substring of `s` that contains `t` as a subsequence "
            "(if tied in length, return the leftmost one; if none exists, return `\"\"`)."
        ),
        "tests": """
assert min_window_subseq("abcdebdde", "bde") == "bcde"
assert min_window_subseq("jmeqksfrsdcmsiwvaovztaqenprpvnbstl", "u") == ""
assert min_window_subseq("fgrqsqsnodwmxzkzxwqegkndaa", "fnok") == "fgrqsqsnodwmxzk"
assert min_window_subseq("cnhczmccqouqadqtmjjzl", "mm") == "mccqouqadqtm"
assert min_window_subseq("aaa", "aa") == "aa"
""",
    },
]

# ---------------------------------------------------------------------------
# Bucket 4: Hard Multi-Step Math & Logic (14 verified competition-level problems)
# Every single answer is programmatically double-checked in self_check_suite()!
# ---------------------------------------------------------------------------
HARD_MATH_TASKS: list[dict[str, Any]] = [
    {
        "id": "math-mod-power",
        "category": "hard_math",
        "max_tokens": 3072,
        "prompt": (
            "Find the remainder when $7^{2026} + 13^{2026}$ is divided by $100$. "
            "Put your final integer answer inside \\boxed{...}."
        ),
        "answer": "58",
    },
    {
        "id": "math-bounded-stars",
        "category": "hard_math",
        "max_tokens": 3072,
        "prompt": (
            "How many integer solutions $(x_1, x_2, x_3, x_4)$ satisfy "
            "$x_1 + x_2 + x_3 + x_4 = 20$ with $0 \\le x_i \\le 7$ for all $i=1,2,3,4$? "
            "Put your final integer answer inside \\boxed{...}."
        ),
        "answer": "161",
    },
    {
        "id": "math-markov-hh",
        "category": "hard_math",
        "max_tokens": 3072,
        "prompt": (
            "A biased coin lands Heads with probability $2/3$ and Tails with probability $1/3$. "
            "What is the expected number of flips until you see the pattern `HTH`? "
            "Express your answer as a reduced fraction $p/q$ and give $p + q$ inside \\boxed{...}."
        ),
        "answer": "37",  # E[HTH] = 33/4 -> 33 + 4 = 37
    },
    {
        "id": "math-derange-fixed",
        "category": "hard_math",
        "max_tokens": 3072,
        "prompt": (
            "How many permutations of $\\{1,2,3,4,5,6,7\\}$ have at least one fixed point "
            "AND do NOT map $1 \\mapsto 1$? "
            "Put your final integer answer inside \\boxed{...}."
        ),
        "answer": "2466",
    },
    {
        "id": "math-lattice-avoid",
        "category": "hard_math",
        "max_tokens": 3072,
        "prompt": (
            "How many shortest lattice paths from $(0,0)$ to $(6,6)$ moving only Right or Up "
            "avoid BOTH $(2,2)$ and $(4,4)$? "
            "Put your final integer answer inside \\boxed{...}."
        ),
        "answer": "300",
    },
    {
        "id": "math-crt-system",
        "category": "hard_math",
        "max_tokens": 3072,
        "prompt": (
            "Find the smallest positive integer $n$ such that:\n"
            "$n \\equiv 4 \\pmod{7}$, $n \\equiv 7 \\pmod{11}$, and $n \\equiv 9 \\pmod{13}$.\n"
            "Put your final integer answer inside \\boxed{...}."
        ),
        "answer": "711",
    },
    {
        "id": "math-diophantine-rec",
        "category": "hard_math",
        "max_tokens": 3072,
        "prompt": (
            "Find the number of ordered pairs of positive integers $(a, b)$ such that "
            "$\\frac{1}{a} + \\frac{1}{b} = \\frac{1}{36}$. "
            "Put your final integer answer inside \\boxed{...}."
        ),
        "answer": "25",
    },
    {
        "id": "math-poly-roots",
        "category": "hard_math",
        "max_tokens": 3072,
        "prompt": (
            "Let $r_1, r_2, r_3$ be the roots of $x^3 - 5x^2 + 7x - 2 = 0$. "
            "Compute $r_1^4 + r_2^4 + r_3^4$. "
            "Put your final integer answer inside \\boxed{...}."
        ),
        "answer": "63",
    },
    {
        "id": "math-urn-bayes",
        "category": "hard_math",
        "max_tokens": 3072,
        "prompt": (
            "There are 3 urns: Urn A has 4 red and 2 blue balls, Urn B has 3 red and 3 blue balls, "
            "and Urn C has 1 red and 5 blue balls. One urn is chosen uniformly at random, and two balls are drawn "
            "WITHOUT replacement from it. Both balls are red. What is the probability that the chosen urn was Urn A? "
            "Express as a reduced fraction $p/q$ and put $p + q$ inside \\boxed{...}."
        ),
        "answer": "5",
    },
    {
        "id": "math-recurrence-tiling",
        "category": "hard_math",
        "max_tokens": 3072,
        "prompt": (
            "How many ways can a $3 \\times 8$ rectangle be completely tiled with $1 \\times 2$ dominoes? "
            "Put your final integer answer inside \\boxed{...}."
        ),
        "answer": "153",
    },
    {
        "id": "math-divisors-lcm",
        "category": "hard_math",
        "max_tokens": 3072,
        "prompt": (
            "How many ordered pairs of positive integers $(a, b)$ satisfy $\\operatorname{lcm}(a, b) = 2^4 \\cdot 3^3 \\cdot 5^2$? "
            "Put your final integer answer inside \\boxed{...}."
        ),
        "answer": "315",
    },
    {
        "id": "math-sum-floor",
        "category": "hard_math",
        "max_tokens": 3072,
        "prompt": (
            "Compute $\\sum_{k=1}^{40} \\left\\lfloor \\frac{k^2}{7} \\right\\rfloor$. "
            "Put your final integer answer inside \\boxed{...}."
        ),
        "answer": "3151",
    },
    {
        "id": "math-logic-knights",
        "category": "hard_math",
        "max_tokens": 3072,
        "prompt": (
            "Five people A, B, C, D, E sit in a row (positions 1 to 5 from left to right). "
            "1) A is not at either end. "
            "2) B sits immediately to the left of C. "
            "3) D sits somewhere to the right of A, and there is exactly one person between A and D. "
            "4) E is not adjacent to B. "
            "5) C is not at position 5. "
            "What is the 5-letter string of positions 1 to 5 (e.g., ABCDE)? Put it inside \\boxed{...}."
        ),
        "answer": "BCAED",
    },
    {
        "id": "math-graph-walks",
        "category": "hard_math",
        "max_tokens": 3072,
        "prompt": (
            "A bug starts at vertex $v_1$ of a complete graph $K_5$ (5 vertices, every pair connected by an edge). "
            "Each step, it moves to one of the 4 other vertices. How many distinct walks of length 6 start AND end at $v_1$? "
            "Put your final integer answer inside \\boxed{...}."
        ),
        "answer": "820",
    },
]

# ---------------------------------------------------------------------------
# Strictly Disjoint Calibration Set (32 prompts — ZERO overlap with EVAL_SUITE!)
# Used ONLY to identify RTAQ termination experts & Routes-of-Reasoning steering vectors.
# ---------------------------------------------------------------------------
CALIB_PROMPTS: list[dict[str, Any]] = [
    # 10 Math/Logic calibration prompts
    {"id": "cal-m01", "domain": "math", "prompt": "Find the remainder when 3^100 is divided by 17. Put your answer in \\boxed{...}."},
    {"id": "cal-m02", "domain": "math", "prompt": "How many positive integers <= 500 are divisible by 3 or 5 but not 15? Put your answer in \\boxed{...}."},
    {"id": "cal-m03", "domain": "math", "prompt": "A fair 6-sided die is rolled until a 6 appears. What is the expected number of rolls given that all rolls before the 6 are even? Put your answer in \\boxed{...}."},
    {"id": "cal-m04", "domain": "math", "prompt": "How many ways can 12 identical apples be distributed to 3 kids if each kid gets at least 2 and at most 6? Put your answer in \\boxed{...}."},
    {"id": "cal-m05", "domain": "math", "prompt": "Find the sum of all positive divisors of 360. Put your answer in \\boxed{...}."},
    {"id": "cal-m06", "domain": "math", "prompt": "In how many ways can the letters of MISSISSIPPI be arranged so no two S's are adjacent? Put your answer in \\boxed{...}."},
    {"id": "cal-m07", "domain": "math", "prompt": "Solve x^2 - 7x + 11 = 1 over the integers and sum all solutions. Put your answer in \\boxed{...}."},
    {"id": "cal-m08", "domain": "math", "prompt": "A triangle has sides 13, 14, 15. Find its inradius. Put your answer in \\boxed{...}."},
    {"id": "cal-m09", "domain": "math", "prompt": "Find the smallest positive integer with exactly 12 positive divisors. Put your answer in \\boxed{...}."},
    {"id": "cal-m10", "domain": "math", "prompt": "Two trains 180 km apart head toward each other at 40 km/h and 50 km/h. A fly flies back and forth at 75 km/h until they meet. How many km does the fly travel? Put your answer in \\boxed{...}."},
    # 10 Coding calibration prompts
    {"id": "cal-c01", "domain": "code", "prompt": "Write a Python function to detect whether an undirected graph is bipartite using BFS."},
    {"id": "cal-c02", "domain": "code", "prompt": "Implement a Python function that finds the longest palindromic substring in O(n^2) time."},
    {"id": "cal-c03", "domain": "code", "prompt": "Write a thread-safe bounded blocking queue in Python using threading.Condition."},
    {"id": "cal-c04", "domain": "code", "prompt": "Implement a Python generator that performs an iterative in-order traversal of a binary tree."},
    {"id": "cal-c05", "domain": "code", "prompt": "Write a Python function to compute the edit distance (Levenshtein) between two strings using O(min(m, n)) space."},
    {"id": "cal-c06", "domain": "code", "prompt": "Implement a disjoint-set union (Union-Find) data structure with path compression and union by rank in Python."},
    {"id": "cal-c07", "domain": "code", "prompt": "Write a Python decorator `retry(max_attempts, backoff_s)` with exponential backoff."},
    {"id": "cal-c08", "domain": "code", "prompt": "Write a Python function to serialize and deserialize a binary tree to/from a compact string."},
    {"id": "cal-c09", "domain": "code", "prompt": "Implement merge sort on a singly linked list in Python in O(n log n) time and O(1) extra space."},
    {"id": "cal-c10", "domain": "code", "prompt": "Write a Python function that finds all strongly connected components of a directed graph using Tarjan's algorithm."},
    # 6 Chat calibration prompts
    {"id": "cal-h01", "domain": "chat", "prompt": "Explain why the sky is blue during the day and orange at sunset in one short paragraph."},
    {"id": "cal-h02", "domain": "chat", "prompt": "Give 4 tips for conducting a productive 1-on-1 meeting with a software engineer."},
    {"id": "cal-h03", "domain": "chat", "prompt": "What is the difference between a process and a thread in Linux?"},
    {"id": "cal-h04", "domain": "chat", "prompt": "Write a brief thank-you note to a colleague who helped debug a production outage late at night."},
    {"id": "cal-h05", "domain": "chat", "prompt": "Explain git rebase vs git merge and when you should prefer each."},
    {"id": "cal-h06", "domain": "chat", "prompt": "Recommend a simple 20-minute bodyweight workout that requires zero equipment."},
    # 6 Reasoning/Systems calibration prompts
    {"id": "cal-s01", "domain": "sys", "prompt": "Why does false sharing hurt multi-threaded C++ performance and how do you fix it?"},
    {"id": "cal-s02", "domain": "sys", "prompt": "A Redis cluster shows rising p99 latency every 15 minutes for 2 seconds. List the 3 most likely causes."},
    {"id": "cal-s03", "domain": "sys", "prompt": "Explain why B-trees are preferred over red-black trees for on-disk database indexes."},
    {"id": "cal-s04", "domain": "sys", "prompt": "You have 8 identical-looking balls and 1 is heavier. Using a balance scale only twice, how do you find the heavy ball?"},
    {"id": "cal-s05", "domain": "sys", "prompt": "Why can HTTPS still leak which domain you are visiting unless ECH is enabled?"},
    {"id": "cal-s06", "domain": "sys", "prompt": "Explain how copy-on-write fork() interacts with huge allocations in Linux."},
]


def load_tool_tasks(tools_jsonl: str = "benchmarks/tools.jsonl") -> list[dict[str, Any]]:
    p = Path(tools_jsonl)
    if not p.exists():
        return []
    out = []
    for line in p.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        d = json.loads(line)
        d["category"] = "tools"
        d["max_tokens"] = max(int(d.get("max_tokens", 512)), 1024)
        out.append(d)
    return out


# ---------------------------------------------------------------------------
# Objective Automated Graders
# ---------------------------------------------------------------------------
def extract_python_code(text: str) -> str:
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    if blocks:
        # Prefer the longest code block (avoids tiny usage snippets)
        return max(blocks, key=len)
    return text


def grade_coding(task: dict[str, Any], content: str) -> tuple[bool, str]:
    if not content or not content.strip():
        return False, "empty_content"
    code = extract_python_code(content)
    for bad in task.get("forbid", []):
        if bad in code:
            return False, f"forbidden:{bad}"
    harness = f"import time, math, heapq, collections, bisect, itertools\n{code}\n\n# --- TESTS ---\n{task['tests']}\nprint('__ALL_PASS__')\n"
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as fp:
        fp.write(harness)
        tmp_path = fp.name
    try:
        proc = subprocess.run(
            [sys.executable, tmp_path],
            capture_output=True, text=True, timeout=10,
        )
        if proc.returncode == 0 and "__ALL_PASS__" in proc.stdout:
            return True, "ok"
        err = (proc.stderr or proc.stdout).strip().splitlines()
        return False, (err[-1] if err else f"rc={proc.returncode}")[:120]
    except subprocess.TimeoutExpired:
        return False, "timeout"
    finally:
        Path(tmp_path).unlink(missing_ok=True)


def extract_boxed_answer(text: str) -> str:
    if not text:
        return ""
    # Find last \boxed{...} supporting simple nested braces
    matches = []
    i = 0
    while True:
        idx = text.find("\\boxed{", i)
        if idx < 0:
            break
        depth = 0
        j = idx + 7
        while j < len(text):
            if text[j] == "{":
                depth += 1
            elif text[j] == "}":
                if depth == 0:
                    matches.append(text[idx + 7:j].strip())
                    break
                depth -= 1
            j += 1
        i = idx + 7
    if matches:
        ans = matches[-1]
        ans = ans.replace("\\text{", "").replace("\\mathrm{", "").replace("}", "").replace("$", "").replace(",", "").strip()
        return ans
    # Fallback: last bold or final line token
    m = re.findall(r"\b([A-E]{5}|\d+)\b", text)
    return m[-1] if m else ""


def grade_hard_math(task: dict[str, Any], content: str) -> tuple[bool, str]:
    got = extract_boxed_answer(content)
    want = str(task["answer"]).strip()
    ok = (got.upper() == want.upper())
    return ok, f"got={got!r} want={want!r}"


def grade_tool(task: dict[str, Any], tool_calls: list[dict[str, Any]], content: str = "") -> tuple[bool, str]:
    expect = task.get("expect_tool")
    req_args = task.get("required_args") or []
    if expect is None:
        if not tool_calls and bool((content or "").strip()):
            return True, "ok_no_tool"
        return False, f"unexpected_tool_or_empty:n_calls={len(tool_calls)}"
    if not tool_calls:
        return False, "no_tool_calls"
    for tc in tool_calls:
        fn = tc.get("function") if isinstance(tc.get("function"), dict) else tc
        name = fn.get("name", "")
        raw_args = fn.get("arguments", "")
        try:
            args = json.loads(raw_args) if isinstance(raw_args, str) else (raw_args or {})
        except Exception:
            continue
        if not isinstance(args, dict):
            continue
        if name != expect:
            continue
        if all(k in args and args[k] not in (None, "") for k in req_args):
            return True, "ok"
    return False, f"mismatch:{tool_calls}"


def self_check_ground_truth() -> None:
    """Programmatically verify ALL 14 hard_math ground-truth answers before any GPU run!"""
    from fractions import Fraction
    from itertools import permutations

    # 1. 7^2026 + 13^2026 mod 100
    a1 = (pow(7, 2026, 100) + pow(13, 2026, 100)) % 100
    assert str(a1) == HARD_MATH_TASKS[0]["answer"], f"m1 {a1}"

    # 2. x1+x2+x3+x4=20, 0<=xi<=7
    a2 = sum(1 for x1 in range(8) for x2 in range(8) for x3 in range(8) if 0 <= 20 - x1 - x2 - x3 <= 7)
    assert str(a2) == HARD_MATH_TASKS[1]["answer"], f"m2 {a2}"

    # 3. E[HTH] with p=2/3, q=1/3
    # States: S0 (empty), S1 (H), S2 (HT), S3 (HTH=0)
    # E0 = 1 + p*E1 + q*E0 -> p*E0 = 1 + p*E1 -> E0 = 1/p + E1
    # E1 = 1 + p*E1 + q*E2 -> q*E1 = 1 + q*E2 -> E1 = 1/q + E2
    # E2 = 1 + p*0  + q*E0 -> E2 = 1 + q*E0
    # E0 = 1/p + 1/q + 1 + q*E0 -> p*E0 = 1/p + 1/q + 1 = 3/2 + 3 + 1 = 11/2 -> E0 = 33/4!
    p, q = Fraction(2, 3), Fraction(1, 3)
    e0 = (1 / p + 1 / q + 1) / p
    a3 = e0.numerator + e0.denominator
    assert e0 == Fraction(33, 4) and str(a3) == HARD_MATH_TASKS[2]["answer"], f"m3 e0={e0} sum={a3}"

    # 4. Permutations of 1..7 with >=1 fixed point and p(1)!=1
    a4 = sum(1 for perm in permutations(range(1, 8)) if perm[0] != 1 and any(perm[i] == i + 1 for i in range(7)))
    assert str(a4) == HARD_MATH_TASKS[3]["answer"], f"m4 {a4}"

    # 5. Lattice (0,0)->(6,6) avoiding (2,2) and (4,4)
    c = math.comb
    a5 = c(12, 6) - c(4, 2) * c(8, 4) - c(8, 4) * c(4, 2) + c(4, 2) * c(4, 2) * c(4, 2)
    assert str(a5) == HARD_MATH_TASKS[4]["answer"], f"m5 {a5}"

    # 6. CRT
    a6 = next(n for n in range(1, 10000) if n % 7 == 4 and n % 11 == 7 and n % 13 == 9)
    assert str(a6) == HARD_MATH_TASKS[5]["answer"], f"m6 {a6}"

    # 7. 1/a + 1/b = 1/36 -> (a-36)(b-36) = 36^2 = 2^4 * 3^4 -> 5*5 = 25
    a7 = sum(1 for d in range(1, 36 * 36 + 1) if (36 * 36) % d == 0)
    assert str(a7) == HARD_MATH_TASKS[6]["answer"], f"m7 {a7}"

    # 8. Newton sums for x^3 - 5x^2 + 7x - 2 = 0
    p1 = 5
    p2 = 5 * p1 - 2 * 7
    p3 = 5 * p2 - 7 * p1 + 3 * 2
    p4 = 5 * p3 - 7 * p2 + 2 * p1
    assert str(p4) == HARD_MATH_TASKS[7]["answer"], f"m8 {p4}"

    # 9. Bayes urns: P(RR|A)=4*3/30=12/30, P(RR|B)=3*2/30=6/30, P(RR|C)=0 -> 12/(12+6)=2/3 -> 2+3=5
    pa = Fraction(12, 30) / (Fraction(12, 30) + Fraction(6, 30) + 0)
    a9 = pa.numerator + pa.denominator
    assert str(a9) == HARD_MATH_TASKS[8]["answer"], f"m9 {a9}"

    # 10. 3x8 domino tilings: f(0)=1, f(2)=3, f(2k) = 4*f(2k-2) - f(2k-4)
    f = [1, 3]
    for _ in range(3):
        f.append(4 * f[-1] - f[-2])
    assert str(f[4]) == HARD_MATH_TASKS[9]["answer"], f"m10 {f[4]}"

    # 11. lcm(a,b) = 2^4 * 3^3 * 5^2 -> (2*4+1)*(2*3+1)*(2*2+1) = 9*7*5 = 315
    a11 = (2 * 4 + 1) * (2 * 3 + 1) * (2 * 2 + 1)
    assert str(a11) == HARD_MATH_TASKS[10]["answer"], f"m11 {a11}"

    # 12. sum_{k=1}^{40} floor(k^2 / 7)
    a12 = sum((k * k) // 7 for k in range(1, 41))
    assert str(a12) == HARD_MATH_TASKS[11]["answer"], f"m12 {a12}"

    # 13. Logic seating
    sols = []
    for perm in permutations("ABCDE"):
        p_idx = {ch: i + 1 for i, ch in enumerate(perm)}
        if p_idx["A"] in (1, 5): continue
        if p_idx["B"] + 1 != p_idx["C"]: continue
        if p_idx["D"] != p_idx["A"] + 2: continue
        if abs(p_idx["E"] - p_idx["B"]) == 1: continue
        if p_idx["C"] == 5: continue
        sols.append("".join(perm))
    assert sols == [HARD_MATH_TASKS[12]["answer"]], f"m13 {sols}"

    # 14. Closed walks of length 6 on K5: (4^6 + 4*(-1)^6) / 5 = (4096 + 4) / 5 = 820
    a14 = (4**6 + 4 * ((-1)**6)) // 5
    assert str(a14) == HARD_MATH_TASKS[13]["answer"], f"m14 {a14}"
    print(f"ALL 14 HARD_MATH ground-truth answers verified! (m3 fixed to {a3}: E[HTH]=33/4 -> 33+4=37)")


if __name__ == "__main__":
    self_check_ground_truth()
