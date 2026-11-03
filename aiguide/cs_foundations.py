"""Computer science foundations for AI engineers (chapter: Computer Science Foundations for AI Engineers).

Wherever possible the chapter measures quantities that do not depend on the machine: comparisons, FLOPs, probes,
distance computations, bytes, rows, duplicate charges. Wall-clock experiments (memory access, arithmetic intensity,
threads, processes, asyncio, SQL indexes) are reported as measured on the author's machine; their tests assert only
ratios and directions, which hold on any ordinary computer. Requires numpy; everything else is the standard library.
"""
import asyncio
import json
import math
import random
import sqlite3
import struct
import subprocess
import sys
import threading
import time
import zlib
from collections import Counter, defaultdict
from functools import reduce


# ---------------------------------------------- listings
def chain_flops(dims, order):
    """FLOPs of a matrix chain A1..An (A_i is dims[i-1] x
    dims[i]) multiplied in the given nested order, e.g.
    ((0, 1), 2); one multiply-add counts as 2 FLOPs."""
    def go(t):
        if isinstance(t, int):
            return dims[t], dims[t + 1], 0
        (r, k, a), (_, c, b) = go(t[0]), go(t[1])
        return r, c, a + b + 2 * r * k * c
    return go(order)[2]


class ChainedHash:
    """Hash table with separate chaining; counts the keys
    compared during each lookup."""
    def __init__(self, m):
        self.buckets = [[] for _ in range(m)]
        self.probes = 0

    def add(self, key):
        self.buckets[hash(key) % len(self.buckets)].append(key)

    def __contains__(self, key):
        for k in self.buckets[hash(key) % len(self.buckets)]:
            self.probes += 1
            if k == key:
                return True
        return False


def amdahl(p, n):
    """Speedup with n workers when a fraction p of the work
    parallelizes perfectly and the rest stays serial."""
    return 1 / ((1 - p) + p / n)


def word_count(docs, combine=False):
    """MapReduce word count; returns the counts and the
    number of (key, value) pairs sent through the shuffle."""
    mapped = []
    for doc in docs:                              # map
        pairs = [(w, 1) for w in doc.split()]
        if combine:                               # combiner
            pairs = list(Counter(w for w, _ in pairs).items())
        mapped += pairs
    groups = defaultdict(list)
    for w, c in mapped:                           # shuffle
        groups[w].append(c)
    counts = {w: sum(cs) for w, cs in groups.items()}  # reduce
    return counts, len(mapped)


def pay(server, key, amount):
    """Server side of a payment: a request carrying an
    idempotency key already seen is not charged again."""
    if key is not None and key in server["seen"]:
        return server["seen"][key]
    server["charges"].append(amount)
    receipt = len(server["charges"])
    if key is not None:
        server["seen"][key] = receipt
    return receipt


# ---------------------------------------------- helpers
class Counted:
    """An integer that counts its comparisons and hashes (class-level counters)."""
    eq = lt = hashes = 0

    def __init__(self, v):
        self.v = v

    def __eq__(self, o):
        Counted.eq += 1
        return self.v == o.v

    def __lt__(self, o):
        Counted.lt += 1
        return self.v < o.v

    def __hash__(self):
        Counted.hashes += 1
        return hash(self.v)

    @classmethod
    def reset(cls):
        cls.eq = cls.lt = cls.hashes = 0


def best_time(f, repeat: int = 5) -> float:
    best = float("inf")
    for _ in range(repeat):
        t0 = time.perf_counter()
        f()
        best = min(best, time.perf_counter() - t0)
    return best


# ---------------------------------------------- 1. complexity
def dedup_counts(n: int = 2000, seed: int = 0) -> dict:
    """Removing duplicates from n distinct values: membership in a list compares with every kept element, a set hashes
    once per lookup. Exact operation counts."""
    vals = [Counted(v) for v in random.Random(seed).sample(range(10 * n), n)]
    Counted.reset()
    kept = []
    for v in vals:
        if v not in kept:
            kept.append(v)
    list_eq = Counted.eq
    Counted.reset()
    seen, out = set(), []
    for v in vals:
        if v not in seen:
            seen.add(v)
            out.append(v)
    return {"list_eq": list_eq, "set_hashes": Counted.hashes, "set_eq": Counted.eq}


def dedup_timing(sizes=(1000, 2000, 4000, 8000), seed: int = 0) -> dict:
    """Seconds (best of 3) to deduplicate n distinct integers with a list and with a set."""
    out = {}
    for n in sizes:
        vals = random.Random(seed).sample(range(10 * n), n)

        def with_list():
            kept = []
            for v in vals:
                if v not in kept:
                    kept.append(v)

        def with_set():
            seen = set()
            for v in vals:
                if v not in seen:
                    seen.add(v)
        out[n] = (best_time(with_list, 3), best_time(with_set, 3))
    return out


def matvec_timing(n: int = 2000, seed: int = 0) -> dict:
    """(A B) x against A (B x) with n x n matrices: FLOPs and measured seconds."""
    import numpy as np
    rng = np.random.default_rng(seed)
    A, B, x = rng.standard_normal((n, n)), rng.standard_normal((n, n)), rng.standard_normal(n)
    left = best_time(lambda: (A @ B) @ x, 3)
    right = best_time(lambda: A @ (B @ x), 3)
    same = float(np.max(np.abs((A @ B) @ x - A @ (B @ x))))
    return {"flops_left": 2 * n ** 3 + 2 * n ** 2, "flops_right": 4 * n ** 2, "t_left": left, "t_right": right,
            "max_diff": same}


# ---------------------------------------------- 2. data structures
def hash_probes(n: int = 20000, loads=(0.5, 1, 2, 4), seed: int = 0) -> dict:
    """Mean keys compared per successful lookup against 1 + (n - 1) / (2 m), and per unsuccessful lookup against n / m.
    Keys are random 60-bit integers, so Python's integer hash spreads them evenly."""
    rng = random.Random(seed)
    keys = rng.sample(range(2 ** 60), 2 * n)
    present, absent = keys[:n], keys[n:]
    out = {}
    for a in loads:
        m = int(n / a)
        t = ChainedHash(m)
        for k in present:
            t.add(k)
        t.probes = 0
        assert all(k in t for k in present)
        hit = t.probes / n
        t.probes = 0
        assert not any(k in t for k in absent)
        miss = t.probes / n
        out[a] = {"hit": hit, "hit_formula": 1 + (n - 1) / (2 * m), "miss": miss, "miss_formula": n / m}
    return out


def topk_comparisons(n: int = 100000, k: int = 10, seed: int = 0) -> dict:
    """Comparisons made by heapq.nlargest against sorting everything, on n distinct values."""
    import heapq
    vals = [Counted(v) for v in random.Random(seed).sample(range(10 * n), n)]
    Counted.reset()
    top_heap = heapq.nlargest(k, vals)
    heap_lt = Counted.lt
    Counted.reset()
    top_sort = sorted(vals, reverse=True)[:k]
    sort_lt = Counted.lt
    assert [v.v for v in top_heap] == [v.v for v in top_sort]
    return {"heap": heap_lt, "sort": sort_lt, "n_log2_n": n * math.log2(n)}


class KDTree:
    """A k-d tree (median split, cycling axes) with an exact nearest-neighbor search that counts distance computations."""

    def __init__(self, points):
        self.p = points
        self.root = self._build(list(range(len(points))), 0)

    def _build(self, idx, depth):
        if not idx:
            return None
        axis = depth % len(self.p[0])
        idx.sort(key=lambda i: self.p[i][axis])
        mid = len(idx) // 2
        return (idx[mid], axis, self._build(idx[:mid], depth + 1), self._build(idx[mid + 1:], depth + 1))

    def nearest(self, q):
        best = [float("inf"), -1]
        count = [0]

        def visit(node):
            if node is None:
                return
            i, axis, left, right = node
            count[0] += 1
            d = sum((a - b) ** 2 for a, b in zip(self.p[i], q))
            if d < best[0]:
                best[:] = [d, i]
            diff = q[axis] - self.p[i][axis]
            near, far = (left, right) if diff < 0 else (right, left)
            visit(near)
            if diff * diff < best[0]:
                visit(far)
        visit(self.root)
        return best[1], count[0]


def kdtree_experiment(n: int = 20000, dims=(2, 4, 8, 16, 32), queries: int = 100, seed: int = 0) -> dict:
    """Mean share of the n points whose distance an exact k-d tree search computes, as the dimension grows."""
    out = {}
    for d in dims:
        rng = random.Random(seed + d)
        pts = [[rng.random() for _ in range(d)] for _ in range(n)]
        tree = KDTree(pts)
        total = 0
        for _ in range(queries):
            q = [rng.random() for _ in range(d)]
            i, c = tree.nearest(q)
            brute = min(range(n), key=lambda j: sum((a - b) ** 2 for a, b in zip(pts[j], q)))
            assert i == brute
            total += c
        out[d] = total / (queries * n)
    return out


# ---------------------------------------------- 3. memory hierarchy
def access_pattern(sizes=(2 ** 12, 2 ** 15, 2 ** 18, 2 ** 21, 2 ** 24), seed: int = 0) -> dict:
    """Nanoseconds per element to sum an array of float64 in order and through a random permutation."""
    import numpy as np
    rng = np.random.default_rng(seed)
    out = {}
    for n in sizes:
        a = rng.standard_normal(n)
        perm = rng.permutation(n)
        seq = np.arange(n)
        t_seq = best_time(lambda: a[seq].sum(), 3)
        t_rand = best_time(lambda: a[perm].sum(), 3)
        out[n] = (t_seq / n * 1e9, t_rand / n * 1e9)
    return out


def intensity_experiment(n_vec: int = 2 ** 24, n_mat: int = 1024, seed: int = 0) -> dict:
    """Measured GFLOP/s of y = a x + y (2 FLOPs per 24 bytes) and of an n x n matrix product (2 n^3 FLOPs over
    3 * 8 n^2 bytes)."""
    import numpy as np
    rng = np.random.default_rng(seed)
    x, y = rng.standard_normal(n_vec), rng.standard_normal(n_vec)
    A, B = rng.standard_normal((n_mat, n_mat)), rng.standard_normal((n_mat, n_mat))

    def axpy():
        np.multiply(x, 2.0, out=y)
        np.add(y, x, out=y)
    t_axpy = best_time(axpy, 5)
    t_mm = best_time(lambda: A @ B, 5)
    return {"axpy_gflops": 2 * n_vec / t_axpy / 1e9, "matmul_gflops": 2 * n_mat ** 3 / t_mm / 1e9,
            "axpy_intensity": 2 / 24, "matmul_intensity": 2 * n_mat ** 3 / (3 * 8 * n_mat ** 2)}


# ---------------------------------------------- 4. concurrency
def cpu_task(n: int = 3_000_000) -> int:
    s = 0
    for i in range(n):
        s += i * i % 7
    return s


def gil_experiment(workers: int = 4, n: int = 10_000_000) -> dict:
    """Wall-clock seconds for `workers` copies of a CPU-bound pure-Python task: one after another, in threads, and in
    separate interpreter processes started with subprocess."""
    t0 = time.perf_counter()
    for _ in range(workers):
        cpu_task(n)
    serial = time.perf_counter() - t0
    threads = [threading.Thread(target=cpu_task, args=(n,)) for _ in range(workers)]
    t0 = time.perf_counter()
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    threaded = time.perf_counter() - t0
    # the same function as cpu_task: a loop over globals at module level would run about twice as slowly
    code = f"def f(n):\n    s = 0\n    for i in range(n):\n        s += i * i % 7\n    return s\nf({n})\n"
    t0 = time.perf_counter()
    procs = [subprocess.Popen([sys.executable, "-c", code]) for _ in range(workers)]
    for p in procs:
        p.wait()
    processes = time.perf_counter() - t0
    t0 = time.perf_counter()
    subprocess.run([sys.executable, "-c", "pass"], check=True)
    startup = time.perf_counter() - t0
    return {"serial": serial, "threads": threaded, "processes": processes, "startup": startup}


def asyncio_experiment(tasks: int = 20, wait: float = 0.05) -> dict:
    """Seconds to complete `tasks` simulated I/O waits one after another and concurrently with asyncio."""
    async def one():
        await asyncio.sleep(wait)

    async def sequential():
        for _ in range(tasks):
            await one()

    async def concurrent():
        await asyncio.gather(*(one() for _ in range(tasks)))
    t0 = time.perf_counter()
    asyncio.run(sequential())
    seq = time.perf_counter() - t0
    t0 = time.perf_counter()
    asyncio.run(concurrent())
    return {"sequential": seq, "concurrent": time.perf_counter() - t0}


def zipf_docs(n_docs: int = 2000, words: int = 200, vocab: int = 5000, seed: int = 0) -> list[str]:
    """Synthetic documents whose word frequencies follow a Zipf law (word of rank r has weight 1 / r)."""
    rng = random.Random(seed)
    names = [f"w{i}" for i in range(vocab)]
    weights = [1 / (r + 1) for r in range(vocab)]
    return [" ".join(rng.choices(names, weights, k=words)) for _ in range(n_docs)]


def partition(word: str, reducers: int) -> int:
    """Stable partition function (Python's str hash changes between runs)."""
    return zlib.crc32(word.encode()) % reducers


def mapreduce_experiment(reducers: int = 8) -> dict:
    docs = zipf_docs()
    plain, shuffled = word_count(docs)
    combined, shuffled_c = word_count(docs, combine=True)
    truth = Counter(w for d in docs for w in d.split())
    load = Counter(partition(w, reducers) for w in plain)
    keys_per_reducer = sorted(load.values())
    pairs_per_reducer = Counter()
    for w, c in plain.items():
        pairs_per_reducer[partition(w, reducers)] += c
    return {"same": plain == combined == dict(truth), "pairs": shuffled, "pairs_combined": shuffled_c,
            "distinct": len(plain), "top_word": truth.most_common(1)[0],
            "reducer_pairs": sorted(pairs_per_reducer.values())}


# ---------------------------------------------- 5. distributed systems
def serialization_experiment(n: int = 100000, seed: int = 0) -> dict:
    """Bytes and round-trip error of n float64 values as JSON, as CSV with 6 significant digits, and as raw binary."""
    rng = random.Random(seed)
    xs = [rng.gauss(0, 1) for _ in range(n)]
    js = json.dumps(xs).encode()
    back = json.loads(js)
    csv6 = "\n".join(f"{x:.6g}" for x in xs).encode()
    back6 = [float(s) for s in csv6.split()]
    binary = struct.pack(f"<{n}d", *xs)
    back_b = list(struct.unpack(f"<{n}d", binary))
    rel = max(abs(a - b) / abs(a) for a, b in zip(xs, back6) if a != 0)
    return {"json_bytes": len(js), "json_exact": back == xs, "csv6_bytes": len(csv6), "csv6_max_rel_err": rel,
            "binary_bytes": len(binary), "binary_exact": back_b == xs}


def retry_experiment(requests: int = 10000, p_request: float = 0.05, p_response: float = 0.1, max_tries: int = 5,
                     seed: int = 0) -> dict:
    """Clients retry a payment until they receive a response. A request is lost before the server with probability
    p_request; the response is lost on the way back with probability p_response, after the server has charged.
    Count charges with and without an idempotency key."""
    out = {}
    for use_key in (False, True):
        rng = random.Random(seed)
        server = {"charges": [], "seen": {}}
        unanswered = 0
        for r in range(requests):
            key = f"order-{r}" if use_key else None
            for _ in range(max_tries):
                if rng.random() < p_request:
                    continue                          # lost before the server: nothing happens
                pay(server, key, 100)
                if rng.random() < p_response:
                    continue                          # charged, but the client never hears it
                break
            else:
                unanswered += 1
        out[use_key] = {"charges": len(server["charges"]), "unanswered": unanswered}
    q = (1 - p_request) * p_response                  # an attempt reaches the server but is not answered
    s = (1 - p_request) * (1 - p_response)            # an attempt is answered
    tries = sum((1 - s) ** t for t in range(max_tries))   # expected attempts per request, capped
    out["expected_charges_no_key"] = requests * (1 - p_request) * tries
    return out


# ---------------------------------------------- 6. SQL
def make_db(n_customers: int = 2000, n_events: int = 200000, seed: int = 0) -> sqlite3.Connection:
    rng = random.Random(seed)
    db = sqlite3.connect(":memory:")
    db.execute("CREATE TABLE events (id INTEGER PRIMARY KEY, customer INTEGER, day INTEGER, amount REAL)")
    db.executemany("INSERT INTO events (customer, day, amount) VALUES (?, ?, ?)",
                   ((rng.randrange(n_customers), rng.randrange(365), round(rng.uniform(1, 100), 2))
                    for _ in range(n_events)))
    db.execute("CREATE TABLE labels (customer INTEGER, day INTEGER, churned INTEGER)")
    db.executemany("INSERT INTO labels VALUES (?, ?, ?)",
                   ((c, 200 + rng.randrange(100), int(rng.random() < 0.2)) for c in range(n_customers)))
    db.commit()
    return db


def index_experiment(db: sqlite3.Connection, customer: int = 17, repeat: int = 200) -> dict:
    """Query plan and seconds per lookup of one customer's events, before and after creating an index."""
    q = "SELECT COUNT(*), SUM(amount) FROM events WHERE customer = ?"
    plan = lambda: " ".join(r[-1] for r in db.execute("EXPLAIN QUERY PLAN " + q, (customer,)))
    before_plan, before_ans = plan(), db.execute(q, (customer,)).fetchone()
    t_before = best_time(lambda: [db.execute(q, (customer,)).fetchone() for _ in range(repeat // 20)], 3) / (repeat // 20)
    db.execute("CREATE INDEX idx_events_customer ON events(customer)")
    after_plan, after_ans = plan(), db.execute(q, (customer,)).fetchone()
    t_after = best_time(lambda: [db.execute(q, (customer,)).fetchone() for _ in range(repeat)], 3) / repeat
    db.execute("DROP INDEX idx_events_customer")
    return {"plan_before": before_plan, "plan_after": after_plan, "same": before_ans == after_ans,
            "rows": before_ans[0], "t_before": t_before, "t_after": t_after}


POINT_IN_TIME = """
SELECT l.customer, l.day, l.churned,
       (SELECT SUM(e.amount) FROM events e
        WHERE e.customer = l.customer AND e.day < l.day) AS spend
FROM labels l"""

LEAKY = """
SELECT l.customer, l.day, l.churned,
       (SELECT SUM(e.amount) FROM events e
        WHERE e.customer = l.customer) AS spend
FROM labels l"""


def point_in_time_experiment(db: sqlite3.Connection) -> dict:
    """A feature "total spend" joined to each label: as of the label day, or over all events (leaking the future).
    Share of rows whose leaky value includes events on or after the label day."""
    db.execute("CREATE INDEX IF NOT EXISTS idx_events_customer ON events(customer)")
    ok = {(c, d): s for c, d, _, s in db.execute(POINT_IN_TIME)}
    bad = {(c, d): s for c, d, _, s in db.execute(LEAKY)}
    differ = sum(abs((bad[k] or 0) - (ok[k] or 0)) > 1e-9 for k in ok)
    future_share = sum(((bad[k] or 0) - (ok[k] or 0)) for k in ok) / sum((bad[k] or 0) for k in ok)
    return {"rows": len(ok), "rows_with_future": differ, "future_share_of_spend": future_share}
