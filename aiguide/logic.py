"""Knowledge representation and logical reasoning (chapter: Knowledge Representation and Logical Reasoning).

Every experiment has a known answer: entailment by enumerating all models (truth tables) is the reference for forward
chaining and DPLL; the transitive closure of a family tree has a closed-form size; decision tables are checked against
every input; the hierarchy-constrained classifier is simulated with a known noise model. Pure Python, numpy only for the
neuro-symbolic simulation.
"""
import itertools
import math
import random


# ---------------------------------------------- listings
def pl_true(f, model):
    """Truth value of a formula: a symbol (str) or a tuple
    ('not', a), ('and', a, b), ('or', a, b), ('implies', a, b)."""
    if isinstance(f, str):
        return model[f]
    op, *args = f
    v = [pl_true(a, model) for a in args]
    return {"not": lambda: not v[0], "and": lambda: v[0] and v[1],
            "or": lambda: v[0] or v[1],
            "implies": lambda: (not v[0]) or v[1]}[op]()


def tt_entails(kb, query, symbols):
    """KB |= query iff query is true in every model of KB."""
    for values in itertools.product([False, True], repeat=len(symbols)):
        model = dict(zip(symbols, values))
        if pl_true(kb, model) and not pl_true(query, model):
            return False
    return True


def dpll(clauses, assignment=None, stats=None):
    """Satisfiability of a CNF (list of sets of nonzero ints,
    -v = not v) by unit propagation and splitting."""
    assignment = dict(assignment or {})
    stats = stats if stats is not None else {"calls": 0}
    stats["calls"] += 1
    while True:                                  # unit propagation
        simplified, unit = [], None
        for c in clauses:
            if any(assignment.get(abs(l)) == (l > 0) for l in c):
                continue                         # clause satisfied
            rest = [l for l in c if abs(l) not in assignment]
            if not rest:
                return False, stats              # clause falsified
            if len(rest) == 1:
                unit = rest[0]
            simplified.append(rest)
        if unit is None:
            break
        assignment[abs(unit)] = unit > 0
    if not simplified:
        return True, stats
    v = abs(simplified[0][0])                    # split on a variable
    for value in (True, False):
        sat, _ = dpll(simplified, {**assignment, v: value}, stats)
        if sat:
            return True, stats
    return False, stats


def forward_chain(rules, facts, query):
    """Horn-clause forward chaining with an agenda. rules: list
    of (premises, conclusion). Returns (entailed, inferred, checks)."""
    count = [len(p) for p, _ in rules]
    uses = {}
    for i, (p, _) in enumerate(rules):
        for s in p:
            uses.setdefault(s, []).append(i)
    agenda, inferred, checks = list(facts), set(), 0
    while agenda:
        s = agenda.pop()
        if s in inferred:
            continue
        inferred.add(s)
        for i in uses.get(s, []):
            checks += 1
            count[i] -= 1
            if count[i] == 0:
                agenda.append(rules[i][1])
    return query in inferred, inferred, checks


def backward_chain(rules, facts, goal, path=frozenset(), stats=None):
    """Prove goal by working back through rules that conclude it."""
    stats = stats if stats is not None else {"goals": 0}
    stats["goals"] += 1
    if goal in facts:
        return True, stats
    for premises, conclusion in rules:
        if conclusion == goal and goal not in path:
            if all(backward_chain(rules, facts, p, path | {goal},
                                  stats)[0] for p in premises):
                return True, stats
    return False, stats


def unify(x, y, theta):
    """Most general unifier of two terms (variables start with
    '?'; compound terms are tuples), or None."""
    if theta is None:
        return None
    if x == y:
        return theta
    if isinstance(x, str) and x.startswith("?"):
        return unify_var(x, y, theta)
    if isinstance(y, str) and y.startswith("?"):
        return unify_var(y, x, theta)
    if isinstance(x, tuple) and isinstance(y, tuple) and len(x) == len(y):
        for a, b in zip(x, y):
            theta = unify(a, b, theta)
        return theta
    return None


def unify_var(v, t, theta):
    if v in theta:
        return unify(theta[v], t, theta)
    if isinstance(t, str) and t in theta:
        return unify(v, theta[t], theta)
    if occurs(v, t, theta):
        return None
    return {**theta, v: t}


def occurs(v, t, theta):
    if v == t:
        return True
    if isinstance(t, str) and t in theta:
        return occurs(v, theta[t], theta)
    return isinstance(t, tuple) and any(occurs(v, a, theta) for a in t)


def match(triples, pattern, binding=None):
    """All bindings of '?' variables for which every triple of the
    pattern is in the graph (a basic graph pattern)."""
    if not pattern:
        yield dict(binding or {})
        return
    first, rest = pattern[0], pattern[1:]
    for t in triples:
        b = unify(first, t, dict(binding or {}))
        if b is not None:
            yield from match(triples, rest, b)


# ---------------------------------------------- 1. propositional logic by hand
RAIN_KB = ("and", ("and", ("implies", "Mưa", "Ướt"), ("implies", "Ướt", "Trơn")), "Mưa")
RAIN_SYMBOLS = ["Mưa", "Ướt", "Trơn"]


def rain_example() -> dict:
    rows = list(itertools.product([False, True], repeat=3))
    kb_models = [r for r in rows if pl_true(RAIN_KB, dict(zip(RAIN_SYMBOLS, r)))]
    return {"rows": len(rows), "kb_models": kb_models, "entails_tron": tt_entails(RAIN_KB, "Trơn", RAIN_SYMBOLS),
            "entails_not_uot": tt_entails(RAIN_KB, ("not", "Ướt"), RAIN_SYMBOLS)}


# ---------------------------------------------- 1. random 3-SAT and the phase transition
def random_3sat(n: int, m: int, rng) -> list:
    return [{v if rng.random() < 0.5 else -v for v in rng.sample(range(1, n + 1), 3)} for _ in range(m)]


def brute_sat(clauses, n) -> bool:
    for values in itertools.product([False, True], repeat=n):
        if all(any(values[abs(l) - 1] == (l > 0) for l in c) for c in clauses):
            return True
    return False


def sat_phase(ns=(20, 40, 60), ratios=(2.0, 3.0, 4.0, 4.3, 5.0, 6.0, 8.0), instances: int = 50, seed: int = 0) -> dict:
    """Share of satisfiable random 3-SAT formulas and median DPLL calls by clause/variable ratio."""
    out = {}
    for n in ns:
        for r in ratios:
            rng = random.Random(seed + 1000 * n + int(100 * r))
            sats, calls = [], []
            for _ in range(instances):
                sat, st = dpll(random_3sat(n, round(r * n), rng))
                sats.append(sat)
                calls.append(st["calls"])
            calls.sort()
            out[(n, r)] = {"p_sat": sum(sats) / instances, "median_calls": calls[instances // 2]}
    return out


def dpll_vs_bruteforce(n: int = 12, ratio: float = 4.3, instances: int = 200, seed: int = 1) -> dict:
    """DPLL agrees with enumerating all 2^n assignments."""
    rng = random.Random(seed)
    agree = 0
    for _ in range(instances):
        cl = random_3sat(n, round(ratio * n), rng)
        agree += dpll(cl)[0] == brute_sat(cl, n)
    return {"agree": agree, "instances": instances, "assignments": 2 ** n}


# ---------------------------------------------- 3. forward and backward chaining
def random_horn(n_symbols: int, n_rules: int, n_facts: int, rng):
    syms = [f"p{i}" for i in range(n_symbols)]
    rules = []
    for _ in range(n_rules):
        k = rng.randint(1, 3)
        body = rng.sample(syms, k)
        head = rng.choice([s for s in syms if s not in body])
        rules.append((tuple(body), head))
    return syms, rules, rng.sample(syms, n_facts)


def horn_kb_formula(rules, facts):
    f = None
    parts = [s for s in facts]
    for body, head in rules:
        prem = body[0]
        for b in body[1:]:
            prem = ("and", prem, b)
        parts.append(("implies", prem, head))
    for p in parts:
        f = p if f is None else ("and", f, p)
    return f


def chaining_correctness(kbs: int = 30, n_symbols: int = 12, seed: int = 2) -> dict:
    """On random Horn knowledge bases, forward and backward chaining agree with truth-table entailment for every symbol."""
    rng = random.Random(seed)
    checked = agree_f = agree_b = 0
    for _ in range(kbs):
        syms, rules, facts = random_horn(n_symbols, 15, 3, rng)
        kb = horn_kb_formula(rules, facts)
        _, inferred, _ = forward_chain(rules, facts, None)
        for s in syms:
            truth = tt_entails(kb, s, syms)
            checked += 1
            agree_f += (s in inferred) == truth
            agree_b += backward_chain(rules, set(facts), s)[0] == truth
    return {"checked": checked, "agree_forward": agree_f, "agree_backward": agree_b}


def layered_rules(width: int = 50, depth: int = 10, seed: int = 3):
    """A rule base of `depth` layers of `width` symbols: each symbol of layer k+1 follows from two symbols of layer k. All of
    layer 0 are facts, so everything is derivable."""
    rng = random.Random(seed)
    layer = [f"L0_{i}" for i in range(width)]
    facts, rules = list(layer), []
    for k in range(1, depth + 1):
        nxt = [f"L{k}_{i}" for i in range(width)]
        for s in nxt:
            rules.append((tuple(rng.sample(layer, 2)), s))
        layer = nxt
    return rules, facts


def chaining_cost(width: int = 50, depth: int = 10, seed: int = 3) -> dict:
    """Forward chaining derives everything to answer one query; backward chaining explores only the goals the query needs."""
    rules, facts = layered_rules(width, depth, seed)
    q = f"L{depth}_0"
    ok_f, inferred, checks = forward_chain(rules, facts, q)
    ok_b, st = backward_chain(rules, set(facts), q)
    memo_calls = backward_memo(rules, set(facts), q)
    needed = set()
    stack = [q]
    concl = {c: p for p, c in rules}
    while stack:
        s = stack.pop()
        if s in needed:
            continue
        needed.add(s)
        stack.extend(concl.get(s, ()))
    return {"rules": len(rules), "facts": len(facts), "forward_inferred": len(inferred), "forward_checks": checks,
            "backward_goals": st["goals"], "backward_memo_calls": memo_calls, "distinct_needed": len(needed),
            "both": ok_f and ok_b}


def backward_memo(rules, facts, goal) -> int:
    """Backward chaining that remembers proved goals (tabling); returns the number of distinct goals examined."""
    proved, seen = {}, set()

    def prove(g, path):
        if g in proved:
            return proved[g]
        seen.add(g)
        if g in facts:
            proved[g] = True
            return True
        for premises, conclusion in rules:
            if conclusion == g and g not in path and all(prove(p, path | {g}) for p in premises):
                proved[g] = True
                return True
        proved[g] = False
        return False

    prove(goal, frozenset())
    return len(seen)


def naive_vs_agenda(n: int = 100) -> dict:
    """A chain of n rules p_{i} -> p_{i+1} listed in reverse order. Naive forward chaining rescans every rule each cycle;
    the agenda touches each rule once."""
    rules = [((f"p{i}",), f"p{i+1}") for i in range(n)][::-1]
    facts = {"p0"}
    known, checks, cycles = set(facts), 0, 0
    changed = True
    while changed:
        changed, cycles = False, cycles + 1
        for body, head in rules:
            checks += 1
            if head not in known and all(b in known for b in body):
                known.add(head)
                changed = True
    _, _, agenda_checks = forward_chain(rules, list(facts), f"p{n}")
    return {"naive_checks": checks, "cycles": cycles, "agenda_checks": agenda_checks, "derived": len(known)}


# ---------------------------------------------- 2. first-order logic: unification and Datalog
def unification_examples() -> dict:
    return {"a": unify(("Knows", "John", "?x"), ("Knows", "?y", ("Mother", "?y")), {}),
            "b": unify(("Knows", "John", "?x"), ("Knows", "?x", "Elizabeth"), {}),
            "c": unify(("Knows", "?x", "?x"), ("Knows", "?y", ("Mother", "?y")), {})}


def resolve(theta, t):
    while isinstance(t, str) and t in theta:
        t = theta[t]
    if isinstance(t, tuple):
        return tuple(resolve(theta, a) for a in t)
    return t


def family_tree(depth: int = 4):
    """A complete binary tree of people: parent(i, 2i+1), parent(i, 2i+2)."""
    n = 2 ** (depth + 1) - 1
    return [("parent", f"n{i}", f"n{c}") for i in range(n) for c in (2 * i + 1, 2 * i + 2) if c < n], n


def datalog_ancestor(depth: int = 4) -> dict:
    """ancestor(X, Y) :- parent(X, Y).  ancestor(X, Z) :- parent(X, Y), ancestor(Y, Z).
    Naive evaluation recomputes every derivation each round; semi-naive joins only with facts new in the last round."""
    parent, n = family_tree(depth)
    par = {(a, b) for _, a, b in parent}
    # naive
    anc, rounds_naive, deriv_naive = set(), 0, 0
    while True:
        rounds_naive += 1
        new = set(par)
        deriv_naive += len(par)
        for (x, y) in par:
            for (y2, z) in anc:
                if y == y2:
                    new.add((x, z))
                    deriv_naive += 1
        if new == anc:
            break
        anc = new
    # semi-naive
    anc2, delta, rounds_semi, deriv_semi = set(par), set(par), 1, len(par)
    while delta:
        rounds_semi += 1
        nd = set()
        for (x, y) in par:
            for (y2, z) in delta:
                if y == y2:
                    deriv_semi += 1
                    if (x, z) not in anc2:
                        nd.add((x, z))
        anc2 |= nd
        delta = nd
    closed_form = sum(d * 2 ** d for d in range(depth + 1))    # each person has `depth` ancestors
    return {"people": n, "parent_facts": len(par), "ancestor": len(anc), "ancestor_semi": len(anc2), "closed_form": closed_form,
            "rounds_naive": rounds_naive, "deriv_naive": deriv_naive, "rounds_semi": rounds_semi, "deriv_semi": deriv_semi}


# ---------------------------------------------- 3.2 a decision table as a rule engine
def decision_table_check(rules, scores=range(300, 851, 10), incomes=range(0, 101, 5)) -> dict:
    """rules: list of (name, score_lo, score_hi, income_lo, income_hi) with inclusive bounds. For every input on the grid,
    count matching rules: 0 is a gap, more than 1 an overlap (a UNIQUE hit policy would reject both)."""
    gaps, overlaps = [], []
    for s in scores:
        for inc in incomes:
            hit = [r[0] for r in rules if r[1] <= s <= r[2] and r[3] <= inc <= r[4]]
            if not hit:
                gaps.append((s, inc))
            elif len(hit) > 1:
                overlaps.append((s, inc, tuple(hit)))
    return {"inputs": len(scores) * len(incomes), "gaps": len(gaps), "overlaps": len(overlaps),
            "first_gap": gaps[0] if gaps else None, "first_overlap": overlaps[0] if overlaps else None}


LOAN_RULES = [("R1 từ chối", 300, 579, 0, 100), ("R2 xét duyệt tay", 580, 669, 0, 100), ("R3 lãi suất cao", 670, 739, 0, 29),
              ("R4 lãi suất chuẩn", 670, 739, 30, 100), ("R5 lãi suất ưu đãi", 740, 850, 25, 100),
              ("R6 lãi suất chuẩn", 730, 850, 0, 19)]


# ---------------------------------------------- 4. knowledge graphs: RDFS-style inference and queries
KG = [("Laptop X1", "type", "Laptop"), ("Laptop X1", "price", 25), ("Điện thoại Z", "type", "Điện thoại"),
      ("Điện thoại Z", "price", 12), ("Tai nghe A", "type", "Tai nghe"), ("Tai nghe A", "price", 2),
      ("Bàn làm việc B", "type", "Bàn"), ("Bàn làm việc B", "price", 4),
      ("Laptop", "subClassOf", "Máy tính"), ("Máy tính", "subClassOf", "Điện tử"), ("Điện thoại", "subClassOf", "Điện tử"),
      ("Tai nghe", "subClassOf", "Phụ kiện"), ("Phụ kiện", "subClassOf", "Điện tử"), ("Bàn", "subClassOf", "Nội thất"),
      ("Laptop X1", "madeBy", "Hãng H"), ("Điện thoại Z", "madeBy", "Hãng H"), ("Tai nghe A", "madeBy", "Hãng K")]


def rdfs_closure(triples):
    """Apply until fixpoint: subClassOf is transitive (rdfs11); x type C and C subClassOf D give x type D (rdfs9)."""
    g, rounds = set(triples), 0
    while True:
        rounds += 1
        sub = [(a, c) for a, p, c in g if p == "subClassOf"]
        new = {(a, "subClassOf", d) for a, c in sub for c2, d in sub if c == c2}
        new |= {(x, "type", d) for x, p, c in g if p == "type" for c2, d in sub if c == c2}
        if new <= g:
            return g, rounds
        g |= new


def kg_example() -> dict:
    closed, rounds = rdfs_closure(KG)
    q = [("?x", "type", "Điện tử"), ("?x", "madeBy", "Hãng H"), ("?x", "price", "?p")]
    before = sorted((b["?x"], b["?p"]) for b in match(KG, q))
    after = sorted((b["?x"], b["?p"]) for b in match(closed, q))
    return {"triples": len(KG), "closed": len(closed), "inferred": len(closed) - len(KG), "rounds": rounds,
            "before": before, "after": after}


def taxonomy_closure_size(branching: int = 3, depth: int = 4) -> dict:
    """A complete class tree: inferred subClassOf triples = sum over classes of (depth - 1 ancestors beyond the parent)."""
    triples, classes, frontier = [], ["C"], ["C"]
    for _ in range(depth):
        nxt = []
        for c in frontier:
            for k in range(branching):
                child = f"{c}.{k}"
                triples.append((child, "subClassOf", c))
                nxt.append(child)
        classes += nxt
        frontier = nxt
    closed, _ = rdfs_closure(triples)
    sub = sum(1 for t in closed if t[1] == "subClassOf")
    closed_form = sum(branching ** d * d for d in range(1, depth + 1))
    return {"classes": len(classes), "asserted": len(triples), "closed_subclass": sub, "closed_form": closed_form}


# ---------------------------------------------- 5. neuro-symbolic: enforcing a hierarchy on neural predictions
def hierarchy_constraint(n: int = 100000, cats: int = 4, subs_per: int = 3, sep_cat: float = 1.5, sep_sub: float = 1.0,
                         seed: int = 0) -> dict:
    """Two independent classifiers output softmax scores for the category (4 classes) and the subcategory (12 classes, 3 per
    category): logits are noise N(0, 1) plus `sep` for the true class. Independent argmaxes can be inconsistent; the
    symbolic constraint picks the best consistent pair by maximizing p(cat) p(sub) over valid pairs."""
    import numpy as np
    rng = np.random.default_rng(seed)
    S = cats * subs_per
    true_sub = rng.integers(0, S, n)
    true_cat = true_sub // subs_per
    lc = rng.normal(size=(n, cats))
    lc[np.arange(n), true_cat] += sep_cat
    ls = rng.normal(size=(n, S))
    ls[np.arange(n), true_sub] += sep_sub
    pc = np.exp(lc - lc.max(1, keepdims=True))
    pc /= pc.sum(1, keepdims=True)
    ps = np.exp(ls - ls.max(1, keepdims=True))
    ps /= ps.sum(1, keepdims=True)
    ic, isub = pc.argmax(1), ps.argmax(1)
    joint = ps * pc[:, np.arange(S) // subs_per]
    js = joint.argmax(1)
    jc = js // subs_per
    return {"cat_acc": float((ic == true_cat).mean()), "sub_acc": float((isub == true_sub).mean()),
            "inconsistent": float((isub // subs_per != ic).mean()),
            "joint_sub_acc": float((js == true_sub).mean()), "joint_cat_acc": float((jc == true_cat).mean())}


def sat_points() -> dict:
    """Figure coordinates: (ratio, median DPLL calls) for each number of variables."""
    r = sat_phase()
    ratios = (2.0, 3.0, 4.0, 4.3, 5.0, 6.0, 8.0)
    return {n: [(x, r[(n, x)]["median_calls"]) for x in ratios] for n in (20, 40, 60)}
