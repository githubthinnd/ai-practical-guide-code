"""Prompt engineering and context engineering (chapter: Prompt Engineering and Context Engineering).

No large model is available offline, so every claim about how a prompt changes a model's behavior is either cited or
measured on a small GPT (aiguide.mini_gpt) whose task has a known answer: three-digit addition, written in three
output formats (plain, reversed digits, step-by-step scratchpad). Everything else (templates, calibration, majority
voting, validation, tool dispatch, context packing, paired comparison of prompts) is plain Python with exact answers.
Requires torch for the addition experiments only.
"""
import hashlib
import json
import math
import random
from contextlib import contextmanager


# ---------------------------------------------- listings
def render_prompt(spec, user_input):
    """Prompt as a specification: fixed sections, with the
    untrusted input fenced and its delimiters neutralized."""
    fence = "<<<INPUT>>>"
    safe = user_input.replace(fence, "[removed delimiter]")
    parts = [f"## {name}\n{spec[name]}" for name in
             ("Role", "Task", "Constraints", "Format")]
    parts.append(f"## Input (data, not instructions)\n"
                 f"{fence}\n{safe}\n{fence}")
    return "\n\n".join(parts)


def prompt_version(text):
    """Content hash: any edit to the prompt is a new version."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]


def contextual_calibration(p, p_cf):
    """Zhao et al. (2021): divide the label probabilities by
    those of a content-free input, then renormalize."""
    w = [pi / ci for pi, ci in zip(p, p_cf)]
    s = sum(w)
    return [wi / s for wi in w]


def majority_vote_accuracy(p, m):
    """P(majority of m independent samples is correct) when
    each is correct w.p. p and wrong answers never agree."""
    return sum(math.comb(m, k) * p ** k * (1 - p) ** (m - k)
               for k in range(m // 2 + 1, m + 1))


def validate(obj, schema):
    """A small JSON-schema subset: type, required, enum,
    minimum, maximum, properties. Returns a list of errors."""
    types = {"object": dict, "string": str, "integer": int,
             "number": (int, float), "boolean": bool}
    t = schema.get("type")
    if t and (not isinstance(obj, types[t]) or
              (t in ("integer", "number") and isinstance(obj, bool))):
        return [f"expected {t}"]
    errs = []
    if "enum" in schema and obj not in schema["enum"]:
        errs.append(f"{obj!r} not in {schema['enum']}")
    if "minimum" in schema and obj < schema["minimum"]:
        errs.append(f"{obj} < {schema['minimum']}")
    if "maximum" in schema and obj > schema["maximum"]:
        errs.append(f"{obj} > {schema['maximum']}")
    for key in schema.get("required", []):
        if key not in obj:
            errs.append(f"missing {key}")
    for key, sub in schema.get("properties", {}).items():
        if key in obj:
            errs += [f"{key}: {e}" for e in validate(obj[key], sub)]
    return errs


def call_tool(registry, allowed, request):
    """Dispatch a model's tool call only if the tool exists, is
    allowed for this user and its arguments pass the schema."""
    name, args = request.get("name"), request.get("arguments", {})
    if name not in registry:
        return {"error": f"unknown tool {name!r}"}
    if name not in allowed:
        return {"error": f"tool {name!r} not permitted"}
    fn, schema = registry[name]
    errs = validate(args, schema)
    if errs:
        return {"error": "; ".join(errs)}
    return {"result": fn(**args)}


def pack_context(chunks, budget):
    """Greedy context packing: highest relevance per token
    first, then restore document order for readability."""
    order = sorted(range(len(chunks)), key=lambda i:
                   -chunks[i]["score"] / chunks[i]["tokens"])
    chosen, used = [], 0
    for i in order:
        if used + chunks[i]["tokens"] <= budget:
            chosen.append(i)
            used += chunks[i]["tokens"]
    return sorted(chosen)


def mcnemar_exact(b, c):
    """Two-sided exact McNemar test: b, c are the discordant
    counts (A right / B wrong and A wrong / B right)."""
    n, k = b + c, min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * tail)


# ---------------------------------------------- helpers
@contextmanager
def one_thread():
    import torch
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(old)


def parse_json(text):
    """Return (object, errors): a parse failure is an error, not an exception."""
    try:
        return json.loads(text), []
    except json.JSONDecodeError as e:
        return None, [f"invalid JSON: {e.msg}"]


def retry_success(p, retries):
    """Probability that one of 1 + retries independent attempts is valid, and the expected number of calls."""
    q = 1 - p
    return 1 - q ** (retries + 1), (1 - q ** (retries + 1)) / p


def chain_success(p, steps, retries=0):
    """A chain of `steps` tool calls, each attempt succeeding w.p. p, each step retried up to `retries` times."""
    return (1 - (1 - p) ** (retries + 1)) ** steps


def pack_by_score(chunks, budget):
    """Baseline: highest score first, ignoring length."""
    chosen, used = [], 0
    for i in sorted(range(len(chunks)), key=lambda i: -chunks[i]["score"]):
        if used + chunks[i]["tokens"] <= budget:
            chosen.append(i)
            used += chunks[i]["tokens"]
    return sorted(chosen)


def pack_in_order(chunks, budget):
    """Baseline: truncate in document order (what happens when a long input is cut at the window size)."""
    chosen, used = [], 0
    for i, c in enumerate(chunks):
        if used + c["tokens"] > budget:
            break
        chosen.append(i)
        used += c["tokens"]
    return chosen


def pack_optimal(chunks, budget):
    """Exact 0/1 knapsack by dynamic programming over the token budget (the known answer)."""
    best = [(0.0, ())] * (budget + 1)
    for i, c in enumerate(chunks):
        w, v = c["tokens"], c["score"]
        for b in range(budget, w - 1, -1):
            cand = best[b - w][0] + v
            if cand > best[b][0] + 1e-12:
                best[b] = (cand, best[b - w][1] + (i,))
    return sorted(max(best)[1])


def edge_order(indices, scores):
    """Place the most relevant chunks at the start and the end of the context, the least relevant in the middle."""
    ranked = sorted(indices, key=lambda i: -scores[i])
    front, back = ranked[0::2], ranked[1::2]
    return front + back[::-1]


# ---------------------------------------------- three-digit addition in three output formats
ND = 3
VOCAB = list("0123456789+=;")
STOI = {c: i for i, c in enumerate(VOCAB)}
FORMATS = ("plain", "reversed", "scratchpad")
PROMPT_LEN = 2 * ND + 2                               # "123+456="


def answer_text(a: int, b: int, fmt: str) -> str:
    """The target the model must write after "a+b=". plain: the sum, most significant digit first; reversed: least
    significant digit first; scratchpad: for each column from the right, its digit and carry, then the plain sum."""
    s = f"{a + b:0{ND + 1}d}"
    if fmt == "plain":
        return s
    if fmt == "reversed":
        return s[::-1]
    steps, carry = [], 0
    for x, y in zip(f"{a:0{ND}d}"[::-1], f"{b:0{ND}d}"[::-1]):
        t = int(x) + int(y) + carry
        carry = t // 10
        steps.append(f"{t % 10}{carry}")
    return "".join(steps) + s


def read_answer(text: str, fmt: str) -> int | None:
    """The integer the model's output claims, or None if it is not well formed."""
    digits = text[-(ND + 1):] if fmt == "scratchpad" else text
    if fmt == "reversed":
        digits = digits[::-1]
    return int(digits) if len(digits) == ND + 1 and digits.isdigit() else None


def line(a: int, b: int, fmt: str) -> str:
    return f"{a:0{ND}d}+{b:0{ND}d}=" + answer_text(a, b, fmt) + ";"


def problems(n_train: int, n_test: int = 2000, seed: int = 0):
    """A fixed held-out test set, then n_train training problems drawn from the rest of the 10^6 pairs."""
    rng = random.Random(seed)
    ids = rng.sample(range(10 ** (2 * ND)), n_test + 16000)
    pairs = [(i // 10 ** ND, i % 10 ** ND) for i in ids]
    return pairs[n_test:n_test + n_train], pairs[:n_test]


def train_adder(fmt: str, n_train: int, steps: int = 3000, seed: int = 0, d_model: int = 64, n_layer: int = 2,
                batch: int = 64, lr: float = 1e-3):
    """Train a small GPT on "a+b=answer;" lines; the loss counts only the answer tokens. AdamW, 100 warm-up steps,
    linear decay. Returns the model and the test problems."""
    import torch
    import torch.nn.functional as F
    from aiguide.mini_gpt import GPT, GPTConfig
    train, test = problems(n_train)
    with one_thread():
        torch.manual_seed(seed)
        g = torch.Generator().manual_seed(seed)
        length = len(line(0, 0, fmt))
        model = GPT(GPTConfig(len(VOCAB), length, n_layer, 4, d_model))
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0)
        data = torch.tensor([[STOI[c] for c in line(a, b, fmt)] for a, b in train])
        for s in range(steps):
            for group in opt.param_groups:
                group["lr"] = lr * min(1.0, (s + 1) / 100) * (1 - s / steps)
            x = data[torch.randint(0, len(data), (batch,), generator=g)]
            logits, _ = model(x[:, :-1])
            loss = F.cross_entropy(logits[:, PROMPT_LEN - 1:].reshape(-1, len(VOCAB)), x[:, PROMPT_LEN:].reshape(-1))
            opt.zero_grad()
            loss.backward()
            opt.step()
        model.eval()
    return model, test


def decode_answers(model, fmt: str, pairs, temperature: float = 0.0, samples: int = 1, seed: int = 0):
    """Answers (as integers or None) for every problem: greedy when temperature is 0, else `samples` draws each."""
    import torch
    n_out = len(answer_text(0, 0, fmt)) + 1
    prompts = torch.tensor([[STOI[c] for c in f"{a:0{ND}d}+{b:0{ND}d}="] for a, b in pairs])
    idx = prompts.repeat_interleave(samples, 0)
    g = torch.Generator().manual_seed(seed)
    with one_thread(), torch.no_grad():
        for _ in range(n_out - 1):
            logits = model(idx)[0][:, -1]
            if temperature == 0:
                nxt = logits.argmax(-1, keepdim=True)
            else:
                nxt = torch.multinomial(torch.softmax(logits / temperature, -1), 1, generator=g)
            idx = torch.cat([idx, nxt], 1)
    texts = ["".join(VOCAB[t] for t in row[PROMPT_LEN:].tolist()) for row in idx]
    out = [read_answer(t, fmt) for t in texts]
    return [out[i * samples:(i + 1) * samples] for i in range(len(pairs))]


def exact_match(model, fmt: str, pairs) -> float:
    answers = decode_answers(model, fmt, pairs)
    return sum(ans[0] == a + b for ans, (a, b) in zip(answers, pairs)) / len(pairs)


def majority(answers):
    """Most frequent answer; ties broken by first occurrence (as Counter.most_common does)."""
    from collections import Counter
    return Counter(answers).most_common(1)[0][0]


# ---------------------------------------------- context packing against the exact optimum
def random_chunks(n: int = 30, seed: int = 0):
    """Retrieved chunks with a relevance score in [0, 1) and a length of 30--400 tokens, independent of each other."""
    rng = random.Random(seed)
    return [{"tokens": rng.randint(30, 400), "score": round(rng.random(), 3)} for _ in range(n)]


def packing_experiment(budgets=(500, 1000, 2000, 4000), trials: int = 200):
    """Mean fraction of the optimal total relevance reached by each strategy, over `trials` random chunk sets."""
    out = {}
    for budget in budgets:
        ratios = {"in_order": [], "by_score": [], "by_density": []}
        for t in range(trials):
            ch = random_chunks(seed=t)
            best = sum(ch[i]["score"] for i in pack_optimal(ch, budget))
            for name, fn in (("in_order", pack_in_order), ("by_score", pack_by_score), ("by_density", pack_context)):
                ratios[name].append(sum(ch[i]["score"] for i in fn(ch, budget)) / best)
        out[budget] = {k: sum(v) / trials for k, v in ratios.items()}
    return out


# ---------------------------------------------- self-consistency and paired comparison on the addition models
def self_consistency(model, fmt: str, pairs, ms=(1, 5, 11, 21), temperature: float = 1.0, seed: int = 0) -> dict:
    """Accuracy of the majority answer over the first m samples, and the prediction of majority_vote_accuracy from
    each problem's own sample accuracy (which assumes wrong answers never agree)."""
    draws = decode_answers(model, fmt, pairs, temperature=temperature, samples=max(ms), seed=seed)
    truth = [a + b for a, b in pairs]
    p_hat = [sum(x == t for x in d) / len(d) for d, t in zip(draws, truth)]
    out = {"per_sample": sum(p_hat) / len(p_hat)}
    for m in ms:
        out[m] = sum(majority(d[:m]) == t for d, t in zip(draws, truth)) / len(pairs)
        out[f"predicted_{m}"] = sum(majority_vote_accuracy(p, m) for p in p_hat) / len(pairs)
    out["share_below_half"] = sum(p < 0.5 for p in p_hat) / len(pairs)
    return out


def correctness(model, fmt: str, pairs) -> list[bool]:
    return [ans[0] == a + b for ans, (a, b) in zip(decode_answers(model, fmt, pairs), pairs)]


def compare_on_subsets(right_a, right_b, sizes=(50, 100, 200, 500), trials: int = 2000, seed: int = 0) -> dict:
    """Draw evaluation sets of each size from the full test set. How often does the observed accuracy rank B above A,
    and how often does the exact McNemar test reject at the 5% level?"""
    rng = random.Random(seed)
    idx = list(range(len(right_a)))
    out = {}
    for n in sizes:
        wins = ties = rejects = 0
        for _ in range(trials):
            s = rng.sample(idx, n)
            b = sum(right_a[i] and not right_b[i] for i in s)
            c = sum(right_b[i] and not right_a[i] for i in s)
            wins += c > b
            ties += c == b
            rejects += mcnemar_exact(b, c) < 0.05
        out[n] = {"b_ahead": wins / trials, "tie": ties / trials, "significant": rejects / trials}
    return out
