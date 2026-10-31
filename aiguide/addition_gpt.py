"""Train the small GPT on single-digit addition, e.g. "3+5=8" (chapter: The Transformer architecture).

Character-level tokens. Of the 100 problems a+b (a, b in 0..9), 80 are used for training and 20
are held out, so we can tell memorization from generalization. Everything is seeded; run with
  python -m aiguide.addition_gpt
"""
import random

import torch

from aiguide.mini_gpt import GPT, GPTConfig

VOCAB = list("0123456789+=\n")
STOI = {ch: i for i, ch in enumerate(VOCAB)}
BLOCK = 16


def encode(s: str) -> list[int]:
    return [STOI[c] for c in s]


def decode(ids: list[int]) -> str:
    return "".join(VOCAB[i] for i in ids)


def split_problems(seed: int = 0) -> tuple[list[str], list[str]]:
    problems = [f"{a}+{b}={a + b}\n" for a in range(10) for b in range(10)]
    random.Random(seed).shuffle(problems)
    return problems[:80], problems[80:]


def loss_floor(problems: list[str]) -> float:
    """Approximate lowest achievable average loss (nats per character) on the training stream.

    Within a line "a+b=c\\n" only the operands are unpredictable: a costs H(a) and b costs
    H(b | a); every other character is determined. Averaged over the characters of a line.
    Ignores the slightly higher cost of window starts that lack the preceding context.
    """
    from collections import Counter
    from math import log

    first = Counter(p[0] for p in problems)
    n = len(problems)
    h_a = -sum(c / n * log(c / n) for c in first.values())
    h_b = sum(c / n * log(c) for c in first.values())  # b uniform over the c problems with that a
    mean_len = sum(len(p) for p in problems) / n
    return (h_a + h_b) / mean_len


def batch(problems: list[str], size: int, gen: torch.Generator):
    """Random windows of BLOCK+1 characters from a stream of shuffled training lines."""
    xs, ys = [], []
    for _ in range(size):
        order = torch.randperm(len(problems), generator=gen).tolist()
        stream = encode("".join(problems[i] for i in order[:6]))
        start = int(torch.randint(0, len(stream) - BLOCK - 1, (1,), generator=gen))
        chunk = stream[start:start + BLOCK + 1]
        xs.append(chunk[:-1])
        ys.append(chunk[1:])
    return torch.tensor(xs), torch.tensor(ys)


def accuracy(model: GPT, problems: list[str]) -> float:
    model.eval()
    correct = 0
    for p in problems:
        prompt, answer = p.split("=")[0] + "=", p.split("=")[1]
        # start after a newline, as during training the model always sees "\n" before a problem
        idx = torch.tensor([encode("\n" + prompt)])
        out = model.generate(idx, max_new_tokens=3, stop=STOI["\n"])
        correct += decode(out[0, idx.shape[1]:].tolist()) == answer
    model.train()
    return correct / len(problems)


def train(steps: int = 1500, seed: int = 0, log_every: int = 250):
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    train_set, test_set = split_problems(seed)
    model = GPT(GPTConfig(vocab_size=len(VOCAB), block_size=BLOCK))
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=0.01)
    history = []
    for step in range(steps + 1):
        x, y = batch(train_set, 64, gen)
        _, loss = model(x, y)
        if step % log_every == 0:
            history.append((step, loss.item()))
        if step == steps:
            break
        opt.zero_grad()
        loss.backward()
        opt.step()
    return model, history, accuracy(model, train_set), accuracy(model, test_set)


if __name__ == "__main__":
    model, history, acc_train, acc_test = train()
    print("parameters:", sum(p.numel() for p in model.parameters()))
    for step, loss in history:
        print(f"step {step:5d}  loss {loss:.4f}")
    print(f"accuracy  train {acc_train:.2f}  held-out {acc_test:.2f}")
    _, test_set = split_problems(0)
    for p in test_set[:5]:
        prompt = p.split("=")[0] + "="
        out = model.generate(torch.tensor([encode("\n" + prompt)]), 3, stop=STOI["\n"])
        print(repr(prompt), "->", repr(decode(out[0, len(prompt) + 1:].tolist())), "expected", repr(p))
