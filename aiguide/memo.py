"""Disk cache for the expensive, deterministic experiments behind the book's numbers (used by the tests only).

A test module wraps an aiguide module once, `C = memo_module(C)`, and calls its functions as before. A call whose
computation took more than `min_seconds` is stored in code/.memo/; a later call with the same function, the same
arguments and the same code loads the stored result instead of training again. The cache key is the SHA-256 of
- the function's module and qualified name;
- the pickled positional and keyword arguments (the full content of arrays and tensors, not a truncated repr);
- the source of the function's module and of every aiguide module it imports, directly or not, and of this file;
- the Python version, the operating system and CPU architecture, the version of every installed package, and the
  thread-count environment variables (floating-point results differ between platforms, see aiguide/refplatform.py).
So editing a chapter's .tex file (which the test still checks in full) does not retrain anything, while any change to
the code or the libraries recomputes. Set AIGUIDE_MEMO=off to recompute everything and refresh the cache
(`make check-full` does). Functions that measure wall-clock time must be listed in `skip`: their results are not
deterministic and must be measured afresh.
"""
import ast
import functools
import hashlib
import inspect
import os
import pickle
import platform
import sys
import time
import types
from pathlib import Path

PKG = Path(__file__).resolve().parent
STORE = PKG.parent / ".memo"
THREAD_VARS = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")


def _imports(path: Path) -> set:
    out = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.ImportFrom) and node.module:
            if node.module == "aiguide":
                out.update(a.name for a in node.names)
            elif node.module.startswith("aiguide."):
                out.add(node.module.split(".")[1])
        elif isinstance(node, ast.Import):
            out.update(a.name.split(".")[1] for a in node.names if a.name.startswith("aiguide."))
    return {m for m in out if (PKG / f"{m}.py").exists()}


@functools.lru_cache(maxsize=None)
def _code_key(module: str) -> str:
    """Hash of a module's source and of every aiguide module it imports, transitively."""
    todo, seen = [module.split(".")[-1]], set()
    h = hashlib.sha256(Path(__file__).read_bytes())
    while todo:
        m = todo.pop()
        if m in seen:
            continue
        seen.add(m)
        f = PKG / f"{m}.py"
        h.update(m.encode() + b"\0" + f.read_bytes())
        todo.extend(_imports(f) - seen)
    return h.hexdigest()


@functools.lru_cache(maxsize=None)
def _env_key() -> str:
    from importlib import metadata
    pkgs = sorted(f"{d.metadata['Name']}=={d.version}" for d in metadata.distributions())
    threads = [os.environ.get(v, "") for v in THREAD_VARS]
    return hashlib.sha256("\0".join([sys.version, platform.system(), platform.machine(), *pkgs, *threads]).encode()).hexdigest()


def enabled() -> bool:
    return os.environ.get("AIGUIDE_MEMO", "on").lower() not in ("off", "0", "no", "false")


def memo(fn, min_seconds: float = 1.0):
    """Wrap one function; see the module docstring."""
    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        try:
            payload = pickle.dumps((args, sorted(kwargs.items())), protocol=4)
        except Exception:                                         # unpicklable argument: no caching
            return fn(*args, **kwargs)
        key = hashlib.sha256(b"\0".join([fn.__module__.encode(), fn.__qualname__.encode(), payload,
                                         _code_key(fn.__module__).encode(), _env_key().encode()])).hexdigest()
        path = STORE / f"{fn.__module__.split('.')[-1]}.{fn.__qualname__}-{key[:24]}.pkl"
        if enabled() and path.exists():
            try:
                with open(path, "rb") as f:
                    return pickle.load(f)
            except Exception:                                     # corrupt or incompatible file: recompute
                pass
        t0 = time.perf_counter()
        result = fn(*args, **kwargs)
        if time.perf_counter() - t0 >= min_seconds:
            try:
                STORE.mkdir(exist_ok=True)
                tmp = path.with_suffix(f".tmp{os.getpid()}")
                with open(tmp, "wb") as f:
                    pickle.dump(result, f, protocol=4)
                os.replace(tmp, path)                              # atomic: safe with parallel test processes
            except Exception:
                pass
        return result
    return wrapper


def memo_module(module: types.ModuleType, skip=(), min_seconds: float = 1.0):
    """A stand-in for `module` whose own functions are memoized; classes, constants and the functions named in
    `skip` (wall-clock measurements, functions that mutate their arguments) are passed through unchanged."""
    proxy = types.SimpleNamespace()
    for name, value in vars(module).items():
        if (inspect.isfunction(value) and value.__module__ == module.__name__ and name not in skip
                and not name.startswith("_")):
            value = memo(value, min_seconds)
        setattr(proxy, name, value)
    return proxy
