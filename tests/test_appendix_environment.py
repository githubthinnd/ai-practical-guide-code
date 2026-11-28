"""Appendix A (Environment and Tool Setup): everything the appendix states about the repository matches the repository.

Pinned versions and extras against code/pyproject.toml, `make` targets against the Makefile, directories and files against the
tree, the Dockerfile against pyproject.toml (no versions of its own), runner defaults against tools/run_tests.py, and the
numbers of the worked memory example. Pure standard library: runs without the project's extras."""
import re
import tomllib
import unittest
from pathlib import Path

DEPENDS = ["book/appendices/environment/vi.tex", "book/appendices/environment/en.tex", "code/pyproject.toml", "Makefile",
           "code/Dockerfile", "code/.dockerignore", "tools/run_tests.py", ".gitignore"]
ROOT = Path(__file__).resolve().parents[2]
TEXTS = {p: (ROOT / p).read_text(encoding="utf-8") for p in DEPENDS[:2]}
PYPROJECT = tomllib.loads((ROOT / "code/pyproject.toml").read_text(encoding="utf-8"))
MAKEFILE = (ROOT / "Makefile").read_text(encoding="utf-8")
DOCKERFILE = (ROOT / "code/Dockerfile").read_text(encoding="utf-8")
# Paths the appendix names that are created by `make venv` / the test runner and must stay out of Git.
GENERATED = {"code/.venv", "code/.memo/", "code/.test-cache.json"}


def strip_comments(text):
    return re.sub(r"(?<!\\)%.*", "", text)


def pins():
    """{name: (spec, extra)} from the optional dependencies of pyproject.toml."""
    out = {}
    for extra, reqs in PYPROJECT["project"]["optional-dependencies"].items():
        for req in reqs:
            m = re.fullmatch(r"([A-Za-z0-9_.-]+)\s*((?:==|>=)\S+)", req)
            out[m.group(1)] = (m.group(2), extra)
    return out


class TestAppendixEnvironment(unittest.TestCase):
    def test_version_table_matches_pyproject(self):
        p = pins()
        for path, text in TEXTS.items():
            rows = re.findall(r"^([a-z-]+) & ((?:==|>=)[0-9.]+) & ([a-z]+) &", text, re.M)
            self.assertEqual({n: (s, e) for n, s, e in rows}, p, path)
            # Every name==version printed anywhere (table or prose) is the pinned one.
            for name, version in re.findall(r"\b(numpy|scipy|scikit-learn|pandas|torch)\s+\$?(\d+\.\d+\.\d+)", text):
                self.assertEqual("==" + version, p[name][0], f"{name} {version} in {path}")

    def test_python_requirement(self):
        req = PYPROJECT["project"]["requires-python"]
        self.assertEqual(req, ">=3.12")
        for text in TEXTS.values():
            self.assertIn("Python $3.12$", text)
            self.assertIn("Python $3.14$", text)            # the version that computed the book's numbers
        self.assertIn("binomialvariate", (ROOT / "code/aiguide/statistics.py").read_text(encoding="utf-8"))

    def test_make_venv_command_is_quoted_exactly(self):
        line = re.search(r"^venv:.*\n((?:\t.*\n)+)", MAKEFILE, re.M).group(1)
        self.assertIn('pip install -e "code[ml,dl,data,dev]"', line)
        self.assertIn("-m venv $(VENV)", line)
        self.assertIn("VENV = code/.venv", MAKEFILE)
        extras = set(PYPROJECT["project"]["optional-dependencies"])
        self.assertEqual(set(re.search(r'code\[([a-z,]+)\]', line).group(1).split(",")), extras)
        for text in TEXTS.values():
            self.assertIn('pip install -e "code[ml,dl,data,dev]"', text)

    def test_every_make_target_exists(self):
        targets = set(re.findall(r"^([A-Za-z][A-Za-z0-9_-]*):", MAKEFILE, re.M))
        for path, text in TEXTS.items():
            named = set(re.findall(r"make ([a-z][a-z-]*)", strip_comments(text)))
            self.assertTrue(named, path)
            self.assertLessEqual(named, targets, f"unknown make target in {path}: {named - targets}")
        self.assertIn("$(TESTPY) tools/run_tests.py $(T)", MAKEFILE)          # make test T=...
        self.assertIn("AIGUIDE_MEMO=off $(TESTPY) tools/run_tests.py --all", MAKEFILE)

    def test_tex_requirements_match_makefile(self):
        self.assertIn("TeX Live ≥ 2024 (LuaLaTeX, biber, latexminted, upmendex), Perl, Python ≥ 3.12", MAKEFILE)
        for text in TEXTS.values():
            self.assertIn("TeX Live 2024", text)
            for tool in ("LuaLaTeX", "biber", "latexminted", "upmendex", "Perl"):
                self.assertIn(tool, text)

    def test_every_named_path_exists_or_is_generated(self):
        ignored = (ROOT / ".gitignore").read_text(encoding="utf-8")
        for path, text in TEXTS.items():
            named = set(re.findall(r"\\filepath\{([^}]+)\}", text))
            self.assertIn("code/Dockerfile", named)
            for rel in named:
                if rel.startswith("/") or "<" in rel or rel.endswith("test_X.py"):
                    continue                                    # container path or placeholder
                if rel in GENERATED:
                    name = rel.rstrip("/").split("/")[-1]
                    self.assertTrue(name in ignored or rel in ignored, f"{rel} should be git-ignored")
                    continue
                self.assertTrue((ROOT / rel).exists(), f"{rel} named in {path} does not exist")

    def test_dockerfile_takes_versions_from_pyproject(self):
        self.assertNotIn("==", DOCKERFILE)                       # no pins of its own
        m = re.search(r'pip install --no-cache-dir "\.\[([a-z,]+)\]"', DOCKERFILE)
        self.assertEqual(set(m.group(1).split(",")), set(PYPROJECT["project"]["optional-dependencies"]))
        base = re.search(r"^FROM python:(\d+)\.(\d+)\.(\d+)-slim$", DOCKERFILE, re.M)
        self.assertEqual(base.group(1, 2), ("3", "14"))          # same minor version that computed the numbers
        self.assertGreaterEqual(tuple(map(int, base.group(1, 2))), (3, 12))
        self.assertIn("COPY pyproject.toml ./", DOCKERFILE)
        self.assertIn("git", DOCKERFILE)                         # test_project_p04 reads git history
        self.assertIn('CMD ["python", "tools/run_tests.py"]', DOCKERFILE)
        self.assertTrue((ROOT / "tools/run_tests.py").exists())
        ignore = [l for l in (ROOT / "code/.dockerignore").read_text().splitlines() if l and not l.startswith("#")]
        self.assertEqual(ignore, ["*", "!pyproject.toml"])
        for line in DOCKERFILE.splitlines():
            self.assertLessEqual(len(line), 70, line)           # listing line width
        for text in TEXTS.values():
            self.assertIn(r"\shellcode{Dockerfile}", text)
        self.assertIn('docker run --rm -v "$PWD":/work -w /work aiguide', DOCKERFILE)

    def test_runner_defaults(self):
        runner = (ROOT / "tools/run_tests.py").read_text(encoding="utf-8")
        self.assertIn('os.environ.get("AIGUIDE_TEST_THREADS", "4")', runner)
        self.assertIn("cache[t.stem] = entry", runner)          # one entry per module: last environment wins
        self.assertIn("sys.version, platform.system(), platform.machine(), *pkgs", runner)   # Python, OS, CPU, packages
        for text in TEXTS.values():
            self.assertIn("$4$", text)

    def test_no_code_requires_a_gpu(self):
        for f in (ROOT / "code/aiguide").glob("*.py"):
            src = f.read_text(encoding="utf-8")
            self.assertNotIn("torch.cuda", src, f.name)
            self.assertNotIn('"cuda"', src, f.name)

    def test_worked_memory_example(self):
        psi, gb, gpu = 3e9, 1e9, 24
        infer, train, sharded = 2 * psi / gb, 16 * psi / gb, 16 * psi / 4 / gb
        self.assertEqual((infer, train, sharded), (6, 48, 12))
        self.assertLess(infer, gpu)
        self.assertGreater(train, gpu)
        self.assertLess(sharded, gpu)
        for text in TEXTS.values():
            for s in (r"2 \cdot \num{3e9} = 6\ \text{GB} < 24", r"16 \cdot \num{3e9} = 48\ \text{GB} > 24",
                      r"\frac{16\Psi}{4} &= 12\ \text{GB} < 24", "$12$ "):
                self.assertIn(s, text)

    def test_torch_wheel_size_note(self):
        # PyPI metadata read 2026-11-14 (bib key pypi-torch): x86_64 cp314 wheel 539,172,352 bytes.
        self.assertEqual(round(539_172_352 / 1e6), 539)
        for text in TEXTS.values():
            self.assertEqual(text.count("$539$ MB"), 2)

class TestReferencePlatform(unittest.TestCase):
    """The mechanism that keeps platform-bound numbers from being counted as passed (aiguide/refplatform.py)."""

    def _run(self, forced):
        import os, subprocess, sys, textwrap
        code = textwrap.dedent("""
            import unittest
            from aiguide.refplatform import reference_numbers
            class T(unittest.TestCase):
                @reference_numbers
                def test_x(self):
                    self.assertEqual(1, 1)
            unittest.main(argv=["t", "-v"])
        """)
        env = dict(os.environ, PYTHONPATH=str(Path(__file__).resolve().parents[1]))
        env.pop("AIGUIDE_PLATFORM", None)
        if forced:
            env["AIGUIDE_PLATFORM"] = forced
        r = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True)
        return r.stderr

    def test_skipped_off_reference_and_run_on_it(self):
        self.assertIn("skipped 'REFPLATFORM", self._run("Linux/x86_64"))
        self.assertNotIn("skipped", self._run("Darwin/arm64"))

    def test_runner_reports_it_separately(self):
        runner = (Path(__file__).resolve().parents[2] / "tools" / "run_tests.py").read_text(encoding="utf-8")
        self.assertIn("REFPLATFORM", runner)
        self.assertIn("CHƯA KIỂM CHỨNG", runner)


if __name__ == "__main__":
    unittest.main()
