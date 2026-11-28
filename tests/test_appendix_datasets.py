"""Appendix D (Datasets and Usage Licenses): every generator named in the appendix exists with the printed signature, every
size printed matches what the generator or loader returns, and the code loads no public dataset other than the one listed."""
import importlib
import inspect
import re
import unittest
from pathlib import Path

try:
    import numpy as np
    from sklearn.datasets import load_digits
    from aiguide import datasets as D, nlp, rag, retrieval, docai, multimodal, pretraining, generative, embeddings, agents
    HAVE = True
except ImportError:  # pragma: no cover
    HAVE = False

DEPENDS = ["book/appendices/datasets/vi.tex", "book/appendices/datasets/en.tex", "book/parts/trustworthy-ai/privacy/vi.tex"]
ROOT = Path(__file__).resolve().parents[2]
TEXTS = {p: (ROOT / p).read_text(encoding="utf-8") for p in DEPENDS[:2]}
AIGUIDE = ROOT / "code" / "aiguide"

ROW = re.compile(r"\\texttt\{([A-Za-z0-9_\\]+)\}\\newline\{\\scriptsize\\texttt\{([a-z0-9_\\]+)\}\}\s*&\s*\\texttt\{([^}]*)\}")


def unescape(s):
    return s.replace("\\_", "_")


def signature_text(obj):
    parts = []
    for p in inspect.signature(obj).parameters.values():
        parts.append(p.name if p.default is inspect.Parameter.empty else f"{p.name}={p.default!r}")
    return ", ".join(parts)


@unittest.skipUnless(HAVE, "needs numpy and scikit-learn")
class TestAppendixDatasets(unittest.TestCase):
    def printed(self, *strings):
        for p, t in TEXTS.items():
            for s in strings:
                self.assertIn(s, t, f"{s!r} missing in {p}")

    def rows(self, text):
        return [(unescape(m.group(2)), unescape(m.group(1)), unescape(m.group(3))) for m in ROW.finditer(text)]

    def test_generator_table_matches_code(self):
        vi, en = (self.rows(TEXTS[p]) for p in DEPENDS[:2])
        self.assertEqual(vi, en)
        self.assertEqual(len(vi), 17)
        for module, name, params in vi:
            obj = getattr(importlib.import_module(f"aiguide.{module}"), name)
            self.assertEqual(params, signature_text(obj), f"{module}.{name}")

    def test_public_dataset_is_the_only_loader(self):
        """The code loads exactly one public dataset (sklearn digits); make_moons/make_circles are generators."""
        calls = set()
        for f in AIGUIDE.glob("*.py"):
            src = f.read_text(encoding="utf-8")
            calls |= set(re.findall(r"\b(load_[a-z_]+|fetch_[a-z_]+|make_moons|make_circles|make_blobs|make_classification)\(", src))
            for banned in ("torchvision", "load_dataset(", "urlopen", "requests.get", "openml"):
                self.assertNotIn(banned, src, f"{f.name} uses {banned}")
        loaders = {c for c in calls if c.startswith(("load_", "fetch_"))} - {"load_state_dict"}
        self.assertEqual(loaders, {"load_digits"})
        self.assertTrue({"make_moons", "make_circles"} <= calls)
        self.assertEqual(len(list((ROOT / "code" / "projects").glob("**/*.py"))), 0)

    def test_digits_numbers(self):
        X, y = load_digits(return_X_y=True)
        self.assertEqual(X.shape, (1797, 64))
        self.assertEqual(len(set(y)), 10)
        self.assertEqual((X.min(), X.max()), (0.0, 16.0))
        self.printed(r"\num{1797}", r"$8 \times 8$", "$64$", "$10$ ", "$0$", "$16$", r"\num{5620}", "$43$", "$30$", "$13$",
                     r"$32 \times 32$", r"$4 \times 4$", "CC BY 4.0")
        src = (AIGUIDE / "landscape.py").read_text(encoding="utf-8")
        self.assertIn("load_digits(return_X_y=True)", src)

    def test_p01_p02_p03_sizes(self):
        rows = D.p01_churn()
        self.assertEqual((len(rows), len(rows[0])), (5000, 9))
        self.assertEqual(f"{np.mean([r['churn'] for r in rows]):.3f}", "0.180")
        self.assertIn("retention_offer", rows[0])
        d = D.p02_demand()
        self.assertEqual(d["sales"].shape, (32, 1096))
        self.assertEqual((d["start"], d["dispersion"]), ("2023-01-01", 5.0))
        _, labels, _, kinds = D.p03_surfaces()
        self.assertEqual(labels.shape[0], 4000)
        self.assertEqual(int(labels.sum()), 1966)
        self.assertEqual(np.bincount(kinds).tolist(), [2034, 1029, 937])
        self.printed(r"\num{5000}", "$9$", r"\num{0.180}", "retention\\_offer", "$32$", r"\num{1096}", "2023-01-01",
                     r"\num{4000}", r"$32 \times 32$", r"\num{1966}", r"\num{1029}", "$937$")

    def test_other_generator_numbers(self):
        self.assertEqual(len(nlp.CORPUS), 48)
        self.assertEqual((retrieval.CONCEPTS, retrieval.SYNONYMS), (60, 3))
        self.assertEqual(len(docai.TEMPLATES), 6)
        self.assertEqual(len(multimodal.COLORS) * len(multimodal.SHAPES), 16)
        self.assertEqual(pretraining.make_source().shape, (16, 16, 16))          # order 2 over 16 tokens
        self.assertEqual(generative.CENTERS.shape, (8, 2))
        self.assertTrue(np.allclose(np.linalg.norm(generative.CENTERS, axis=1), 2.0))
        self.assertEqual(generative.SIGMA, 0.15)
        self.assertEqual(len(embeddings.VOCAB), 24)
        self.assertEqual((len(embeddings.TOPICS), len(embeddings.FUNCTION_WORDS)), (4, 4))
        self.assertEqual(embeddings.SENTENCE_LENGTH, 8)
        self.assertEqual(len(agents.make_db()), 200)
        self.printed("$48$", "$60$", "$3$", "$6$", "$16$", "$2$", r"\num{0.15}", "$24$", "$4$", "$8$")

    def test_reused_privacy_number(self):
        """57.04% is printed in the privacy chapter, which asserts it; the appendix must quote it unchanged."""
        priv = (ROOT / "book/parts/trustworthy-ai/privacy/vi.tex").read_text(encoding="utf-8")
        self.assertIn(r"\num{57.04}", priv)
        self.printed(r"\num{57.04}")


if __name__ == "__main__":
    unittest.main()
