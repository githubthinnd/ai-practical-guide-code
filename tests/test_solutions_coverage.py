"""Appendix E is complete and well formed: every exercise of every chapter ([C], [A], [N]) has a solution block, in both
languages, in the order of the chapter. Every [A] block ends with 3 to 5 grading criteria (the same number in both
languages), and every error-analysis [A] exercise (English title "Error analysis ...") has a full reference solution, not
only a rubric. This test reads LaTeX only; the numbers inside the solutions are asserted by test_solutions_<part>.py."""
import re
import unittest
from pathlib import Path

DEPENDS = ["book/parts", "book/appendices/solutions"]

ROOT = Path(__file__).resolve().parents[2]
LANGS = ("vi", "en")
RUBRIC = {"vi": "Tiêu chí chấm", "en": "Grading criteria"}
MIN_FULL_CHARS = 1200          # the shortest finished error-analysis solutions have about 1600 characters

EXERCISE = re.compile(r"\\begin\{exercise\}\{\[([CAN])\] (.{0,300}?)\}\s*\{([a-z0-9-]+:[can]\d+)\}", re.S)   # a title may wrap lines
SOLUTION = re.compile(r"\\begin\{solution\}\{([a-z0-9-]+:[can]\d+)\}(.*?)\\end\{solution\}", re.S)
CHAPTER_GROUP = re.compile(r"\\solchapter\{([a-z0-9-]+)\}")


def exercises(lang):
    """key -> (level, title) in book order per chapter slug."""
    out = {}
    for f in sorted((ROOT / "book/parts").glob(f"*/*/{lang}.tex")):
        for m in EXERCISE.finditer(f.read_text(encoding="utf-8")):
            out[m.group(3)] = (m.group(1), " ".join(m.group(2).split()), f.parent.name)
    return out


def exercise_order(lang):
    out = {}
    for f in sorted((ROOT / "book/parts").glob(f"*/*/{lang}.tex")):
        out[f.parent.name] = [m.group(3) for m in EXERCISE.finditer(f.read_text(encoding="utf-8"))]
    return out


def solutions(lang):
    """key -> body, and slug -> keys in the order they appear in the appendix."""
    bodies, order = {}, {}
    for f in sorted((ROOT / "book/appendices/solutions").glob(f"*/{lang}.tex")):
        text = f.read_text(encoding="utf-8")
        marks = [(m.start(), m.group(1)) for m in CHAPTER_GROUP.finditer(text)] + [(len(text), None)]
        for (start, slug), (end, _) in zip(marks, marks[1:]):
            keys = []
            for m in SOLUTION.finditer(text[start:end]):
                bodies[m.group(1)] = m.group(2)
                keys.append(m.group(1))
            order[slug] = keys
    return bodies, order


EX = {lang: exercises(lang) for lang in LANGS}
SOL = {lang: solutions(lang) for lang in LANGS}


class TestCoverage(unittest.TestCase):
    def test_every_exercise_has_a_solution_in_both_languages(self):
        for lang in LANGS:
            missing = sorted(set(EX[lang]) - set(SOL[lang][0]))
            self.assertEqual(missing, [], msg=f"{lang}: exercises without a solution block")

    def test_no_solution_without_an_exercise(self):
        for lang in LANGS:
            extra = sorted(set(SOL[lang][0]) - set(EX[lang]))
            self.assertEqual(extra, [], msg=f"{lang}: solution blocks without an exercise")

    def test_both_languages_have_the_same_exercises(self):
        self.assertEqual(sorted(EX["vi"]), sorted(EX["en"]))
        self.assertEqual({k: v[0] for k, v in EX["vi"].items()}, {k: v[0] for k, v in EX["en"].items()})

    def test_solutions_follow_the_order_of_the_exercises(self):
        for lang in LANGS:
            for slug, keys in exercise_order(lang).items():
                self.assertEqual(SOL[lang][1].get(slug), keys, msg=f"{lang}: order in chapter {slug}")


class TestGradingCriteria(unittest.TestCase):
    @staticmethod
    def criteria(lang, body):
        """Number of \\item in the list that follows the rubric label, or None when there is no rubric."""
        if RUBRIC[lang] not in body:
            return None
        tail = body.split(RUBRIC[lang], 1)[1]
        m = re.search(r"\\begin\{itemize\}(.*?)\\end\{itemize\}", tail, re.S)
        return len(re.findall(r"\\item", m.group(1))) if m else 0

    def test_every_a_block_has_three_to_five_criteria(self):
        for lang in LANGS:
            for key, (level, _, _) in EX[lang].items():
                if level != "A" or key not in SOL[lang][0]:
                    continue
                n = self.criteria(lang, SOL[lang][0][key])
                self.assertIsNotNone(n, msg=f"{lang} {key}: no '{RUBRIC[lang]}'")
                self.assertTrue(3 <= n <= 5, msg=f"{lang} {key}: {n} criteria")

    def test_criteria_counts_agree_between_languages(self):
        for key, (level, _, _) in EX["en"].items():
            if level != "A" or key not in SOL["vi"][0] or key not in SOL["en"][0]:
                continue
            self.assertEqual(self.criteria("vi", SOL["vi"][0][key]), self.criteria("en", SOL["en"][0][key]), msg=key)


class TestErrorAnalysis(unittest.TestCase):
    def test_error_analysis_exercises_have_full_solutions(self):
        keys = [k for k, (lvl, title, _) in EX["en"].items() if lvl == "A" and title.startswith("Error analysis")]
        self.assertEqual(len(keys), 60)                     # the sixty error-analysis exercises of the book
        for lang in LANGS:
            for key in keys:
                body = SOL[lang][0].get(key, "")
                self.assertGreaterEqual(len(body), MIN_FULL_CHARS, msg=f"{lang} {key}: only a short block")


if __name__ == "__main__":
    unittest.main()
