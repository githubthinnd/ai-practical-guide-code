"""Reproduce every number printed in the chapter "Foundations of Natural Language Processing"."""
import math
import re
import unittest
from collections import Counter
from pathlib import Path

from aiguide import nlp

CHAPTER = Path(__file__).resolve().parents[2] / "book/parts/llm/nlp-foundations"
BPE_WORDS = {"anh": 5, "nhanh": 4, "nhà": 3, "hành": 2}
DOCS = ["tôi thấy mạng chậm vào buổi tối", "tôi thấy hóa đơn tôi cao", "mạng của tôi mất từ tối qua"]
QUERY = "mạng chậm buổi tối"
LM_TRAIN = [s.split() for s in ["tôi muốn hủy", "tôi muốn đổi gói", "anh muốn hủy gói"]]
SIZES = [10, 30, 100, 300, 1000, 3000, 10000]


def _numpy():
    try:
        import numpy  # noqa: F401
    except ImportError:
        raise unittest.SkipTest("numpy not installed; run `make venv`")


class TestTextAsData(unittest.TestCase):
    def test_nfc_nfd(self):
        a, b = nlp.nfc("Việt"), nlp.nfd("Việt")
        self.assertEqual((len(a), len(b)), (4, 6))
        self.assertEqual((len(a.encode()), len(b.encode())), (6, 8))
        self.assertNotEqual(a, b)
        self.assertEqual(nlp.nfc(b), a)
        self.assertEqual([hex(ord(c)) for c in b[2:5]], ["0x65", "0x323", "0x302"])

    def test_tone_placement_survives_nfc(self):
        self.assertNotEqual(nlp.nfc("hoà"), nlp.nfc("hòa"))

    def test_strip_diacritics(self):
        self.assertEqual({nlp.strip_diacritics(w) for w in "ma má mà mả mã mạ".split()}, {"ma"})
        self.assertEqual(nlp.strip_diacritics("Đường"), "Duong")

    def test_bytes_per_character(self):
        test = nlp.CORPUS[32:]
        vi = "".join(v for v, _ in test)
        en = "".join(e for _, e in test)
        self.assertEqual((len(vi), len(vi.encode())), (663, 880))
        self.assertEqual((len(en), len(en.encode())), (719, 719))
        self.assertAlmostEqual(880 / 663, 1.327, places=3)


class TestTokenization(unittest.TestCase):
    def test_bpe_by_hand(self):
        vocab = nlp.char_vocab(BPE_WORDS)
        self.assertEqual(sum(len(w) * n for w, n in vocab.items()), 66)
        expected = [(("n", "h"), 18, 11), (("nh", "_"), 11, 9), (("a", "nh_"), 9, 4), (("nh", "anh_"), 4, 3)]
        for pair, top, runner_up in expected:
            counts = nlp.pair_counts(vocab)
            ranked = sorted(counts.values(), reverse=True)
            self.assertEqual(max(counts, key=counts.get), pair)
            self.assertEqual(ranked[:2], [top, runner_up])
            vocab = nlp.merge(vocab, pair)
        self.assertEqual(vocab, {("anh_",): 5, ("nhanh_",): 4, ("nh", "à", "_"): 3, ("h", "à", "nh_"): 2})
        self.assertEqual(sum(len(w) * n for w, n in vocab.items()), 24)
        merges = nlp.train_bpe(nlp.char_vocab(BPE_WORDS), 4)
        self.assertEqual(merges, [p for p, _, _ in expected])
        self.assertEqual(nlp.encode_word(("t", "r", "a", "n", "h", "_"), merges), ("t", "r", "anh_"))

    def test_oov_of_syllables(self):
        def syl(t):
            return re.findall(r"\w+", nlp.nfc(t).lower())
        train, test = nlp.CORPUS[:32], nlp.CORPUS[32:]
        vocab = {w for v, _ in train for w in syl(v)}
        toks = [w for v, _ in test for w in syl(v)]
        self.assertEqual((len(vocab), len(toks)), (194, 149))
        self.assertEqual(sum(w not in vocab for w in toks), 59)
        self.assertAlmostEqual(59 / 149, 0.396, places=3)

    def test_tokenizer_cost(self):
        cost = nlp.tokenizer_cost()
        self.assertEqual(cost, {"bytes": (747, 594), "en": (704, 313), "vi": (349, 544), "mix": (375, 370)})
        self.assertAlmostEqual(704 / 313, 2.25, places=2)
        self.assertAlmostEqual(375 / 370, 1.01, places=2)
        self.assertAlmostEqual(349 / 544, 0.64, places=2)
        self.assertAlmostEqual(747 / 594, 1.26, places=2)

    def test_one_sentence(self):
        s = "Tôi muốn hủy dịch vụ từ tháng sau."
        self.assertEqual((len(s), len(s.encode())), (34, 46))
        train = nlp.CORPUS[:32]
        mix = nlp.train_bpe(nlp.byte_vocab([v for v, _ in train] + [e for _, e in train]), 200)
        en = nlp.train_bpe(nlp.byte_vocab([e for _, e in train]), 200)
        self.assertEqual(nlp.count_tokens([s], mix), 14)
        self.assertEqual(nlp.count_tokens([s], en), 36)
        # The mixed tokenizer cuts "từ" inside its last character: a token boundary inside one code point.
        pieces = nlp.encode_word(tuple(bytes([b]) for b in "từ".encode()), mix)
        self.assertEqual(pieces, (b"t\xe1\xbb", b"\xab"))


class TestTfidf(unittest.TestCase):
    def test_worked_example(self):
        docs = [d.split() for d in DOCS]
        vecs, idf = nlp.tfidf(docs)
        self.assertEqual(idf["tôi"], 0.0)
        self.assertAlmostEqual(idf["mạng"], math.log(3 / 2))
        self.assertAlmostEqual(math.log(3 / 2), 0.4055, places=4)
        self.assertAlmostEqual(math.log(3), 1.0986, places=4)
        q_raw = Counter(QUERY.split())
        q = {t: c * idf[t] for t, c in q_raw.items()}
        raw = [round(nlp.cosine(q_raw, Counter(d)), 3) for d in docs]
        weighted = [round(nlp.cosine(q, v), 3) for v in vecs]
        self.assertEqual(raw, [0.756, 0.0, 0.378])
        self.assertEqual(weighted, [0.816, 0.0, 0.087])
        # Intermediate quantities printed for document 3.
        self.assertAlmostEqual(2 * 0.4055 ** 2, 0.3289, places=4)
        self.assertAlmostEqual(math.sqrt(2 * 0.4055 ** 2 + 2 * 1.0986 ** 2), 1.6561, places=4)
        self.assertAlmostEqual(math.sqrt(2 * 0.4055 ** 2 + 4 * 1.0986 ** 2), 2.2708, places=4)
        self.assertAlmostEqual(0.3289 / (1.6561 * 2.2708), 0.087, places=3)

    def test_library_formula_differs(self):
        try:
            from sklearn.feature_extraction.text import TfidfVectorizer
        except ImportError:
            raise unittest.SkipTest("scikit-learn not installed; run `make venv`")
        vz = TfidfVectorizer(token_pattern=r"\S+").fit(DOCS)
        sims = (vz.transform(DOCS) @ vz.transform([QUERY]).T).toarray().ravel()
        self.assertEqual([round(float(x), 3) for x in sims], [0.788, 0.0, 0.277])
        idf = dict(zip(vz.get_feature_names_out(), vz.idf_))
        self.assertAlmostEqual(idf["tôi"], 1.0)
        self.assertAlmostEqual(idf["mạng"], math.log(4 / 3) + 1)


class TestNgram(unittest.TestCase):
    def test_bigram_by_hand(self):
        mle = nlp.bigram_model(LM_TRAIN)
        self.assertAlmostEqual(mle("<s>", "tôi"), 2 / 3)
        self.assertAlmostEqual(mle("muốn", "hủy"), 2 / 3)
        self.assertAlmostEqual(mle("hủy", "gói"), 1 / 2)
        seen = ["tôi muốn hủy gói".split()]
        self.assertAlmostEqual(nlp.perplexity(seen, mle), 4.5 ** 0.2)
        self.assertAlmostEqual(4.5 ** 0.2, 1.3510, places=4)
        self.assertEqual(nlp.perplexity(["anh đổi gói".split()], mle), math.inf)
        add1 = nlp.bigram_model(LM_TRAIN, 1.0)
        self.assertAlmostEqual(add1("<s>", "anh"), 0.2)
        self.assertAlmostEqual(add1("anh", "đổi"), 0.125)
        self.assertAlmostEqual(add1("đổi", "gói"), 0.25)
        self.assertAlmostEqual(add1("gói", "</s>"), 1 / 3)
        self.assertAlmostEqual(nlp.perplexity(["anh đổi gói".split()], add1), 480 ** 0.25)
        self.assertAlmostEqual(480 ** 0.25, 4.6807, places=4)
        self.assertAlmostEqual(nlp.perplexity(seen, add1), 450 ** 0.2)
        self.assertAlmostEqual(450 ** 0.2, 3.3935, places=4)

    def test_bits_per_character(self):
        self.assertAlmostEqual(1000 * math.log2(4) / 1000, 2.0)
        bpc = 400 * math.log2(20) / 1000
        self.assertAlmostEqual(400 * math.log2(20), 1728.77, places=2)
        self.assertAlmostEqual(bpc, 1.7288, places=4)
        self.assertAlmostEqual(2 ** bpc, 3.314, places=3)

    def test_known_entropy_rate_and_figure(self):
        _numpy()
        r = nlp.perplexity_curve()
        self.assertAlmostEqual(r["floor"], 5.825, places=3)
        self.assertAlmostEqual(r["oracle"], 5.871, places=3)
        self.assertTrue(all(r[n]["mle"] == math.inf for n in SIZES))
        self.assertAlmostEqual(r[10000]["unigram"], 12.502, places=3)
        self.assertAlmostEqual(r[10]["add1"], 10.017, places=3)
        self.assertAlmostEqual(r[10]["add0.01"], 25.733, places=3)
        self.assertAlmostEqual(r[10000]["add1"], 5.873, places=3)
        self.assertAlmostEqual(math.log(5.825), 1.762, places=3)
        for lang in ("vi", "en"):
            text = (CHAPTER / f"{lang}.tex").read_text(encoding="utf-8")
            for name, key in (("unigram", "unigram"), ("add1", "add1"), ("add001", "add0.01")):
                block = re.search(r"%% ppl:%s\n.*?coordinates \{(.*?)\};" % name, text, re.S)
                self.assertIsNotNone(block, f"{lang}: {name} curve not found")
                pts = [tuple(map(float, p.split(","))) for p in re.findall(r"\(([^)]*)\)", block.group(1))]
                self.assertEqual([int(n) for n, _ in pts], SIZES)
                for n, got in pts:
                    self.assertAlmostEqual(got, r[int(n)][key], delta=0.0005)


class TestEvaluation(unittest.TestCase):
    def test_bleu_depends_on_segmentation(self):
        ref_syl = "tôi muốn hủy dịch vụ từ tháng sau".split()
        cand_syl = "tôi muốn ngừng dịch vụ từ tháng tới".split()
        b, p, bp = nlp.bleu(cand_syl, ref_syl)
        self.assertEqual(p, [6 / 8, 4 / 7, 2 / 6, 1 / 5])
        self.assertEqual(bp, 1.0)
        self.assertAlmostEqual(b, 0.4111, places=4)
        self.assertAlmostEqual(6 / 8 * 4 / 7 * 2 / 6 * 1 / 5, 0.028571, places=6)
        ref_w = "tôi muốn hủy dịch_vụ từ tháng sau".split()
        cand_w = "tôi muốn ngừng dịch_vụ từ tháng tới".split()
        b, p, _ = nlp.bleu(cand_w, ref_w)
        self.assertEqual(p, [5 / 7, 3 / 6, 1 / 5, 0 / 4])
        self.assertEqual(b, 0.0)
        self.assertAlmostEqual(nlp.bleu(cand_w, ref_w, 2)[0], math.sqrt(5 / 7 * 3 / 6))
        self.assertAlmostEqual(math.sqrt(5 / 7 * 3 / 6), 0.5976, places=4)
        self.assertAlmostEqual(nlp.bleu(cand_syl, ref_syl, 2)[0], 0.6547, places=4)

    def test_entity_f1(self):
        gold = ["O", "B-PER", "I-PER", "I-PER", "O", "B-LOC", "I-LOC", "O", "O", "O", "O"]
        pred = ["O", "B-PER", "I-PER", "B-LOC", "O", "B-LOC", "I-LOC", "O", "O", "O", "O"]
        self.assertAlmostEqual(sum(g == p for g, p in zip(gold, pred)) / len(gold), 0.909, places=3)
        self.assertEqual(nlp.entities(gold), {("PER", 1, 4), ("LOC", 5, 7)})
        self.assertEqual(nlp.entities(pred), {("PER", 1, 3), ("LOC", 3, 4), ("LOC", 5, 7)})
        p, r, f = nlp.entity_f1(gold, pred)
        self.assertAlmostEqual(p, 1 / 3)
        self.assertAlmostEqual(r, 1 / 2)
        self.assertAlmostEqual(f, 0.4)
