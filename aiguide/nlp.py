"""Foundations of NLP (chapter: Foundations of Natural Language Processing).

Pure Python: Unicode normalization, byte-pair encoding, TF-IDF, n-gram language models with
perplexity, BLEU and entity-level F1. The bilingual corpus at the end of the file was written for the
book (no licensing question); the Markov source makes the true entropy rate known in advance.
"""
import math
import unicodedata
from collections import Counter


# ------------------------------------------------------- text as data
def nfc(s: str) -> str:
    return unicodedata.normalize("NFC", s)


def nfd(s: str) -> str:
    return unicodedata.normalize("NFD", s)


def strip_diacritics(s: str) -> str:
    """Decompose, drop combining marks, map đ/Đ to d/D."""
    base = "".join(c for c in nfd(s) if not unicodedata.combining(c))
    return base.replace("đ", "d").replace("Đ", "D")


# ------------------------------------------------------- byte-pair encoding
def pair_counts(vocab: dict[tuple, int]) -> Counter:
    """Frequency of adjacent symbol pairs, weighted by word count."""
    pairs = Counter()
    for word, n in vocab.items():
        for a, b in zip(word, word[1:]):
            pairs[a, b] += n
    return pairs


def merge(vocab: dict[tuple, int], pair: tuple) -> dict[tuple, int]:
    """Replace every occurrence of the pair (a, b) by a + b."""
    out = {}
    for word, n in vocab.items():
        w, i = [], 0
        while i < len(word):
            if i + 1 < len(word) and (word[i], word[i + 1]) == pair:
                w.append(word[i] + word[i + 1])
                i += 2
            else:
                w.append(word[i])
                i += 1
        out[tuple(w)] = n
    return out


def train_bpe(vocab: dict[tuple, int], merges_wanted: int) -> list:
    """Most frequent pair first; ties go to the smaller pair."""
    merges = []
    for _ in range(merges_wanted):
        pairs = pair_counts(vocab)
        if not pairs:
            break
        best = min(pairs, key=lambda p: (-pairs[p], p))
        vocab = merge(vocab, best)
        merges.append(best)
    return merges


def encode_word(word: tuple, merges: list[tuple]) -> tuple:
    """Apply the learned merges, in the order they were learned, to one word."""
    for pair in merges:
        word = next(iter(merge({word: 1}, pair)))
    return word


def char_vocab(words: dict[str, int], end: str = "_") -> dict[tuple, int]:
    """Words as character tuples with an end-of-word marker (NFC first)."""
    return {tuple(nfc(w)) + (end,): n for w, n in words.items()}


def as_bytes(word: str) -> tuple:
    return tuple(bytes([b]) for b in word.encode("utf-8"))


def byte_vocab(texts: list[str]) -> dict[tuple, int]:
    """Whitespace words as tuples of single UTF-8 bytes: every text can be encoded."""
    counts = Counter(w for t in texts for w in nfc(t).split())
    return {as_bytes(w): n for w, n in counts.items()}


def count_tokens(texts: list[str], merges: list[tuple]) -> int:
    """Number of byte-level BPE tokens needed for the texts."""
    cache, total = {}, 0
    for w in (w for t in texts for w in nfc(t).split()):
        if w not in cache:
            cache[w] = len(encode_word(as_bytes(w), merges))
        total += cache[w]
    return total


# ------------------------------------------------------- bag of words and TF-IDF
def tfidf(docs: list[list[str]]) -> tuple[list[dict], dict]:
    """Raw term counts times idf = ln(N / df): one sparse vector per document, and the idf."""
    n = len(docs)
    df = Counter(t for d in docs for t in set(d))
    idf = {t: math.log(n / df[t]) for t in df}
    return [{t: c * idf[t] for t, c in Counter(d).items()} for d in docs], idf


def cosine(u: dict, v: dict) -> float:
    dot = sum(x * v.get(t, 0.0) for t, x in u.items())
    nu = math.sqrt(sum(x * x for x in u.values()))
    nv = math.sqrt(sum(x * x for x in v.values()))
    return dot / (nu * nv) if nu and nv else 0.0


# ------------------------------------------------------- n-gram language models
def bigram_model(sentences: list[list[str]], k: float = 0.0,
                 vocab: set | None = None):
    """Add-k bigram probabilities (k = 0: maximum likelihood).
    Sentences are padded with <s> and </s>; </s> is a token."""
    big, ctx = Counter(), Counter()
    for s in sentences:
        toks = ["<s>"] + s + ["</s>"]
        for a, b in zip(toks, toks[1:]):
            big[a, b] += 1
            ctx[a] += 1
    v = len((vocab or {t for s in sentences for t in s}) | {"</s>"})

    def prob(a, b):
        denom = ctx[a] + k * v
        return (big[a, b] + k) / denom if denom else 0.0
    return prob


def perplexity(sentences: list[list[str]], prob) -> float:
    """exp of the mean negative log-probability per predicted token."""
    logp, n = 0.0, 0
    for s in sentences:
        toks = ["<s>"] + s + ["</s>"]
        for a, b in zip(toks, toks[1:]):
            p = prob(a, b)
            if p == 0.0:
                return math.inf
            logp += math.log(p)
            n += 1
    return math.exp(-logp / n)


# ------------------------------------------------------- evaluation
def ngrams(toks: list[str], n: int) -> Counter:
    return Counter(tuple(toks[i:i + n]) for i in range(len(toks) - n + 1))


def bleu(cand: list[str], ref: list[str], max_n: int = 4):
    """Sentence BLEU, one reference: (bleu, precisions, penalty)."""
    precisions = []
    for n in range(1, max_n + 1):
        c_ng, r_ng = ngrams(cand, n), ngrams(ref, n)
        total = sum(c_ng.values())
        hits = sum(min(k, r_ng[g]) for g, k in c_ng.items())
        precisions.append(hits / total if total else 0.0)
    c, r = len(cand), len(ref)
    bp = 1.0 if c > r else math.exp(1 - r / c)
    if min(precisions) == 0:
        return 0.0, precisions, bp
    logs = sum(math.log(p) for p in precisions)
    return bp * math.exp(logs / max_n), precisions, bp


def entities(tags: list[str]) -> set[tuple]:
    """(type, start, end) spans from BIO tags; an I- tag without a matching B- starts a new span."""
    spans, start, kind = set(), None, None
    for i, t in enumerate(tags + ["O"]):
        if start is not None and not (t.startswith("I-") and t[2:] == kind):
            spans.add((kind, start, i))
            start = None
        if t.startswith("B-") or (t.startswith("I-") and start is None):
            start, kind = i, t[2:]
    return spans


def entity_f1(gold: list[str], pred: list[str]) -> tuple[float, float, float]:
    """Exact-match entity precision, recall and F1."""
    g, p = entities(gold), entities(pred)
    tp = len(g & p)
    prec, rec = tp / len(p), tp / len(g)
    return prec, rec, 2 * prec * rec / (prec + rec) if tp else 0.0


# ---------------------------------------------------------------- a source with a known entropy rate
def unigram_model(sentences: list[list[str]], k: float = 1.0, vocab: set | None = None):
    """Unigram probabilities with add-k smoothing, in the same (previous, next) interface."""
    counts = Counter(t for s in sentences for t in s + ["</s>"])
    v = len((vocab or set(counts)) | {"</s>"})
    n = sum(counts.values())
    return lambda a, b: (counts[b] + k) / (n + k * v)


def markov_source(v: int = 12, alpha: float = 0.3, seed: int = 0) -> dict:
    """A random bigram source over words w0..w{v-1}: each row (from <s> or a word) is a Dirichlet(alpha)
    distribution over the v words and </s>."""
    import random
    rng = random.Random(seed)
    words = [f"w{i}" for i in range(v)]
    rows = {}
    for a in ["<s>"] + words:
        g = [rng.gammavariate(alpha, 1.0) for _ in range(v + 1)]
        rows[a] = dict(zip(words + ["</s>"], (x / sum(g) for x in g)))
    return rows


def sample_sentences(rows: dict, n: int, seed: int) -> list[list[str]]:
    import random
    rng = random.Random(seed)
    out = []
    for _ in range(n):
        s, a = [], "<s>"
        while True:
            a = rng.choices(list(rows[a]), weights=list(rows[a].values()))[0]
            if a == "</s>":
                break
            s.append(a)
        out.append(s)
    return out


def entropy_rate(rows: dict) -> float:
    """True cross-entropy per predicted token (nats) of the source: expected visits to each state,
    from the fundamental matrix of the absorbing chain, weight the entropy of that state's row."""
    import numpy as np
    states = list(rows)                                        # <s> and the words; </s> absorbs
    q = np.array([[rows[a].get(b, 0.0) if b != "<s>" else 0.0 for b in states] for a in states])
    visits = np.linalg.solve(np.eye(len(states)) - q.T, np.eye(len(states))[0])
    h = np.array([-sum(p * math.log(p) for p in rows[a].values() if p > 0) for a in states])
    return float(visits @ h / visits.sum())


def perplexity_curve(sizes=(10, 30, 100, 300, 1000, 3000, 10000), test_size: int = 5000) -> dict:
    """Test perplexity of unigram and bigram models trained on growing samples of the Markov source,
    with the true model scored on the same test sentences."""
    rows = markov_source()
    vocab = {w for w in rows if w != "<s>"}
    test = sample_sentences(rows, test_size, seed=1)
    out = {"oracle": perplexity(test, lambda a, b: rows[a][b]), "floor": math.exp(entropy_rate(rows))}
    for n in sizes:
        train = sample_sentences(rows, n, seed=2)
        out[n] = {"unigram": perplexity(test, unigram_model(train, 1.0, vocab)),
                  "mle": perplexity(test, bigram_model(train, 0.0, vocab)),
                  "add1": perplexity(test, bigram_model(train, 1.0, vocab)),
                  "add0.01": perplexity(test, bigram_model(train, 0.01, vocab))}
    return out


def tokenizer_cost(num_merges: int = 200, n_train: int = 32) -> dict:
    """Byte-level BPE trained on English only, Vietnamese only, or both; tokens needed for the
    held-out sentences of each language."""
    train, test = CORPUS[:n_train], CORPUS[n_train:]
    vi_test, en_test = [v for v, _ in test], [e for _, e in test]
    out = {"bytes": (count_tokens(vi_test, []), count_tokens(en_test, []))}
    for name, texts in (("en", [e for _, e in train]), ("vi", [v for v, _ in train]),
                        ("mix", [v for v, _ in train] + [e for _, e in train])):
        merges = train_bpe(byte_vocab(texts), num_merges)
        out[name] = (count_tokens(vi_test, merges), count_tokens(en_test, merges))
    return out


# ---------------------------------------------------------------- data written for the book
# Parallel customer-service sentences (Vietnamese, English), written for this chapter.
CORPUS = [
    ("Khách hàng muốn đổi gói cước sang gói cao cấp.", "The customer wants to switch to the premium plan."),
    ("Tôi không đăng nhập được vào tài khoản của mình.", "I cannot log in to my account."),
    ("Hóa đơn tháng này cao hơn tháng trước rất nhiều.", "This month's bill is much higher than last month's."),
    ("Vui lòng kiểm tra lại kết nối mạng tại nhà tôi.", "Please check the network connection at my home again."),
    ("Nhân viên hỗ trợ trả lời rất nhanh và lịch sự.", "The support agent answered very quickly and politely."),
    ("Tôi muốn hủy dịch vụ từ tháng sau.", "I want to cancel the service from next month."),
    ("Ứng dụng bị lỗi mỗi khi tôi mở trang thanh toán.", "The app crashes every time I open the payment page."),
    ("Tốc độ mạng buổi tối chậm hơn ban ngày.", "The network speed is slower in the evening than during the day."),
    ("Cho tôi biết thời hạn của chương trình khuyến mãi.", "Tell me when the promotion ends."),
    ("Tôi đã thanh toán nhưng tài khoản vẫn báo nợ cước.", "I have paid but my account still shows an outstanding balance."),
    ("Khách hàng phàn nàn về thời gian chờ quá lâu.", "The customer complained about the long waiting time."),
    ("Gói cước gia đình có bao nhiêu thành viên?", "How many members does the family plan include?"),
    ("Tôi cần đổi địa chỉ lắp đặt sang quận khác.", "I need to move the installation address to another district."),
    ("Mật khẩu mới không được chấp nhận.", "The new password is not accepted."),
    ("Chất lượng cuộc gọi kém khi tôi ở trong thang máy.", "Call quality is poor when I am in the elevator."),
    ("Tôi muốn nhận hóa đơn điện tử qua thư.", "I would like to receive electronic invoices by email."),
    ("Dịch vụ khách hàng làm việc vào cuối tuần không?", "Does customer service work on weekends?"),
    ("Tôi bị trừ tiền hai lần cho cùng một giao dịch.", "I was charged twice for the same transaction."),
    ("Kỹ thuật viên sẽ đến nhà anh vào sáng mai.", "A technician will come to your home tomorrow morning."),
    ("Ưu đãi này chỉ áp dụng cho khách hàng mới.", "This offer applies only to new customers."),
    ("Tôi không nhận được mã xác thực qua tin nhắn.", "I did not receive the verification code by text message."),
    ("Bộ phát sóng tự khởi động lại nhiều lần trong ngày.", "The router restarts by itself several times a day."),
    ("Xin hướng dẫn tôi cách cài đặt ứng dụng.", "Please show me how to install the app."),
    ("Tôi hài lòng với tốc độ mạng hiện tại.", "I am satisfied with the current network speed."),
    ("Cước chuyển vùng quốc tế được tính như thế nào?", "How are international roaming charges calculated?"),
    ("Tài khoản của tôi bị khóa sau ba lần nhập sai.", "My account was locked after three wrong attempts."),
    ("Tôi muốn nâng cấp tốc độ đường truyền.", "I want to upgrade my connection speed."),
    ("Hợp đồng của tôi hết hạn vào tháng mười hai.", "My contract expires in December."),
    ("Nhân viên tư vấn không giải quyết được vấn đề.", "The consultant could not solve the problem."),
    ("Tôi cần bản sao hợp đồng để làm thủ tục.", "I need a copy of the contract for paperwork."),
    ("Mạng bị mất kết nối từ tối hôm qua.", "The network has been down since last night."),
    ("Có thể thanh toán bằng thẻ tín dụng không?", "Can I pay by credit card?"),
    ("Tôi muốn chuyển quyền sở hữu thuê bao cho con trai.", "I want to transfer the subscription to my son."),
    ("Giá gói cước mới đã bao gồm thuế chưa?", "Does the price of the new plan include tax?"),
    ("Tôi đánh giá cao sự nhiệt tình của nhân viên.", "I appreciate the staff's enthusiasm."),
    ("Ứng dụng không hiển thị lịch sử giao dịch.", "The app does not show the transaction history."),
    ("Tôi phải chờ bao lâu để được hoàn tiền?", "How long do I have to wait for a refund?"),
    ("Sóng điện thoại yếu ở khu vực ngoại thành.", "The phone signal is weak in the suburbs."),
    ("Xin gửi cho tôi bảng giá các gói cước.", "Please send me the price list of the plans."),
    ("Tôi muốn tạm ngưng dịch vụ trong hai tháng.", "I want to suspend the service for two months."),
    ("Thời gian xử lý yêu cầu là bao lâu?", "How long does it take to process a request?"),
    ("Thiết bị mới của tôi không nhận thẻ sim.", "My new device does not recognize the SIM card."),
    ("Tôi đã đổi gói nhưng cước vẫn tính theo gói cũ.", "I changed plans but I am still billed for the old plan."),
    ("Cảm ơn công ty đã hỗ trợ kịp thời.", "Thank you for the timely support."),
    ("Tôi muốn đăng ký thêm một số điện thoại.", "I want to register an additional phone number."),
    ("Dung lượng dữ liệu hết trước cuối tháng.", "The data allowance runs out before the end of the month."),
    ("Khách hàng yêu cầu gọi lại vào giờ hành chính.", "The customer asked to be called back during office hours."),
    ("Tôi không hiểu các khoản phí trong hóa đơn.", "I do not understand the charges on the bill."),
]
