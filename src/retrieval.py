"""Example selection: random, BM25, TA-BM25 and the ablation variants.

Pool rows use the keys id, source and target, and must be sorted by id.
TA-BM25 multiplies the IDF of a source bigram t by p(t) = (changed + 1) / (df + 2), where
`changed` counts pool examples whose target side no longer contains t.
"""
from collections import Counter
import math
import random
import unicodedata

BM25_K1 = 1.5
BM25_B = 0.75
RERANK_SHORTLIST = 20


def bigrams(text):
    """Character bigram counts after NFC, without whitespace and punctuation."""
    chars = "".join(
        char for char in unicodedata.normalize("NFC", text)
        if not char.isspace() and not unicodedata.category(char).startswith("P")
    )
    return Counter(chars[i:i + 2] for i in range(len(chars) - 1))


class Retriever:
    """Select k examples for a source sentence. All weights are fitted on the pool only.

    Methods: none, random, bm25, ta, frequency (IDF squared), shuffle (p permuted among
    terms with equal df), alpha:<a> (IDF * ((1 - a) + a * p)), coverage, rerank.
    """

    def __init__(self, pool):
        self.pool = pool
        terms = [bigrams(row["source"]) for row in pool]
        average = sum(sum(t.values()) for t in terms) / len(pool)
        self.documents = [
            (row, t, BM25_K1 * (1 - BM25_B + BM25_B * sum(t.values()) / average))
            for row, t in zip(pool, terms)
        ]
        self.df = Counter(term for t in terms for term in t)
        self.idf = {
            term: math.log1p((len(pool) - n + 0.5) / (n + 0.5)) for term, n in self.df.items()
        }
        changed = Counter()
        self.missing = {}
        for row, t in zip(pool, terms):
            absent = t.keys() - bigrams(row["target"]).keys()
            self.missing[row["id"]] = absent
            changed.update(absent)
        self.prob = {t: (changed[t] + 1) / (n + 2) for t, n in self.df.items()}
        self.tables = {}

    def weights(self, method, seed=None):
        key = (method, seed if method == "shuffle" else None)
        if key not in self.tables:
            if method == "bm25":
                table = self.idf
            elif method == "ta":
                table = {t: self.idf[t] * self.prob[t] for t in self.df}
            elif method == "frequency":
                table = {t: self.idf[t] ** 2 for t in self.df}
            elif method == "shuffle":
                shuffled = self.shuffled_prob(seed)
                table = {t: self.idf[t] * shuffled[t] for t in self.df}
            elif method.startswith("alpha:"):
                a = float(method.removeprefix("alpha:"))
                table = {t: self.idf[t] * ((1 - a) + a * self.prob[t]) for t in self.df}
            else:
                raise ValueError(f"Unknown retrieval method: {method}")
            self.tables[key] = table
        return self.tables[key]

    def shuffled_prob(self, seed):
        groups = {}
        for term in sorted(self.df):
            groups.setdefault(self.df[term], []).append(term)
        rng = random.Random(seed)
        shuffled = {}
        for count in sorted(groups):
            values = [self.prob[t] for t in groups[count]]
            rng.shuffle(values)
            shuffled.update(zip(groups[count], values))
        return shuffled

    def rank(self, source, weights):
        """Score the whole pool. Ties are broken by ascending id."""
        query = sorted(bigrams(source).keys() & weights.keys())
        scored = [
            (row, sum(weights[t] * terms[t] * (BM25_K1 + 1) / (terms[t] + length)
                      for t in query if t in terms))
            for row, terms, length in self.documents
        ]
        return sorted(scored, key=lambda item: (-item[1], item[0]["id"]))

    def coverage(self, source, k):
        """Greedily add the example covering the most uncovered TA weight. Ties follow BM25."""
        weights = self.weights("ta")
        terms = {row["id"]: t for row, t, _ in self.documents}
        uncovered = bigrams(source).keys() & self.idf.keys()
        remaining = self.rank(source, self.idf)
        selected = []
        for _ in range(k):
            def gain(item):
                return sum(weights[t] for t in sorted(uncovered.intersection(terms[item[0]["id"]])))
            best = max(remaining, key=gain)
            selected.append((best[0], gain(best)))
            uncovered.difference_update(terms[best[0]["id"]])
            remaining.remove(best)
        return selected

    def rerank(self, source, k):
        """Rerank the BM25 shortlist with a bonus for query terms changed in translation."""
        weights = self.weights("ta")
        features = {row["id"]: (terms, length) for row, terms, length in self.documents}
        query = bigrams(source).keys()
        scored = []
        for row, score in self.rank(source, self.idf)[:RERANK_SHORTLIST]:
            terms, length = features[row["id"]]
            bonus = sum(weights[t] * terms[t] * (BM25_K1 + 1) / (terms[t] + length)
                        for t in sorted(query & self.missing[row["id"]]))
            scored.append((row, score + bonus))
        return sorted(scored, key=lambda item: -item[1])[:k]

    def select(self, row, method, k, seed):
        """Return k (example, score) pairs. Scores are None for random selection."""
        if method == "none":
            return []
        if method == "random":
            rng = random.Random(f"{seed}:{row['id']}")
            return [(example, None) for example in rng.sample(self.pool, k)]
        if method == "coverage":
            return self.coverage(row["source"], k)
        if method == "rerank":
            return self.rerank(row["source"], k)
        return self.rank(row["source"], self.weights(method, seed))[:k]
