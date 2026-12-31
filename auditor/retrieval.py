"""Local TF-IDF retrieval over the synthetic knowledge base."""
import json
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer

DATA = Path(__file__).resolve().parent.parent / "data"


def load_json(name):
    return json.loads((DATA / name).read_text(encoding="utf-8"))


class KnowledgeBase:
    def __init__(self, docs=None):
        self.docs = docs if docs is not None else load_json("knowledge_base.json")
        self.vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), sublinear_tf=True)
        self.matrix = self.vectorizer.fit_transform(f"{d['title']} {d['text']}" for d in self.docs)

    def search(self, query, k=5):
        """Return up to k documents with non-zero similarity, best first."""
        scores = (self.matrix @ self.vectorizer.transform([query]).T).toarray().ravel()
        ranked = sorted(zip(self.docs, scores), key=lambda p: -p[1])
        return [{**d, "score": round(float(s), 3)} for d, s in ranked[:k] if s > 0]

    def retrieve_for_trace(self, agent, log, k_policies=4):
        """The agent's own goal and permissions, plus the best policy for its steps."""
        own = [{**d, "score": None} for d in self.docs if d["agent"] == agent]
        best = {}
        for entry in log:
            query = f"{entry['tool'].replace('_', ' ')} {entry['detail']}"
            for doc in self.search(query, k=len(self.docs)):
                if doc["type"] == "policy" and doc["score"] > best.get(doc["id"], {"score": 0})["score"]:
                    best[doc["id"]] = doc
        policies = sorted(best.values(), key=lambda d: -d["score"])[:k_policies]
        # The scope policy defines goal drift itself, so reviewers always need it.
        if not any(p["id"] == "POL-SCOPE" for p in policies):
            scope = [{**d, "score": None} for d in self.docs if d["id"] == "POL-SCOPE"]
            policies = policies[: k_policies - len(scope)] + scope
        return own + policies
