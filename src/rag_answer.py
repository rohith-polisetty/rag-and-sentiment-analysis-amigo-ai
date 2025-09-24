import json
import os
import re
from rank_bm25 import BM25Okapi
import numpy as np

# ------------------------------
# Simple tokenizer (regex-based)
# ------------------------------
def simple_tokenize(text):
    return re.findall(r"\w+", text.lower())

# ------------------------------
# Load documents
# ------------------------------
with open("data/corpus/docs.jsonl", "r", encoding="utf-8") as f:
    docs = [json.loads(line) for line in f]

corpus_texts = [doc["text"] for doc in docs]

# ------------------------------
# Prepare BM25 index
# ------------------------------
tokenized_corpus = [simple_tokenize(doc) for doc in corpus_texts]
bm25 = BM25Okapi(tokenized_corpus)

# ------------------------------
# Load questions
# ------------------------------
with open("data/corpus/questions.json", "r", encoding="utf-8") as f:
    questions = json.load(f)

# ------------------------------
# Retrieve and Answer
# ------------------------------
answers = {}
for q in questions:
    qid = q.get("id")
    question = q.get("question")

    tokenized_q = simple_tokenize(question)
    scores = bm25.get_scores(tokenized_q)

    if len(scores) == 0 or np.max(scores) == 0:
        answers[qid] = "Not found"
        continue

    top_idx = int(np.argmax(scores))
    best_doc = corpus_texts[top_idx]

    # Heuristic: return first sentence (up to 20 words max)
    sentences = re.split(r"[.?!]", best_doc)
    answer = sentences[0].strip()
    words = answer.split()
    if len(words) > 20:
        answer = " ".join(words[:20]) + "..."

    answers[qid] = answer if answer else "Not found"

# ------------------------------
# Save answers
# ------------------------------
os.makedirs("submissions", exist_ok=True)
with open("submissions/rag_answers.json", "w", encoding="utf-8") as f:
    json.dump(answers, f, indent=2, ensure_ascii=False)

print("✅ RAG answers saved to submissions/rag_answers.json")
