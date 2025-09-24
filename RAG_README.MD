# RAG Mini-System README (BM25 Only)

## Overview
This project implements a small Retrieval-Augmented Generation (RAG) system over `data/corpus/docs.jsonl`. 
It retrieves relevant text using BM25 and extracts short answers from the most relevant document.

---

## Retrieval Method
- **BM25** from `rank_bm25` library
- Lightweight and CPU-friendly
- Indexes all documents in the corpus
- For each question, retrieves the document with the highest BM25 score

---

## Answer Generation
- No LLM is used; answers are generated using a simple heuristic:
  - Split the top-ranked document into sentences
  - Return the **first sentence**
  - Limit answer length to **20 words**
- If BM25 fails to find a relevant document, the answer is `"Not found"`

---

## Anti-Hallucination Measures
- Since no LLM is used, the system cannot hallucinate
- Answers are always **grounded in retrieved documents**
- The 20-word cap keeps answers concise

---

## Small Experiment
- Tried limiting the answer length to 10, 20, and 30 words
- 20-word limit produced concise but complete answers
- Using more words sometimes included unnecessary context

---

## Failure Case
- If the top-ranked document contains multiple sentences before the main fact, the first sentence may not fully answer the question
- Future improvement: 
  - Retrieve top-K documents and combine sentences
  - Optionally use a small LLM to generate a concise answer from retrieved docs

---

## Run Instructions
```bash
pip install -r requirements.txt
python src/rag_answer.py
# Output: submissions/rag_answers.json
