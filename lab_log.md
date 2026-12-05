# CampusHelp AI — Experimental Lab Log

## 1. Experiment Setup

**Objective:** To evaluate the performance of different retrieval strategies in a Retrieval-Augmented Generation (RAG) system built around the campus handbook.

**Dataset:** Campus Handbook (9 pages)

**Document processing and indexing:**
- Chunk size: 500 characters
- Chunk overlap: 50 characters
- Total chunks: 64
- Chunk IDs: `chunk_0` to `chunk_63`
- Embedding model: `sentence-transformers/all-MiniLM-L6-v2`
- Vector database: ChromaDB
- Keyword retrieval: BM25
- Hybrid retrieval: Reciprocal Rank Fusion (RRF)

**Modes tested:**
1. No RAG (Vanilla LLM)
2. Keyword Search
3. Semantic Search
4. Hybrid Search

Each question was tested using all four modes.

---

## 2. Experiment 1 — Exact-match Query

**Query:**

"What is Form F1.7 used for?"

### A. No RAG

**Output:** No output was displayed by the application.

### B. Keyword Search

**Output:**

"Form F1.7 is the Summer Session Course Re-Registration Form, used to re-register for an FF or FA course during the summer session."

**Cited chunks:** `chunk_62`, `chunk_35`

### C. Semantic Search

**Output:**

"Form F1.7 is the Summer Session Course Re-Registration Form used for re-registering a student in a summer-session course."

**Cited chunks:** `chunk_35`

### D. Hybrid Search

**Output:**

"Form F1.7 is the Summer Session Course Re-Registration Form, used to re-register for an FF or FA course during the summer session."

**Cited chunks:** `chunk_62`, `chunk_35`

### Observation

All three retrieval-based approaches produced the correct answer. Keyword and Hybrid Search included the more specific reference to FF and FA courses, while Semantic Search returned a shorter but still relevant answer.

---

## 3. Experiment 2 — Conceptual / Paraphrased Query

**Query:**

"How many classes can I miss before becoming ineligible for my exams?"

### A. No RAG

**Output (summary of observed response):**

The model generated generic university attendance advice. It mentioned possible absence policies of 20–30%, suggested that missing 3–5 classes could affect eligibility, and discussed general attendance rules.

The response was not grounded in the campus handbook.

### B. Keyword Search

**Output:**

"I could not find this information in the campus handbook."

**Retrieved chunks:** `chunk_32`, `chunk_31`, `chunk_30`

### C. Semantic Search

**Output (summary of observed response):**

The model correctly explained that students must maintain at least 75% attendance and can miss up to 25% of classes. Falling below the attendance requirement makes students ineligible for the end-semester examination and results in an FA grade. It also mentioned approved leave activities.

**Cited chunk:** `chunk_24`

### D. Hybrid Search

**Output:**

"I could not find this information in the campus handbook."

**Retrieved chunks:** `chunk_32`, `chunk_31`, `chunk_30`

### Observation

Semantic Search performed best for this conceptual question. Although the question did not directly use the handbook's formal wording, semantic retrieval identified the relevant attendance policy. Keyword and Hybrid Search failed to retrieve the required information in their top results.

This experiment also demonstrated the risk of using a language model without retrieval: the No RAG response sounded plausible but contained unsupported information.

---

## 4. Experiment 3 — Mixed Query

**Query:**

"What happens if I have less than 75% attendance and cannot appear for my end-semester examination?"

### A. No RAG

**Output (summary of observed response):**

The model gave a generic answer based on typical university policies. It suggested that a student might be barred from the examination, receive a failing or no-mark result, become eligible for a supplementary examination, or possibly obtain a waiver.

These possibilities were not established by the campus handbook.

### B. Keyword Search

**Output:**

Students with attendance below 75% cannot appear for the end-semester examination and receive an FA grade.

**Cited chunk:** `chunk_24`

### C. Semantic Search

**Output:**

Students with attendance below 75% cannot appear for the end-semester examination and receive an FA grade.

**Cited chunk:** `chunk_24`

### D. Hybrid Search

**Output:**

Students with attendance below 75% cannot appear for the end-semester examination and receive an FA grade.

**Cited chunk:** `chunk_24`

### Observation

All three retrieval methods successfully identified the relevant attendance rule. The RAG-based answers were consistent with the handbook, whereas the No RAG response introduced possibilities such as waivers and supplementary examinations that were not supported by the retrieved document.

---

## 5. Experiment 4 — Standard Factual Query

**Query:**

"What is the maximum number of credits a full-time B.Tech student can register for in a semester?"

### A. No RAG

**Output (summary of observed response):**

The model stated that most Indian engineering colleges allow students to register for approximately 20–24 credits per semester, giving 24 credits as a typical upper limit.

This was incorrect for the campus handbook.

### B. Keyword Search

**Output:**

A full-time B.Tech student can register for a maximum of 30 credits in a semester.

**Cited chunk:** `chunk_10`

### C. Semantic Search

**Output:**

A full-time B.Tech student can register for up to 30 credits per semester. The response also mentioned a 16-credit limit for the Summer Session.

**Cited chunk:** `chunk_10`

### D. Hybrid Search

**Output:**

A full-time B.Tech student can register for a maximum of 30 credits in a semester.

**Cited chunk:** `chunk_10`

### Observation

All three retrieval methods returned the correct semester credit limit. The No RAG response relied on a generic assumption about engineering colleges and returned an incorrect value.

---

## 6. Overall Experimental Conclusion

The experiments demonstrated that retrieval plays an important role in grounding language-model responses in institution-specific information.

Keyword Search performed well for queries containing exact terms and identifiers, while Semantic Search was more effective for conceptual and paraphrased questions. Hybrid Search combined the two ranking methods and performed well on several queries, but did not consistently outperform the individual methods.

The experiments also highlighted that a language model can produce convincing answers that are factually incorrect for a particular institution. Providing relevant handbook chunks significantly improved the accuracy and reliability of the responses.

The results suggest that the effectiveness of a RAG system depends not only on the language model but also on the retrieval method and the relevance of the context supplied to it.

---

## 7. Additional Experiments and Reading Notes

**Unanswerable query test:** To be documented after testing the No RAG and Hybrid modes with a question whose answer is absent from the handbook.

**Research takeaways:** To be added after reviewing Section II of Gao et al., *Retrieval-Augmented Generation for Large Language Models: A Survey*.