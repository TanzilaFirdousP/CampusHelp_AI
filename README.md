# CampusHelp AI

A small Retrieval-Augmented Generation (RAG) application that answers questions using information from a campus academic and hostel handbook.

The idea behind this project is simple: instead of asking a language model to answer campus-related questions from whatever it already knows, we first retrieve relevant sections from the handbook and then ask the model to answer using that material. This makes the answers more specific to the document and helps reduce confident, plausible-sounding guesses.

CampusHelp AI was built as a learning project to understand the different parts of a RAG pipeline — preparing a knowledge base, retrieving relevant information in different ways, passing that information to an LLM, and displaying the result through a simple interface.

## Demo
**Video walkthrough:** https://drive.google.com/drive/folders/1wBul_EwfnZQkZRBZy7_wtEg8z3IMP0Pp?usp=drive_link

{ The voiceover is inaudible hence i will write the explaination, the given video , the first example is to mainly demonstrate the difference between rag and no rag and semantic and keyword , the second to show the differneces in the hybrid semantic an dkeywork based retreival , note the keyword based retrieval uses BM25 , the semantic based retreival uses sentence transformers , and the hybrid one uses rrf , overall all these retreival methods ar eused to retreive the required chunks submitted to the llm using rag to maintain relavence }

## Application Preview

![CampusHelp AI application screenshot](screenshots/51b4fb62-7033-41ec-8e00-cd2e5fb4d631.png)
(Inference from lab_log.md)

## What does the application do?

CampusHelp AI lets a user ask questions about the information contained in a campus handbook. For example, a student could ask about attendance requirements, semester credit limits, or the purpose of a particular form.

The application offers four modes:

- **No RAG (Vanilla LLM):** sends the question directly to the language model, without retrieving handbook content. This acts as a baseline for comparison.
- **Keyword Search:** retrieves relevant handbook chunks using BM25.
- **Semantic Search:** retrieves chunks based on the meaning of the question using text embeddings and ChromaDB.
- **Hybrid Search:** combines the keyword and semantic rankings using Reciprocal Rank Fusion (RRF).

The last three modes are RAG-based. The No RAG option is included so that the difference between a general LLM response and a response grounded in the handbook can be observed.

## How the RAG pipeline works

At a high level, the application follows three steps:

1. **Indexing:** The handbook PDF is read, its text is split into smaller chunks, and those chunks are prepared for retrieval.
2. **Retrieval:** When a question is asked, one of the selected retrieval methods finds the most relevant chunks.
3. **Generation:** The retrieved chunks are passed to the language model along with the question. The model is instructed to answer only from the supplied context and cite the chunk IDs it uses.

This separation is important. The language model is responsible for generating a readable answer, but the retrieval system is responsible for finding the information that the answer should be based on.

## The three retrieval methods

One of the main parts of this assignment was implementing and comparing three ways of finding relevant information. All three methods work with the same set of handbook chunks, which makes the comparison more meaningful.

### 1. Keyword Search — BM25

Keyword Search looks for overlap between the words in the user's question and the words in the handbook chunks.

The project uses `rank_bm25` and its `BM25Okapi` implementation. The handbook chunks are tokenised, and BM25 assigns a relevance score to each chunk based on the query terms. The chunks with the highest scores are returned.

This method is useful when the question contains specific terms, form numbers, codes, or phrases that also appear in the document. For example, a query asking what **Form F1.7** is used for contains an exact identifier that keyword search can match.

Its limitation is that it may struggle when a user describes something differently from the way the handbook does. A question can have the right meaning but use none of the document's exact wording.

### 2. Semantic Search — Embeddings and ChromaDB

Semantic Search tries to match meaning rather than relying only on identical words.

The project uses the Hugging Face Sentence Transformers model `sentence-transformers/all-MiniLM-L6-v2` to convert each handbook chunk into an embedding — a numerical representation of its meaning. These embeddings, along with the original chunk text and IDs, are stored in a persistent ChromaDB collection.

When a user asks a question, the same embedding model converts the question into an embedding. ChromaDB then finds the stored chunk embeddings that are closest to it, using cosine distance in this project.

This is particularly useful for paraphrased or conceptual questions. A student might ask, "How many classes can I miss before becoming ineligible for my exams?" even if the handbook uses formal language about minimum attendance and examination eligibility. Semantic Search can still identify the relevant passage because it looks for related meaning, not just matching words.

The trade-off is that semantic similarity does not always guarantee that a chunk contains the exact detail being asked for. Specific codes and identifiers can sometimes be easier to find through keyword matching.

### 3. Hybrid Search — Reciprocal Rank Fusion (RRF)

Hybrid Search combines the results of Keyword Search and Semantic Search.

Rather than trying to directly compare BM25 scores with vector-search distances (which are on different scales), the project combines the *rank positions* of the chunks using Reciprocal Rank Fusion.

For each chunk, the RRF score is calculated as:

```text
RRF Score = 1 / (60 + keyword rank) + 1 / (60 + semantic rank)
```

A chunk receives a contribution from each result list in which it appears. A chunk that ranks highly in both lists receives a stronger combined score. If it does not appear in one of the lists, it receives no contribution from that list. The constant `60` is used to keep the rank-based contributions controlled.

The project retrieves the top three results from each individual method, combines their rankings, and returns the top `k` chunks based on the final RRF scores.

The benefit is that Hybrid Search can bring together exact-term matching and meaning-based matching. However, it is not guaranteed to win every query: the quality of its final results still depends on what the two individual methods retrieve.

## Project structure

```text
CampusHelp_AI/
│
├── app.py
├── backend.py
├── retriever.py
├── requirements.txt
│
├── data/
│   └── campus_handbook.pdf
│
├── chroma_db/
│   └── ...
│
├── screenshots/
│   └── ...
│
├── lab_log.md
└── README.md
```

### `retriever.py` — Preparing and searching the handbook

This is where the document-processing and retrieval logic lives.

It is responsible for:

- Reading the handbook PDF using `pypdf`.
- Splitting the extracted text into chunks using `RecursiveCharacterTextSplitter`.
- Using a chunk size of 500 characters with an overlap of 50 characters.
- Assigning IDs such as `chunk_0`, `chunk_1`, and so on.
- Building the BM25 index for keyword retrieval.
- Generating embeddings and storing them in ChromaDB for semantic retrieval.
- Implementing `keyword_search()`, `semantic_search()`, and `hybrid_search()`.

The file also calculates a fingerprint from the handbook text and the indexing configuration. It uses this to check whether the existing ChromaDB index can be reused or needs to be rebuilt. This avoids unnecessarily regenerating all the stored embeddings when the handbook and relevant settings have not changed.

### `backend.py` — Connecting retrieval to the language model

The backend is built using FastAPI. It connects the retrieval system to the language model and exposes an API that the frontend can call.

The main endpoint is:

```http
POST /ask
```

It accepts a JSON request containing a question and a search mode. The available modes are `keyword`, `semantic`, `hybrid`, and `none`.

Based on the selected mode, the backend either retrieves the top chunks or skips retrieval entirely. For the RAG modes, it places the retrieved chunk IDs and text into the prompt and instructs the model to:

- Answer using only the provided handbook context.
- Avoid inventing information or using outside knowledge.
- Cite the relevant chunk IDs.
- Return the specified fallback response if the answer is not available in the context.

The endpoint returns the generated answer, the selected search mode, and the retrieved source chunks. Keeping the source chunks in the response also allows the frontend to show exactly what information was supplied to the model.

The project uses `InferenceClient` from `huggingface_hub`, configured with the Groq-compatible API endpoint and the `openai/gpt-oss-20b` model. The API key is loaded from an environment variable rather than being written directly into the source code.

There is also a simple `GET /` route to check that the backend is running.

### `app.py` — The user interface

The frontend is built using Streamlit, so the application can be made interactive entirely in Python.

It provides:

- The CampusHelp AI title and a short description.
- A selector for the four search modes.
- A text area where the user can enter a question.
- An Ask button to submit the question.
- An answer section to display the model's response.
- An expandable **View Retrieved Sources** section showing the IDs and text of the retrieved chunks.

The frontend sends a POST request to the FastAPI `/ask` endpoint and displays the response. It also handles common situations such as an empty question, a backend connection failure, and a request timeout.

### `lab_log.md` — Recording the experiments

The lab log records the questions used to compare the retrieval methods, the outputs observed in each mode, and the conclusions drawn from those results.

It is useful alongside the application because it documents not just whether the system runs, but how the retrieval methods behaved on actual questions.

### `requirements.txt` — Project dependencies

This file lists the Python libraries needed to run the project, including ChromaDB, Sentence Transformers, BM25, FastAPI, Streamlit, Hugging Face Hub, and the supporting PDF, environment-variable, and HTTP libraries.

## What I learned from the experiments

The assignment involved testing four types of questions using all four application modes. The observations below are from the experiments recorded in `lab_log.md`.

| Query type | What happened |
|---|---|
| Exact-match — "What is Form F1.7 used for?" | Keyword and Hybrid Search returned the more specific answer, while Semantic Search also found the correct information. |
| Conceptual — "How many classes can I miss before becoming ineligible for my exams?" | Semantic Search performed best. It found the attendance rule even though the question used different wording. Keyword and Hybrid Search did not retrieve the required information in their top results. |
| Mixed — "What happens if I have less than 75% attendance and cannot appear for my end-semester examination?" | All three retrieval methods found the relevant attendance rule and returned consistent answers. |
| Standard factual — maximum semester credits for a full-time B.Tech student | All three retrieval methods found the correct limit of 30 credits. |

A few things stood out while comparing the results.

**Keyword Search is not necessarily the simplest or weakest option.** For questions containing an exact form number or a specific identifier, matching the actual words in the document can be very effective.

**Semantic Search becomes useful when the wording changes.** The attendance experiment was a good example. The question did not use the handbook's formal phrasing, but the embedding-based search still found the relevant attendance policy.

**Hybrid Search is a combination, not a guarantee.** It performed well on the exact-match, mixed, and standard factual questions. However, on the conceptual attendance question, it did not retrieve the relevant chunk in its top results, even though Semantic Search did. Combining two methods can improve retrieval, but it does not automatically make every result better.

The No RAG comparisons were just as important. For some questions, the model produced answers based on generic university policies or assumptions. For example, it gave a typical credit limit of around 24 credits when the handbook specified 30. In another case, it suggested possible attendance exceptions and supplementary examination options that were not established by the handbook.

These responses were not necessarily unreasonable in a general university context, but they were not reliable answers to questions about this particular campus. That is the distinction this project helped demonstrate: an answer can sound convincing and still be wrong for the document or institution being asked about.

Overall, the biggest takeaway was that a RAG system is not just an LLM with a document attached to it. The quality of the document preparation, chunking, retrieval strategy, and context passed to the model all affect the final answer.

## Running the project locally

### 1. Clone the repository and enter the project directory

```bash
git clone <YOUR_REPOSITORY_URL>
cd CampusHelp_AI
```

### 2. Create and activate a virtual environment

```bash
python -m venv .venv
```

On Windows:

```bash
.venv\Scripts\activate
```

On macOS/Linux:

```bash
source .venv/bin/activate
```

### 3. Install the dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure the API key

Create a `.env` file in the project root:

```env
GROQ_API_KEY=your_api_key_here
```

The key is required by the backend. Do not commit your `.env` file or share the key publicly.

### 5. Start the backend

From the project root, run:

```bash
uvicorn backend:app --reload
```

The FastAPI server will be available at:

```text
http://localhost:8000
```

You can also open the interactive API documentation at:

```text
http://localhost:8000/docs
```

### 6. Start the frontend

Open a second terminal, activate the same virtual environment, and run:

```bash
streamlit run app.py
```

Streamlit will provide a local URL in the terminal. Open it in your browser to use CampusHelp AI.

**Note:** The first run may take longer because the embedding model needs to be downloaded and the ChromaDB index may need to be created. The project expects the handbook at `data/campus_handbook.pdf` and uses `chroma_db/` for its persistent vector store.

## Tech stack

- **Python** — main programming language
- **PyPDF** — extracting text from the handbook PDF
- **LangChain Text Splitters** — splitting the handbook into overlapping chunks
- **Sentence Transformers** — generating text embeddings
- **ChromaDB** — storing embeddings and retrieving semantically similar chunks
- **rank-bm25** — keyword-based retrieval
- **FastAPI** — backend API
- **Hugging Face Hub `InferenceClient`** — communicating with the configured LLM endpoint
- **Groq API** — inference endpoint used by the current backend configuration
- **Streamlit** — frontend interface

## References

- Gao et al. (2023/2024), [Retrieval-Augmented Generation for Large Language Models: A Survey](https://arxiv.org/abs/2312.10997).
- Lewis et al. (2020), [Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks](https://arxiv.org/abs/2005.11401).
- Cormack, Clarke, and Büttcher (2009), *Reciprocal Rank Fusion outperforms Condorcet and individual Rank Learning Methods*.
- Karpukhin et al. (2020), [Dense Passage Retrieval for Open-Domain Question Answering](https://arxiv.org/abs/2004.04906).

---

*Built as part of Project Vectorforge — a hands-on learning exercise in understanding and implementing Retrieval-Augmented Generation.*
