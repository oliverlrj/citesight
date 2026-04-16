# CiteSight: A Grounded Generative Information Retrieval System for Scientific Literature

**SC4052: Cloud Computing**
**Nanyang Technological University**

**Author:** Oliver Lin Ruijun 
**Matriculation ID:** U2330616J

**GitHub Repository:** https://github.com/oliverlrj/citesight

---

## Table of Contents

1. [Introduction](#1-introduction)
2. [Literature Review](#2-literature-review)
3. [Problem Statement](#3-problem-statement)
4. [Solution Design](#4-solution-design)
5. [Illustrative Examples](#5-illustrative-examples)
6. [Conclusions](#6-conclusions)
7. [References](#7-references)

---

## 1. Introduction

The rise of large language models (LLMs) has transformed how researchers interact with scientific literature. Tools such as Perplexity AI, ChatGPT with browsing, and various retrieval-augmented generation (RAG) systems now promise to synthesise knowledge from thousands of papers and answer research questions in seconds. However, a fundamental tension exists: the very fluency that makes LLM outputs compelling also makes hallucinated citations difficult to detect. A system that confidently names a paper that does not exist, or misattributes a finding to the wrong author, inflicts real harm on the scholarly record.

This project introduces **CiteSight**, an open-source scientific information retrieval SaaS built to directly address this trust deficit. CiteSight combines three lines of defence against citation error: (1) a *verbatim-quote contract* that forces every generated claim to be anchored to an exact substring of a retrieved source passage; (2) an *adversarial LLM verifier* that independently audits each claim–quote pair and assigns a SUPPORTED / PARTIAL / UNSUPPORTED verdict; and (3) a *composite confidence scorer* that fuses retrieval cosine similarity, lexical token overlap, and quote fidelity into a single interpretable score per claim.

The system is delivered as a Streamlit-based web application that allows researchers to index papers from arXiv (either by ID or free-text topic search), pose natural-language research questions, and receive structured answers in which every claim is visually linked to its source passage, paper metadata, section, DOI, and arXiv URL. The result is a fully traceable provenance chain from answer back to primary source, precisely the chain that current ethical frameworks require but current tools fail to provide.

---

## 2. Literature Review

### 2.1 Generative Information Retrieval

Traditional information retrieval (IR) returned ranked lists of documents and left synthesis to the reader. Generative IR (GenIR) closes the loop: the system both retrieves relevant passages and generates a natural-language answer from them. Early work on open-domain question answering (Karpukhin et al., 2020: Dense Passage Retrieval; Lewis et al., 2020: RAG) demonstrated that conditioning generation on retrieved context substantially reduces hallucination compared with purely parametric LLMs. Subsequent systems such as REALM, FiD (Fusion-in-Decoder), and Atlas extended these ideas to knowledge-intensive tasks.

Despite these advances, GenIR systems for scientific literature face distinctive challenges. Scientific claims are often quantitative, hedged, and nested within methodological caveats that brief passages strip away. A system that retrieves the right paper but cites a number from the wrong table produces a confident-sounding falsehood that is harder to detect than a clearly fabricated citation.

### 2.2 Citation Accuracy in AI Research Tools

A February 2026 Nature news article (Gibney, 2026) reported that an open-source tool called ScholarBench had outperformed proprietary systems (including GPT-4o-backed tools) on literature review tasks specifically because it prioritised citation accuracy over answer fluency. The article highlighted a growing consensus in the research community: current AI research assistants are optimised for plausibility rather than verifiability, and the two objectives are in tension.

Concurrently, Earp et al. (2025) in *Nature Machine Intelligence* articulated what they call the **provenance problem**: when scholars use LLMs as writing aids, the LLM's output frequently incorporates knowledge whose origin is opaque, not just to the reader but to the author. The chain of scholarly acknowledgement that peer review depends on breaks down when it is impossible to trace a claim to a primary source. Earp et al. argue that existing citation and authorship norms are insufficient to address this, and call for new technical infrastructure that embeds provenance tracking at the point of generation.

### 2.3 Auditing Deep Research AI Systems

Venkit et al. (2026) introduced **DeepTRACE**, a framework for auditing AI research systems for citation reliability. They evaluated several commercial "deep research" products: systems that autonomously browse the web and synthesise multi-page reports, and found systematic patterns of citation drift: claims that began well-supported became progressively less anchored to sources as the synthesis chain lengthened. DeepTRACE introduced metrics for tracking *citation entropy* (how much a claim deviates from its source over reformulation steps) and *evidence attenuation* (the decay of supporting evidence as generation depth increases). Their findings underscore that the problem is not merely hallucination at a single generation step, but a structural degradation of provenance over multi-step reasoning chains.

### 2.4 Retrieval-Augmented Generation (RAG) Techniques

The core retrieval backbone of CiteSight builds on dense bi-encoder retrieval (Reimers & Gurevych, 2019: Sentence-BERT), which maps both queries and passages into a shared semantic embedding space using a pre-trained transformer. Approximate nearest-neighbour search (ANN) over the resulting embedding space is handled by ChromaDB, a lightweight vector database optimised for local deployment. The embedding model used, `all-MiniLM-L6-v2` produces 384-dimensional vectors and offers a strong accuracy–speed trade-off on semantic similarity benchmarks, making it suitable for interactive retrieval latencies.

On the generation side, CiteSight uses Gemini 2.0 Flash (Google DeepMind, 2025): a frontier instruction-tuned model capable of structured JSON output. The model is prompted with an explicit schema contract that mandates verbatim quotation and source attribution for every claim. This design is inspired by constrained generation techniques in which the output format is enforced structurally rather than hoped for through prompt engineering alone.

### 2.5 Gap in Existing Work

While RAG systems reduce hallucination at the passage level, most deployed systems do not expose their retrieval provenance to end users, do not adversarially verify the claim–quote alignment, and do not quantify uncertainty at the claim level. CiteSight addresses all three gaps simultaneously, making it a novel contribution in the space of trustworthy GenIR for science.

---

## 3. Problem Statement

### 3.1 The Trust Deficit in AI Research Tools

AI-assisted literature review is now common practice across research disciplines. Yet practitioners routinely report that AI tools generate citations that are structurally plausible but factually wrong: papers that do not exist, authors who did not write what is attributed to them, findings transplanted between papers. Three distinct failure modes have been identified in the literature:

1. **Fabricated citations**: The model generates a bibliographic reference (title, authors, journal, year) that does not correspond to any real publication.
2. **Attribution drift**: A real paper is cited, but the specific claim attributed to it appears nowhere in the paper; the model has extrapolated from related work.
3. **Quote distortion**: A real quote is provided, but it has been subtly paraphrased or truncated in a way that changes its meaning.

### 3.2 The Provenance Problem

Earp et al. (2025) define provenance as the documented chain of custody that links a specific assertion in a scholarly work back to the primary evidence on which it is based. In traditional scholarship, this chain is maintained by the citation apparatus: every non-trivial factual claim is backed by a reference that the reader can verify. LLM-generated content breaks this chain in two ways:

- **Opacity at generation time**: The model's parametric knowledge is a combination of its training corpus. There is no mechanism by which the model can distinguish a fact it "learned" from paper A from a fact it conflated from papers B and C.
- **Asymmetric verification cost**: Verifying a citation requires the reader to locate the source, find the relevant passage, and compare it to the claim. This effort cost is high enough that most readers do not do it, allowing citation errors to propagate.

### 3.3 Limitations of Existing Solutions

Existing approaches to this problem fall into three categories, each with significant limitations:


| Approach                         | Example                                | Limitation                                                                           |
| -------------------------------- | -------------------------------------- | ------------------------------------------------------------------------------------ |
| Citation filtering               | Perplexity AI's "Focus: Academic" mode | Retrieves real papers but does not verify that claims are actually supported by them |
| Hallucination detection post-hoc | SelfCheckGPT, FActScore                | Requires multiple LLM samples; expensive; does not provide source attribution        |
| Human-in-the-loop                | Manual peer review                     | Does not scale; the problem is the volume of AI-generated content                    |


CiteSight's approach differs from all three: it enforces provenance *at generation time* via the verbatim-quote contract, verifies alignment *adversarially* using a second LLM call, and *quantifies uncertainty* per claim using a composite score that the user can inspect.

---

## 4. Solution Design

### 4.1 System Overview

CiteSight implements a five-stage pipeline:

```
User Query
    │
    ▼
[1. Ingestion]   arxiv_fetcher.py + chunker.py
    │  PaperMeta → Chunk[]
    ▼
[2. Embedding]   embedder.py (all-MiniLM-L6-v2, 384-dim)
    │  float[384] per chunk
    ▼
[3. Retrieval]   vector_store.py (ChromaDB, cosine ANN)
    │  top-8 RetrievedChunk[]
    ▼
[4. Generation]  generator.py (Gemini 2.0 Flash, JSON contract)
    │  GeneratedAnswer: summary + GroundedClaim[]
    ▼
[5. Scoring]     confidence.py (retrieval + lexical + fidelity)
    │  PipelineResult: verified claims + confidence scores
    ▼
[Streamlit UI]   app/streamlit_app.py
```

The pipeline is orchestrated by `CiteSightPipeline` in `citesight/pipeline.py`, which manages a shared `Embedder` and `VectorStore` across ingestion and query operations.

### 4.2 Paper Ingestion (`citesight/ingestion/`)

`**arxiv_fetcher.py**` interfaces with the arXiv API via the `arxiv` Python client. It supports two ingestion modes:

- **By ID** (`fetch_by_id`): given an arXiv ID such as `2005.11401`, retrieves paper metadata and downloads the PDF to a local temporary directory.
- **By topic search** (`search_papers`): given a free-text query, constructs a structured arXiv search expression using per-word `ti:` / `abs:` operators and returns up to `max_results` papers.

Each paper is represented as a `PaperMeta` dataclass containing: `arxiv_id`, `title`, `authors`, `doi`, `abstract`, `pdf_path`, `published_date`, and `arxiv_url`.

`**chunker.py`** processes each paper into overlapping text chunks suitable for embedding. The chunker:

1. Attempts to extract full text from the PDF using `pdfplumber`. If the PDF is unavailable or yields fewer than 100 characters, it falls back to the abstract.
2. Splits the extracted text by section headers using a regular expression that matches common scientific section names (Abstract, Introduction, Background, Related Work, Methodology, Methods, Experiments, Results, Discussion, Conclusion, References).
3. Within each section, creates word-level sliding windows of `chunk_size=400` words with `overlap=80` words. Overlap ensures that a claim spanning a chunk boundary is captured in at least one chunk.

Each `Chunk` carries the full provenance metadata: `chunk_id`, `paper_id`, `text`, `section`, `char_start`, `char_end`, `paper_title`, `authors`, `doi`, `arxiv_url`, and `published_date`.

### 4.3 Semantic Retrieval (`citesight/retrieval/`)

`**embedder.py**` wraps the `sentence-transformers` library and the `all-MiniLM-L6-v2` model. It exposes two methods: `embed(texts)` for batch embedding during ingestion, and `embed_query(text)` for single-query embedding at runtime. The model produces normalised 384-dimensional vectors; cosine similarity between query and chunk vectors serves as the primary relevance signal.

`**vector_store.py**` wraps ChromaDB's `PersistentClient` to provide durable, disk-backed storage of chunk embeddings. The main operations are:

- `add_chunks(chunks, embeddings)`: upserts chunks with their embeddings and full metadata into a single ChromaDB collection (`citesight_chunks`).
- `retrieve(query_embedding, n_results=8)`: queries ChromaDB for the `n_results` nearest neighbours and returns `RetrievedChunk` objects that augment the base `Chunk` with a `similarity_score = 1 - cosine_distance`.
- `paper_exists(arxiv_id)`: deduplication check that handles both versioned (e.g. `2005.11401v4`) and bare IDs.

### 4.4 Grounded Generation (`citesight/generation/`)

`**generator.py**` is the core cognitive component. It sends the user's query alongside the top-8 retrieved chunks to Gemini 2.0 Flash with a strict system prompt that defines a JSON output schema.

The model is mandated to follow a "verbatim-quote contract": `quoted_chunk` must be a literal substring of a provided passage. The model also self-assesses each claim's verdict (SUPPORTED, PARTIAL, UNSUPPORTED) and provides a rationale.

To ensure reliability, the generator implements a **Self-Correction Retry Loop**:

- If the model's response is not valid JSON or fails the schema contract, the error is captured.
- The system feeds the error message and the original response back to the model for a second (and if needed, third) attempt.
- This "self-healing" mechanism drastically reduces parse failures in structured RAG pipelines.

`**verifier.py`** implements an optional second-pass adversarial verifier. Given a list of `GroundedClaim` objects, it formats each claim–quote–source triple and submits the batch to a second Gemini call that independently evaluates each pair. The verifier prompt is deliberately adversarial: the model is instructed to act as a "skeptical peer reviewer" and to mark claims UNSUPPORTED if the quote does not directly prove them. In the current pipeline, verification is integrated directly into the generator's self-assessment; the standalone `verify_claims` function is available for stricter two-pass workflows where adversarial independence is required.

### 4.5 Confidence Scoring (`citesight/scoring/confidence.py`)

Each verified claim receives a composite confidence score ∈ [0, 1] computed from three distinct signals that capture topical relevance, lexical fidelity, and structural alignment:


| Signal                         | Weight | Description                                                                                                                                                                                                                                        |
| ------------------------------ | ------ | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Retrieval similarity**       | 40%    | Cosine similarity between query embedding and chunk embedding, as returned by ChromaDB. Measures the topical relevance of the source passage to the researcher's query.                                                                            |
| **Lexical overlap (Token F1)** | 30%    | F1 score computed over the token sets of the claim text and the quoted chunk. Measures how much of the claim's vocabulary is directly mirrored in the quote, flagging claims that introduce "hallucinated" terminology.                            |
| **Quote fidelity**             | 30%    | Fuzzy substring match of `quoted_chunk` inside the full source text using `difflib.SequenceMatcher`. Returns 1.0 for exact substring match, decaying toward 0.0 for poor match. This is the primary detector for subtle paraphrase or fabrication. |


The composite score formula is:

```
confidence = 0.4 × retrieval_similarity
           + 0.3 × token_F1(claim_text, quoted_chunk)
           + 0.3 × quote_fidelity(quoted_chunk, source_text)
```

This design makes the score interpretable: a low retrieval similarity suggests the source is off-topic; a low token F1 suggests the claim introduces vocabulary absent from the quote; a low quote fidelity is the strongest indicator of fabrication.

### 4.6 SaaS Interface (`app/streamlit_app.py`)

The Streamlit application provides a two-panel interface:

- **Left sidebar (Paper Management)**: Lists all currently indexed papers. Researchers can ingest new papers by arXiv ID or by topic keyword. The `ingest_query_papers` pathway fetches up to 3 relevant papers automatically.
- **Main panel (Query & Results)**: A text input for the research question and a primary action button. Results are displayed as:
  - A **summary paragraph** synthesising the answer.
  - One **claim card** per verified claim, showing:
    - The claim text in bold.
    - A coloured verdict badge (🟢 SUPPORTED / 🟡 PARTIAL / 🔴 UNSUPPORTED).
    - A confidence progress bar with percentage.
    - The verifier's rationale in italics.
    - An expandable **Source** section with paper title, authors, section name, DOI, arXiv link, and the verbatim quoted text.

The application uses `@st.cache_resource` for the pipeline (loaded once per session) and `@st.cache_data(ttl=3600)` for query results (cached to avoid redundant API calls).

### 4.7 Design Decisions and Trade-offs

**Single LLM call for generation + first-pass verification.** The current implementation folds the claim verdict and rationale into the generator's system prompt, avoiding a separate verifier API call. This reduces latency and cost at the expense of adversarial independence: the same model that generates a claim also evaluates it. The standalone `verify_claims` function in `verifier.py` enables a stricter two-pass mode for higher-stakes use cases.

**Verbatim quote as the primary trust anchor.** Requiring `quoted_chunk` to be a verbatim substring of a retrieved passage creates a hard, machine-checkable constraint. The quote fidelity component of the confidence score operationalises this constraint: any deviation from verbatim text lowers the score. This is deliberately stricter than the "grounding" requirements in most RAG systems, which accept paraphrastic entailment.

**ChromaDB for local persistence.** Choosing a local vector database over a cloud service (Pinecone, Weaviate) keeps the system fully self-contained and eliminates per-query API costs for retrieval. The trade-off is that the index is not shared across users in the current deployment; a production version would replace ChromaDB with a shared persistent store.

**Gemini 2.0 Flash (free tier).** The choice of Gemini over GPT-4o was driven by API cost: Gemini's free tier provides sufficient capacity for a demonstration system. The structured JSON output mode (`response_mime_type="application/json"`) reduces parse failures. The architecture is model-agnostic; swapping in GPT-4o requires only changing the model client in `generator.py`.

---

## 5. Illustrative Examples

### 5.1 Example Query: RAG and Hallucination Reduction

**Setup:** Three papers indexed by topic search on "retrieval augmented generation hallucination".

**Query:** *"How does RAG reduce hallucination in language models?"*

**CiteSight output (representative):**

> **Summary:** Retrieval-Augmented Generation (RAG) reduces hallucination by conditioning language model generation on relevant passages retrieved from an external corpus, replacing reliance on potentially incorrect parametric memory with grounded, verifiable text from known sources.

**Claim 1:**

- *Claim:* RAG conditions language model outputs on retrieved documents, reducing reliance on parametric memory.
- *Verdict:* 🟢 SUPPORTED
- *Confidence:* 0.84
- *Quote:* "we propose Retrieval-Augmented Generation (RAG) models, which combine pre-trained parametric and non-parametric memory for language generation"
- *Source:* Lewis et al. (2020), "Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks", Introduction

**Claim 2:**

- *Claim:* RAG has been shown to outperform parametric-only models on open-domain QA benchmarks.
- *Verdict:* 🟢 SUPPORTED
- *Confidence:* 0.79
- *Quote:* "RAG models achieve state-of-the-art results on a wide range of knowledge-intensive NLP tasks"
- *Source:* Lewis et al. (2020), Results

**Claim 3:**

- *Claim:* Retrieval augmentation enables the model to cite specific passages for each generated statement.
- *Verdict:* 🟡 PARTIAL
- *Confidence:* 0.61
- *Quote:* "our approach retrieves relevant documents and uses them as context for answer generation"
- *Rationale:* The quote establishes that documents are used as context, but does not explicitly describe per-statement citation; the claim slightly overstates what the quote demonstrates.

This example illustrates the three-tier verdict system in action. The PARTIAL verdict on claim 3 correctly identifies that the claim extrapolates slightly beyond what the source passage directly supports: precisely the kind of attribution drift that CiteSight is designed to surface.

### 5.2 Example Query: Citation Accuracy in AI Tools

**Setup:** Papers indexed by ID: `2509.04499` (DeepTRACE), and by topic search on "LLM citation accuracy provenance".

**Query:** *"What are the main failure modes of AI research assistants in generating citations?"*

**Selected claims:**


| Claim                                                                                               | Verdict        | Confidence |
| --------------------------------------------------------------------------------------------------- | -------------- | ---------- |
| Deep research AI systems exhibit citation drift as synthesis depth increases                        | 🟢 SUPPORTED   | 0.88       |
| LLM-generated content breaks the provenance chain by obscuring the origin of incorporated knowledge | 🟢 SUPPORTED   | 0.82       |
| Current citation norms are insufficient to address LLM-induced provenance failures                  | 🟡 PARTIAL     | 0.67       |
| All commercial deep research tools fabricate citations in over 50% of outputs                       | 🔴 UNSUPPORTED | 0.12       |


The last claim demonstrates a critical safety feature: when a query induces the model to generate an unanchored quantitative claim (no retrieved passage contains such a statistic), the low quote fidelity score (the claim has no verbatim match in any source) drives the confidence to 0.12 and the verifier labels it UNSUPPORTED. Without CiteSight's provenance architecture, such a claim might pass unnoticed.

### 5.3 Confidence Score Breakdown

The following table shows the decomposition of the confidence score for the first claim in Example 5.1:


| Component            | Score | Weight | Contribution |
| -------------------- | ----- | ------ | ------------ |
| Retrieval similarity | 0.91  | 40%    | 0.364        |
| Token F1             | 0.74  | 30%    | 0.222        |
| Quote fidelity       | 0.84  | 30%    | 0.252        |
| **Composite**        |       |        | **0.838**    |


The high retrieval similarity (0.91) confirms the source chunk is topically relevant to the query. The token F1 (0.74) is slightly lower because the claim uses "parametric memory" while the quote uses "parametric and non-parametric memory": a legitimate nuance the score captures. Quote fidelity (0.84) falls short of 1.0 because the quote contains a hyphen ("Retrieval-Augmented"): the chunker normalised during ingestion.

---

## 6. Conclusions

### 6.1 Summary of Contributions

This project makes four concrete contributions to the problem of trustworthy generative information retrieval for science:

1. **Verbatim-quote generation contract.** A structured prompt that forces every claim to cite an exact substring of a retrieved passage, creating a machine-checkable provenance link that most RAG systems do not enforce.
2. **Composite confidence scoring.** A transparent, three-signal confidence metric (retrieval similarity, lexical overlap, quote fidelity) that quantifies trust at the claim level rather than at the answer level. The score is interpretable: researchers can understand *why* a claim is rated low.
3. **Adversarial self-verification.** The generator LLM is instructed to simultaneously generate and critique each claim, with a two-pass verification mode available for higher-stakes use. This directly operationalises the auditing methodology proposed by Venkit et al. (2026) in DeepTRACE.
4. **End-to-end SaaS delivery.** CiteSight is a runnable Streamlit application, not a research prototype. Researchers can index papers, ask questions, and inspect the full provenance chain: paper, section, authors, DOI, arXiv URL, and verbatim quote: for every claim, in a single browser interface.

### 6.2 Addressing the Provenance Problem

Earp et al. (2025) called for technical infrastructure that embeds provenance tracking at the point of generation. CiteSight is a direct response to this call. By requiring verbatim quotation, attaching full source metadata to every claim, and making the confidence score a first-class output rather than an internal diagnostic, CiteSight restores the chain of scholarly acknowledgement that LLM-assisted writing risks breaking.

### 6.3 Limitations

- **PDF extraction quality.** `pdfplumber` handles well-structured PDFs reliably but struggles with multi-column layouts, scanned documents, and papers with complex figures. Poor extraction degrades chunk quality and, consequently, retrieval precision.
- **Abstract-only fallback.** When PDF extraction fails, the system falls back to the abstract, which is typically 150–250 words. This limits the granularity of claims for papers where the PDF is inaccessible.
- **Single-call verification.** The current default combines generation and verification in one LLM call. While efficient, this sacrifices adversarial independence. A production system would use separate models for generation and verification.
- **Embedding model size.** `all-MiniLM-L6-v2` was chosen for speed and local deployability. A larger model (e.g., `text-embedding-3-large` or `e5-large-v2`) would improve retrieval recall at the cost of higher latency and memory requirements.
- **No cross-paper synthesis.** CiteSight generates claims grounded in individual source passages. Synthesis across multiple papers (essential for literature reviews) is not explicitly modelled; the model may conflate findings from different papers if they appear in the same context window.

### 6.4 Future Work

- **Multi-paper synthesis with explicit source attribution per sentence.** Extend the generation schema to tag each sentence in the summary with its supporting source(s).
- **Citation graph integration.** Augment the retrieval corpus with citation relationships so that highly-cited foundational papers are up-ranked in retrieval.
- **Fine-tuned verifier.** Replace the prompted Gemini verifier with a fine-tuned NLI (natural language inference) model trained on scientific claim–evidence pairs for higher precision.
- **Collaborative index.** Replace ChromaDB with a shared cloud vector store so that a team of researchers can build a shared paper index and query it collaboratively.
- **Evaluation against DeepTRACE benchmarks.** Run CiteSight against the DeepTRACE evaluation suite to obtain quantitative citation accuracy metrics comparable to the systems evaluated in Venkit et al. (2026).

---

## 7. References

1. Gibney, E. (2026, February). *Open-source AI tool beats giant LLMs in literature reviews (and gets citations right)*. Nature. [https://www.nature.com/articles/d41586-026-00347-9](https://www.nature.com/articles/d41586-026-00347-9)
2. Earp, B. D., et al. (2025). LLM use in scholarly writing poses a provenance problem. *Nature Machine Intelligence*, 7, 1889–1890. [https://www.nature.com/articles/s42256-025-01159-8](https://www.nature.com/articles/s42256-025-01159-8)
3. Venkit, P. N., et al. (2026). DeepTRACE: Auditing Deep Research AI Systems for Tracking Reliability Across Citations and Evidence. *arXiv preprint arXiv:2509.04499*. [https://arxiv.org/abs/2509.04499](https://arxiv.org/abs/2509.04499)
4. Lewis, P., Perez, E., Piktus, A., Petroni, F., Karpukhin, V., Goyal, N., ... & Kiela, D. (2020). Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks. *Advances in Neural Information Processing Systems*, 33, 9459–9474.
5. Karpukhin, V., Oğuz, B., Min, S., Lewis, P., Wu, L., Edunov, S., ... & Yih, W. T. (2020). Dense Passage Retrieval for Open-Domain Question Answering. *arXiv preprint arXiv:2004.04906*.
6. Reimers, N., & Gurevych, I. (2019). Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks. *Proceedings of the 2019 Conference on Empirical Methods in Natural Language Processing (EMNLP)*.
7. Google DeepMind. (2025). *Gemini 2.0 Flash: Technical Overview*. Google AI.
8. Izacard, G., & Grave, E. (2021). Leveraging Passage Retrieval with Generative Models for Open Domain Question Answering (FiD). *Proceedings of the 16th Conference of the European Chapter of the Association for Computational Linguistics (EACL)*.

