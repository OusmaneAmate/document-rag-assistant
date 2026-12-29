# Document RAG Assistant

**An intelligent document question-answering system powered by Retrieval-Augmented Generation (RAG), semantic search, and Cross-Encoder reranking.**

This project implements an end-to-end RAG pipeline that enables users to ask natural-language questions about a collection of PDF documents and receive context-aware answers with source citations.

It supports both **local LLM inference using Ollama** and **cloud-based generation using the OpenAI API**, allowing comparisons of answer quality, retrieval performance, and inference latency.

## 1. Project Overview

Large collections of documents often contain valuable information that is difficult to retrieve efficiently using traditional keyword-based search.

This project addresses that challenge by combining:

- PDF document extraction and preprocessing
- Text chunking and multilingual embeddings
- Semantic retrieval with a persistent vector database
- Cross-Encoder reranking
- LLM-based answer generation
- Source attribution
- Retrieval and generation evaluation

The initial implementation focuses on scientific documents related to dimensionality reduction and clustering.

## 2. Technology Stack

| Component | Technology |
|---|---|
| Programming Language | Python |
| PDF Processing | PyMuPDF, PyMuPDF4LLM |
| Text Chunking | LangChain Text Splitters |
| Embeddings | Sentence Transformers |
| Vector Database | ChromaDB |
| Reranking | Cross-Encoder |
| Local LLM | Llama 3.2 (3B) |
| Local Inference | Ollama |
| Cloud LLM | GPT-5 mini |
| API Integration | OpenAI Python SDK |
| Web Interface | Streamlit |
| Numerical Computing | NumPy |
| Evaluation | Python, Precision@k, MRR |

## 3. Usage Example

**Question**

> What is the impact of dimensionality reduction on clustering?

**Example of a grounded answer**

Dimensionality reduction can improve clustering efficiency by reducing memory requirements and the cost of distance calculations. It may also help mitigate the influence of irrelevant features and noise. However, methods such as PCA and MDS do not guarantee preservation of the original cluster structure.

The application displays the retrieved passages, filenames, page numbers, and similarity scores used to generate the answer.

Actual answers depend on the indexed documents and the selected LLM.

## 4. Retrieval Evaluation

The retrieval component was initially evaluated using five questions related to dimensionality reduction and clustering.

The evaluation uses manually identified relevant passages and ranking-based metrics.

### Initial Retrieval Performance

| Metric | Result |
|---|---:|
| Precision@3 | 0.5333 |
| Precision@5 | 0.4000 |
| Precision@10 | 0.4000 |
| MRR@10 | 0.8667 |

### Impact of Cross-Encoder Reranking

The following experiment compared ChromaDB Top-5 retrieval with a pipeline retrieving 20 candidates and reranking them to select the final Top-5.

| Metric | Baseline RAG | RAG with Reranking |
|---|---:|---:|
| Precision@5 | 0.4000 | 0.6000 |
| MRR@5 | 0.8667 | 0.9000 |

The observed Precision@5 increased by **20 percentage points** on this initial benchmark.

The reranking stage added approximately 3.31 seconds per question on the test machine.

**Evaluation limitation:** The relevance judgments were initially derived from top-ranked retrieval results rather than exhaustive independent annotation of the entire corpus. Therefore, these scores should be considered preliminary and may be affected by incomplete relevance judgments.

## 5. LLM Performance Comparison

Five questions were evaluated with Llama 3.2 and GPT-5 mini using the same retrieval configuration.

### Average Generation Latency

| Model | Average Latency |
|---|---:|
| Llama 3.2 (Ollama) | 60.29 s |
| GPT-5 mini (OpenAI API) | 8.23 s |

In this experiment, GPT-5 mini generated responses approximately **7.3 times faster** than the local Llama 3.2 configuration.

These results are hardware- and environment-dependent and should not be interpreted as universal model benchmarks.

### Qualitative Findings

Both models generally produced relevant answers grounded in the retrieved scientific passages.

However, several limitations were observed:

- Occasional confusion between supervised classification and clustering results
- Incorrect or unsupported source attribution
- Overgeneralization of findings from retrieved passages
- Variation in response detail and structure

Improving retrieval quality and citation reliability remains an important objective.

## 6. Current Limitations

- PDF extraction may produce formatting artifacts for complex tables and mathematical expressions.
- Scanned PDF support is limited without OCR.
- The relevance benchmark currently contains only five annotated questions.
- Some relevance judgments are incomplete.
- LLM-generated citations are not yet automatically validated.
- The system does not yet provide full conversational memory across follow-up questions.

## 7. Future Improvements

Planned improvements include:

- Larger and more independently annotated evaluation datasets
- Systematic comparison of chunking strategies
- Evaluation of alternative embedding and reranking models
- Hybrid retrieval combining lexical and semantic search
- Automated answer faithfulness evaluation
- Citation validation
- Conversational question reformulation
