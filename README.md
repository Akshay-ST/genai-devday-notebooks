# GenAI Developer Day notebooks

A learning collection for machine learning, deep learning, Hugging Face Transformers, NLP, vector search, retrieval-augmented generation (RAG), and AI agents. It combines introductory notebooks with MongoDB workshop labs and experiments. Use it both as a guided learning path and as a compact set of notes to review before an interview.

> **Notebook status:** these notebooks were authored across different environments, including Google Colab. Some contain Colab-specific paths, inline package installs, hosted model calls, or version-specific APIs. Read the setup notes before running a notebook, and expect to adapt paths and dependencies to your environment.

## Repository layout

```text
.
├── data/                         # Small datasets and sample documents/images
├── notebooks/
│   ├── devday-days/              # Numbered Day 1–3 notebooks kept together
│   ├── labs/
│   │   ├── agents/               # Tool-using agents and LangGraph
│   │   ├── mcp/                  # Small language model demo
│   │   ├── rag/                  # MongoDB RAG and RAG design/evaluation
│   │   └── vector-search/        # Text/image vector search and hybrid search
│   └── utils/                    # Shared MongoDB lab helpers
└── requirements.txt              # Pinned core dependencies for MongoDB labs
```

## Getting started

### 1. Create an environment

Python 3.10 or 3.11 is a reasonable starting point for this collection. Create and activate a virtual environment, then install the pinned dependencies:

```bash
python -m venv .venv
source .venv/bin/activate       # Windows: .venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Open notebooks with JupyterLab or upload them to Google Colab. The supplied `requirements.txt` is **not** a complete environment for every notebook. Individual notebooks may also need packages such as `transformers`, `torch`, `tensorflow`, `datasets`, `evaluate`, `scikit-learn`, `pandas`, `openpyxl`, `nltk`, `spacy`, `gradio`, `chromadb`, or LangChain community integrations. Install the missing package in the active environment as needed. Model downloads may take time and require internet access; large models may need a GPU or substantial memory.

### 2. Configure MongoDB labs

The vector search, RAG, and agent labs connect to MongoDB Atlas and expect Atlas Vector Search indexes. Set a connection string in the environment before starting Jupyter:

```bash
export MONGODB_URI='mongodb+srv://<user>:<password>@<cluster>/'
```

The RAG and agent workshops also read `SERVERLESS_URL` for the configured model-serving endpoint. Set it only if you have the endpoint used by your workshop environment:

```bash
export SERVERLESS_URL='<your-endpoint>'
```

Do not commit credentials or paste them into a notebook. Check that your Atlas cluster supports Vector Search, that your database user can read and write the workshop databases, and that the configured endpoint/provider is available. The notebooks may clear and repopulate their named collections; inspect the collection/database variables before running against a shared cluster.

### 3. Run in learning order

A suggested sequence is:

1. `notebooks/devday-days/GenAi-Day1.ipynb` and `GenAi-Day1.1_DL-NN.ipynb` for classical ML and neural network foundations.
2. Remaining Day 1 and Day 2 notebooks for Transformers, vision, NLP, and sentiment.
3. Day 3 notebooks for fine-tuning, LangChain, and RAG.
4. `notebooks/labs/vector-search/vector-search-lab.ipynb`, then `notebooks/labs/rag/ai-rag-lab.ipynb`, then `notebooks/labs/agents/ai-agents-lab.ipynb` for the MongoDB workshop sequence.
5. `notebooks/labs/rag/rag_demo_v1.ipynb` for a deeper comparison of retrieval designs and evaluation.

Run cells from top to bottom unless a notebook explicitly says otherwise. A notebook's outputs may reflect a previous run, cached model, or different package version.

## Notebook guide

### Day series: foundations and applied models

These files stay together in `notebooks/devday-days/` so the numbered Day 1–3 material is easy to follow.

| Notebook | Topics and why they matter |
| --- | --- |
| `GenAi-Day1.ipynb` | Loan approval prediction with tabular data. Covers inspection, missing-value handling, category encoding, train/test split, scaling, logistic regression, and evaluation. A useful example of a supervised classification workflow. |
| `GenAi-Day1.1_DL-NN.ipynb` | Dense neural networks on MNIST, Fashion-MNIST, and CIFAR-10. Shows input normalization, flattening images, defining Keras layers, training, and evaluating classifiers. |
| `GenAi-Day1-LLM.ipynb` | Hugging Face `pipeline` usage for image classification, plus an image-input/Gradio assessment. Demonstrates loading a pretrained task model and connecting inference to a small UI. |
| `GenAi-Day1-Self-Assessment1.ipynb` | Customer churn classification. Includes data cleanup, one-hot encoding, train/test splitting, a Random Forest, metrics, and a Gradio prediction interface. |
| `GenAi-Day2.1-vqa.ipynb` | Visual question answering (VQA): ask a pretrained vision-language model a question about an image. Contrasts a general image label with an answer grounded in a question. |
| `GenAi-Day2.2-LLM-SentimentAnalysis.ipynb` | Transformer sentiment pipelines applied to sample text and review spreadsheets. Highlights model choice, batch/data processing, and the need to handle missing or long inputs. |
| `GenAi-Day2.3-summerization.ipynb` | Pretrained pipelines for named entity recognition, summarization, text generation, extractive question answering, and image captioning. Use it to recognize common NLP task interfaces. |
| `GenAi-Day2.4-NLP.ipynb` | Review-text preprocessing: punctuation/case cleanup, stop words, tokenization, lemmatization, word counts, TF-IDF, and a sentiment classifier trained from ratings. Shows a traditional NLP baseline and its preprocessing dependency. |
| `GenAi-Day3.1.ipynb` | Transformer pipeline examples for image captioning and translation, followed by sentence embeddings and cosine similarity. Useful bridge from model inference to semantic representation. |
| `GenAi-Day3.2-FineTuning.ipynb` | Fine-tunes DistilBERT for IMDb sentiment classification using the Hugging Face Datasets and Trainer APIs; evaluates and optionally publishes the model to the Hub. Hub login and upload are optional external actions. |
| `GenAi-Day3.3-LangChain.ipynb` | Loads documents from CSV, text, web, Wikipedia, and PDF; chunks a PDF; embeds and indexes chunks in Chroma; builds a retrieval chain and Gradio question-answering UI. |
| `GenAi-Day3.4-RAG.ipynb` | A compact URL-based RAG example using document loading, recursive chunking, Hugging Face embeddings, Chroma retrieval, and a local text-generation model. |
| `GenAi-Day3.5.ipynb` | `smolagents` web-agent example using search and webpage tools with a hosted inference model. Requires Hugging Face access and external web/model services. |

### MongoDB workshop labs

| Notebook | What you build |
| --- | --- |
| `notebooks/labs/vector-search/vector-search-lab.ipynb` | Imports book metadata, creates text or CLIP image embeddings, stores vectors in MongoDB Atlas, defines a vector index, and queries it. Explores pre-filters, similarity metrics, quantization, and hybrid full-text/vector retrieval. |
| `notebooks/labs/rag/ai-rag-lab.ipynb` | End-to-end MongoDB RAG: chunk documentation, embed it, ingest documents, create a vector index, retrieve context, prompt a model, rerank results, and persist chat history. Demonstrates metadata filters and the retrieval/generation boundary. |
| `notebooks/labs/agents/ai-agents-lab.ipynb` | Builds a LangGraph agent with MongoDB-backed retrieval tools. Covers state, model tool calls, agent/tool nodes, conditional routing, graph compilation, execution, and MongoDB checkpoint memory. |
| `notebooks/labs/rag/rag_demo_v1.ipynb` | A standalone RAG engineering walkthrough. Compares fixed and structure-aware chunks, dense and BM25 retrieval, reciprocal-rank hybrid search, cross-encoder reranking, metadata/access filters, and retrieval/answer evaluation. This lab may use its own datasets or model configuration; inspect its setup cells before running. |
| `notebooks/labs/mcp/MCP_Demo.ipynb` | A minimal local DistilGPT-2 prompt/generation example. Despite the filename, this notebook is a small Transformers demo; it does not implement an MCP server/client protocol. |

Shared MongoDB utilities live in `notebooks/utils/`. The MongoDB lab notebooks locate the repository root and add this utility directory to the Python import path when run from the repository or a nested lab directory.

## Core ideas, explained

### Machine learning and neural networks

**Supervised learning** learns a mapping from examples with known answers (labels). In a classification task such as churn or loan approval, features are inputs and the label is the class to predict. Split data into training data for fitting and test data for estimating performance on unseen examples. Keep the test set out of preprocessing decisions and model tuning to avoid leakage.

Categorical values need a numeric representation, often one-hot encoding. Missing values need an explicit strategy such as median imputation for numeric values or most-frequent imputation for categories. Scaling is important for distance-based and many gradient-based models; tree ensembles usually do not require it. Fit preprocessors on training data only, then apply the learned transform to test data.

A neural network applies learned weighted transformations with nonlinear activation functions. Training repeatedly compares predictions with labels using a loss, then updates weights with an optimizer and backpropagation. For images, pixel normalization helps keep input magnitudes manageable. Flattening an image is convenient for a dense network but discards local spatial structure; convolutional networks preserve spatial neighborhoods and are often better suited to image tasks.

Accuracy is the fraction of predictions that are correct, but it can hide poor performance on a rare class. A confusion matrix shows true/false positives and negatives. Precision asks how many predicted positives are correct; recall asks how many actual positives were found; F1 balances precision and recall. Choose metrics based on the cost of each error.

### Transformers and foundation models

A **Transformer** processes token representations using attention, which lets each token weigh information from other tokens. Unlike a recurrent network, it can process token positions in parallel during training. A tokenizer converts text into model-specific token IDs; token limits are measured in tokens, not words. An embedding is a numeric vector intended to represent semantic or other learned features.

A pretrained model has already learned useful patterns from large data. A pipeline wraps common steps for tasks such as sentiment classification, summarization, image classification, captioning, translation, or question answering. The task name and selected model matter: a pipeline can return a confident but incorrect answer, and a model trained for one task is not automatically appropriate for another.

**Fine-tuning** continues training a pretrained model on task-specific examples. It can improve performance on a target task but requires labeled data, compute, careful validation, and monitoring for overfitting. Fine-tuning changes model parameters; prompt engineering changes the input; RAG supplies external context at inference time without changing the base model weights.

**Vision-language models** accept image and text inputs together. Image classification returns labels/scores, captioning generates a description, and VQA answers a question about an image. They can miss details or hallucinate, so validate outputs when accuracy matters.

### NLP preprocessing and embeddings

Traditional NLP often cleans and tokenizes text before converting it to features. Lowercasing and punctuation removal can help some tasks but may erase useful distinctions (for example, product codes or negation). Stop-word removal removes frequent words, but words such as “not” can be crucial for sentiment. Lemmatization maps inflected forms to a dictionary form. Always apply the same fitted preprocessing to training and inference inputs.

**TF-IDF** weights terms by how important they are in one document relative to the corpus. It is a sparse lexical representation: exact words and rare terms can be strong signals, but synonyms may not match. A **dense embedding** maps text to a compact vector where semantically related items may be close even when they share few exact words. Similarity measures such as cosine compare vector direction. Use an embedding model suited to the language/task and use the same model and dimensions for stored and query vectors.

### Vector search

Vector search retrieves items whose embeddings are nearest to a query embedding. A vector index stores the vector field and configuration such as dimensions and similarity metric. MongoDB Atlas Vector Search can combine approximate nearest-neighbor retrieval with filters over indexed metadata. A pre-filter restricts eligible documents during retrieval; it is not equivalent to asking a model to ignore unwanted results after retrieval.

Cosine similarity compares direction, dot product also reflects magnitude, and Euclidean distance compares geometric distance. Their scores and ranking behavior depend on vector normalization and index configuration. Approximate nearest-neighbor methods trade exactness for speed and scale. Quantization compresses vectors to reduce storage or improve speed, with possible quality trade-offs.

**Hybrid search** combines lexical/full-text retrieval with semantic vector retrieval. Lexical search helps exact names, identifiers, and phrases; vector search helps paraphrases and conceptual matches. Reciprocal rank fusion (RRF) combines result ranks without requiring the two search systems to produce directly comparable scores. Tune and evaluate the combination on representative queries.

### RAG

**Retrieval-augmented generation** grounds an LLM response in documents retrieved for the current question. A typical pipeline is:

1. Load source documents and preserve useful metadata (source, title, date, permissions).
2. Split documents into chunks small enough for embedding and prompt limits, with overlap or structure-aware boundaries where useful.
3. Embed and index chunks; keep chunk text and metadata available for the answer and citations.
4. Embed the user query and retrieve candidate chunks, optionally applying metadata filters.
5. Optionally rerank candidates, assemble a bounded prompt, and ask the LLM to answer using that context.
6. Return sources and evaluate whether retrieval and answer are correct and grounded.

Chunk size is a trade-off: tiny chunks lose context and create many records; large chunks can dilute relevance and exceed prompt budgets. Overlap can preserve boundary information but increases duplication. A bi-encoder embeds query and chunks separately, making search fast. A cross-encoder reads each query/chunk pair together and can rerank a smaller candidate set more accurately, at higher compute cost.

RAG does not guarantee truth. Retrieval can miss the evidence, the prompt can omit it, or the model can make unsupported claims. Measure retrieval quality separately from answer quality. Useful measures include Recall@k (did evidence appear in the first k results?), MRR (how early was the first relevant result?), and groundedness/answer correctness checks. Include representative, difficult queries in an evaluation set.

### Agents, tools, and state

An LLM agent uses a model to choose actions, often by requesting a call to a named tool with structured arguments. The application executes that tool and returns the result to the model, which may then answer or request another action. Tools should have clear descriptions, validated inputs, bounded permissions, and predictable outputs. The model proposes actions; application code enforces what is actually allowed.

LangGraph represents this flow as a graph. **State** carries conversation or task data. **Nodes** perform model or tool work. **Edges** determine the next step, and conditional edges route based on the latest result (for example, tool call versus final response). A checkpointer persists state across invocations; a thread/session identifier selects the conversation. Persisted memory is useful for continuity but should have retention, privacy, and access controls.

**MCP (Model Context Protocol)** is a protocol for connecting AI applications to external tools and context providers. A notebook that simply loads a language model is not by itself an MCP implementation; an MCP example should show protocol clients/servers or compatible integrations explicitly.

## Interview quick-glance notes

- **ML vs deep learning:** ML includes many learned models; deep learning uses multilayer neural networks. Prefer a simple baseline before adding complexity.
- **Training vs inference:** training updates model parameters from examples; inference uses the trained model to make predictions.
- **Overfitting:** training performance is strong but generalization is weak. Use clean validation, regularization, early stopping, more representative data, or a simpler model.
- **Data leakage:** information unavailable at prediction time leaks into training or evaluation. Split first and fit transforms only on training data.
- **Precision vs recall:** precision limits false positives; recall limits false negatives. F1 balances them; accuracy can mislead with imbalanced classes.
- **Token vs word:** tokenization is model-specific; token budgets and context windows count tokens.
- **Prompting vs fine-tuning vs RAG:** prompting changes instructions/context, fine-tuning changes model weights, and RAG retrieves external evidence at request time.
- **Embedding vs generation:** embeddings represent content as vectors for comparison/retrieval; generative models produce text or other outputs.
- **Vector vs keyword search:** vectors capture semantic similarity; keyword search is strong for exact terms. Hybrid retrieval can combine both.
- **RAG failure diagnosis:** check source coverage and chunking, then retrieval/filter/reranking, then prompt/context budget, then generation. Score retrieval and answer separately.
- **Agent vs chain:** a fixed chain follows a predetermined sequence; an agent can choose tools/actions based on the model and current state.
- **Agent reliability:** constrain and validate tools, define stop conditions, log tool calls, and separate authorization checks from model instructions.
- **Production RAG considerations:** access control filters, source freshness, latency/cost, observability, evaluation, privacy, and fallback behavior.

## Data files

`data/` contains the local examples used by these notebooks: review spreadsheets, loan/churn CSVs, MongoDB documentation JSON, precomputed embedding JSON, a text file, book records, and sample images. Some early notebooks still refer to Google Drive paths or external image URLs. Update those paths to the matching repository data file when running locally. The agent/vector/RAG labs use repository-relative data paths after locating the project root.

## Troubleshooting

- **`MONGODB_URI` is missing or ping fails:** export a valid Atlas connection URI, allow your IP in Atlas network access, and check credentials and database roles.
- **Vector index not found or not ready:** confirm index name, vector field, dimensions, and similarity setting match the stored embeddings; wait for index creation to finish.
- **Embedding dimension mismatch:** do not mix vectors produced by different models/dimensions in one index. Re-embed and rebuild the index consistently.
- **Model download or memory errors:** try a smaller model, use a supported runtime/GPU, or run the notebook in a hosted environment with adequate resources.
- **Missing module/model task:** install the package required by that notebook and confirm the notebook uses the same Python environment as Jupyter.
- **Missing sample files:** the notebooks now resolve local data under `data/`. The California housing sample and `SST Resume.pdf` are not included; the CSV demo uses the available loan sample, and the PDF cell explains how to provide its missing file.
- **Notebook/API version errors:** compare the notebook's import and chain syntax with the installed package version. The repository pins a core MongoDB workshop stack, while other notebooks may need compatible additional dependencies.

## Workshop references

- [Vector Search: Beginner to Pro](https://mongodb-developer.github.io/vector-search-lab/)
- [Building RAG Applications with MongoDB](https://mongodb-developer.github.io/ai-rag-lab/)
- [The A to Z of Building AI Agents](https://mongodb-developer.github.io/ai-agents-lab/)
