# LEAF Kaban: Spectral Manifold Indexing and Quality-Aware Retrieval for Large-Scale Prompt Repositories

Team members: Tommaso Moriondo, Lorenzo Pazienza, Eleonora Raimondo

Partner company: LEAF  
Course: Artificial Intelligence Techniques  
Academic Year: 2025/2026  
University: Luiss Guido Carli University, Rome  
Faculty: Management and AI, 2nd year  
Date: 17 May 2026



## 1. Introduction
PromptKaban is a platform that lets users store, manage, and organize their AI prompts. 
It hosts a large, evolving collection of user‑generated prompts, where finding them quickly is crucial for reuse and exploration.

The main challenge was semantic retrieval; the system needed to find the most relevant prompts for any natural-language query. To achieve this, we moved beyond plain cosine similarity and adopted a spectral retrieval approach, with graph wiring, with the ArrowSpace library, which builds a graph over the embedding feature space and uses the graph Laplacian to monitor how information flows within semantic fields. 
The goal of this project is to build and evaluate a spectral-aware semantic search engine for PromptKaban, adding a spectral layer over plain cosine, to achieve better retrieval and dataset monitoring.

ArrowSpace does not simply evaluate prompts based solely on the angle between vectors; instead, it builds a k-nn over the feature space $\mathbb{R}^{F \times C}$, computes the graph Laplacian and Rayleigh quotient over it, and uses this structure, which describes the relationships between semantic fields (embeddings feature) and their neighbors in embedding space, to re-evaluate candidates. The tau parameter $\tau$ of the search decides the amount of spectral injection of the search, where 0 is full spectral and 1 is full cosine.
```math
s(q,d)
=
\alpha \cdot \mathrm{cosine}(q,d)
+
(1-\alpha)\cdot \mathrm{spectral}(q,d)
```
The resulting system, arro-server, is a FastAPI backend that serves the PromptKaban corpus. Prompts are embedded using the nomic-embed-text-v1.5 model and stored in Zarr v3 format. Retrieved candidates are reranked using a Maximal Marginal Relevance (MMR)  reranker that incorporates a salience signal derived from prompt engagement metadata. The full pipeline is exposed via a REST API and a lightweight frontend interface. 

Section 2 describes the PromptKaban dataset and how we use embedding, spectral indexing, and reranking. In section 3, we will show both technical results, including spectral behavior and retrieval metrics for different embedding sizes and retrieval methods, as well as how the project affects users. Finally, section 4 concludes with the main takeaways of the project and outlines limitations and directions for future work. 

## 2. Methods

### 2.1 Dataset overview
The dataset used for this project comes from LEAF and includes 20,000 unique prompts from the PromptKaban platform. No external data collection or web scraping was performed. Each record contains the prompt text together with additional metadata, including title, category, author ID, author reputation, likes, upvotes, number of views, and version history. This engagement metadata is used to compute a salience score that acts as a relevance signal in the reranking stage (see Section 2.3).

For retrieval, the prompts constitute the indexed corpus, while a fixed set of evaluation queries defined in the project notebooks is used only to probe the index at runtime. All experiments reuse the same corpus, query set, preprocessing pipeline, and graph-construction parameters, so that the effect of embedding dimensionality and retrieval mode can be isolated.


### 2.2 Pre-processing and Feature Engineering 
To build a reliable semantic search engine, we evaluated several embedding models with different dimensions to identify the representation that best suits the corpus:  

-   nomic-ai/nomic-embed-text-v1.5 with 256, 512, and 768 dimensions  
-   sentence-transformers/all-MiniLM-L6-v2 (384d)  
-   perplexity-ai/pplx-embed-v1-0.6b  

The final system uses nomic-ai/nomic-embed-text-v1.5 with 256 dimensions, as specified in settings.py. 

At query time, an activity prefix “search_query: ” is prepended to the input text before encoding, as required by the Nomic v1.5 model [4], implemented in embedder.py. The embeddings are stored in Zarr v3 format. 



### 2.3 Model Architecture: ArrowSpace Spectral Indexing 
To overcome the limitations of standard k-NN search, we implemented ArrowSpace [1][2], a spectral indexing method that constructs a graph over the embedding feature space and computes its graph Laplacian and Rayleigh energies for each item vector. 

The retrieval pipeline consists of three stages, all implemented in search_engine.py: 

**Stage 1: Graph Laplacian index, and synthetic lambda index**
At startup, ArrowSpaceBuilder().build(params, embeddings) constructs a graph over the full features space and computes its graph Laplacian. 

The main lambda-graph parameters are:
- eps: proximity threshold controlling the radius for k-NN connections in the feature space
- k : maximum number of neighbors per item within the eps region 

These parameters are optimized using a query-free Bayesian optimization process that maximizes how effectively the graph spreads information across the manifold. The tuner objective (detailed in Appendix A.3) blends retrieval coherence (70% weight via MRR-Top0 spectral metric [7]), graph connectivity health (20% via the Fiedler eigenvalue), and spectral richness (10% via lambda variance). The best parameters from multiple trials are loaded from the tuner output stored in notebooks/results/arrowspace_tuner/ [2], with hardcoded defaults used as fallback if no tuning results are available.


Once the Laplacian is evaluated, we compute the Rayleigh quotient and a synthetic lambda index using a Gini-like coefficient[3].
- **Rayleigh energy**
```math
E(x) = \frac{x^\top L x}{x^\top x}
```

- **Synthetic lambda index**
```math
\lambda_{\mathrm{synthetic}}
=
\frac{
E(x)
}{
1 + G(x)
}
```

- **Gini coefficient**
```math
G(x)
=
\frac{
\sum_{i=1}^{n}\sum_{j=1}^{n}|x_i - x_j|
}{
2n\sum_{i=1}^{n}x_i
}
```

The energy score [0,1] is a proxy of where a vector lies within the manifold. A value close to 0 means that the vector sits in a highly connected region, where the semantic fields are common within the manifold; on the contrary, a high energy level indicates that the vector is in a disconnected area, so its semantic meaning differs from the dominant semantic fields of the corpus. 

**Stage 2: Spectral search and score blending.**
For a given query vector, aspace.search(query, gl, tau) performs spectral search over the graph Laplacian, returning a ranked candidate pool. Each candidate receives a blended relevance score that combines the synthetic lambda index and cosine similarity, controlled by α (default 0.5): 
```math
\mathrm{relevance}(q,d)
=
\alpha \cdot \mathrm{cosine}(q,d)
+
(1-\alpha)\cdot \mathrm{spectral}(q,d)
```


**Stage 3: MMR reranking with salience.**
The final score combines relevance and a salience signal derived from prompt engagement metadata [5]:
```math
\mathrm{combined}(q,d)
=
(1-\mathrm{SAL\_WEIGHT})
\cdot
\mathrm{relevance}(q,d)
+
\mathrm{SAL\_WEIGHT}
\cdot
\mathrm{salience}(d)
```
where $\text{SAL\_WEIGHT} = 0.30$ and salience is a weighted sum of upvotes (0.35), likes (0.35), uses (0.20), and views (0.10). Maximal Marginal Relevance (MMR) is then applied to select the final top-k results, balancing relevance against diversity via lam = 0.7 [5]. 

### Pipeline overview

```text
┌─────────────────────────────────────────────────────────────┐
│  OFFLINE INDEXING                                           │
├─────────────────────────────────────────────────────────────┤
│  Dataset (20'000 prompts)                                   │
│         ↓                                                   │
│  Structured docs (TinyDB) + Nomic embeddings (256d)         │
│         ↓                                                   │
│  ArrowSpace builder: k-NN graph + Laplacian                 │
│         ↓                                                   │
│  Spectral index (Rayleigh energies + λ synthetic)           │
└─────────────────────────────────────────────────────────────┘
┌─────────────────────────────────────────────────────────────┐
│  ONLINE QUERY                                               │
├─────────────────────────────────────────────────────────────┤
│  User query                                                 │
│         ↓                                                   │
│  Query embedding (Nomic 256d)                               │
│         ↓                                                   │
│  Spectral search (τ=0.42) → Candidate pool                  │
│         ↓                                                   │
│  Score blending (α·cosine + (1-α)·spectral)                 │
│         ↓                                                   │
│  MMR + Salience reranking (λ=0.7, weight=0.30)              │
│         ↓                                                   │
│  Top-K results                                              │
└─────────────────────────────────────────────────────────────┘
```
*The PromptKaban retrieval pipeline. The offline stage (top) builds the spectral index from 20'000 prompts, computing Nomic embeddings and constructing the ArrowSpace graph Laplacian. The online stage (bottom) performs query encoding, spectral search with score blending (τ=0.42, α=0.5), and MMR+salience reranking to produce the final top-k results.*


### 2.4 Baseline and evaluation metrics 
Cosine retrieval is used as the internal baseline for comparing the spectral retrieval modes. The evaluation considers three retrieval modes: cosine mode, hybrid mode, and Taumode, across three embedding dimensionalities: 256, 512, and 768. Retrieval-oriented metrics, including NDCG@25 and recall variants, are used to measure ranking consistency, while spectral metrics, including Rayleigh proxy, Tail/Head ratio, Tail CV, score gap, tail decay, and the ArrowSpace Composite Score, are used to quantify manifold behaviour. 



## 3. Results and Discussion

### 3.1 Technical Results

**3.1.1 Benchmark Setup**
The evaluation setup was designed to measure the semantic uplift of the ArrowSpace spectral index against a standard baseline. Cosine similarity is used strictly as the internal reference ranking for NDCG and recall comparisons. This is a methodological benchmark design choice to evaluate structural and topological improvements, rather than a claim that cosine represents the absolute external ground truth of semantic relevance [6]. 

We evaluated three embedding families across varying dimensionalities using a fixed set of 40 LLM-generated queries spanning intent-based, conversational, and highly technical domains:

- `all-MiniLM-L6-v2` (384d)
- `perplexity-ai/pplx-embed-v1-0.6b` (1024d)
- `nomic-ai/nomic-embed-text-v1.5` (256d, 512d, 768d utilizing Matryoshka Representation Learning)

The retrieval benchmark (executed via the `pyarrowspace` test 17 framework) compared three specific search modes:


- **Cosine mode $(\tau = 1.0)$ :** Standard vector similarity, used as the internal ranking reference.
- **Hybrid mode $(\tau = 0.72)$ :** Intermediate spectral weighting balancing semantic concentration and manifold diversity.
- **Taumode $(\tau = 0.42)$ :** Strong spectral re-weighting designed to emphasize long-tail semantic structure and diversity-aware retrieval.

All evaluations were computed with a graph neighborhood depth of K = 30 and evaluated at a retrieval depth of Top-K = 25 (NDCG@25).

![arrowspace_embeddings_comparison](figures/arrowspace_embedding_comparison.png)
*Figure 1: ArrowSpace performance across eight embedding configurations. Left: Taumode Composite Score (higher is better); Middle: Average NDCG@25 (ranking quality); Right: Average Tail/Head Ratio (score stability). The nomic_256 configuration (leftmost bars) achieves the highest scores across all three metrics, demonstrating superior retrieval quality and spectral stability.*


**3.1.2 Embedding Evaluation & Topological Efficacy**
The results reveal a highly non-intuitive relationship between embedding dimensionality and spectral graph performance. The 256-dimensional representation from the Nomic embedding family outperformed all high-dimensional counterparts across every measured metric.

| Model | Dims | Avg NDCG@25 | Tolerant Recall | Tail/Head Ratio | Tail CV | Build Time (s) |
| --- | --- | --- | --- | --- | --- | --- |
| **nomic_256** | **256** | **0.861** | **1.00** | **0.978** | **0.005** | **3.08** |
| nomic_512 | 512 | 0.757 | 1.00 | 0.975 | 0.006 | 7.95 |
| emb_v5 (pplx) | 1024 | 0.732 | 0.999 | 0.936 | 0.018 | 19.06 |
| emb_02 (MiniLM) | 384 | 0.599 | 0.990 | 0.918 | 0.063 | 4.82 |
| nomic_768 | 768 | 0.547 | 0.961 | 0.952 | 0.017 | 13.92 |

The data exposes a "Matryoshka Anomaly" in topological retrieval. Because Nomic's Matryoshka Representation Learning (MRL) packs core macro-level semantic concepts into the earliest dimensions, truncating to 256d isolates the most robust clustering signals. The subsequent dimensions (257–768d) appear to contain fine-grained semantic nuances that may act as topological noise when constructing a K-Nearest Neighbor graph. This high-dimensional noise warps the graph Laplacian, introducing false edges that degrade the ArrowSpace traversal. Consequently, `nomic_256` achieved the highest relevance alignment (NDCG 0.861) while taking a fraction of the time to build compared to 1024d models.

Conversely, `all-MiniLM-L6-v2` exhibited the poorest structural stability. Its high Tail Coefficient of Variation ($\mathrm{TailCV} = 0.063$) indicates a fragmented base manifold that does not support cohesive spectral energy distribution.

**3.1.3 Impact of Taumode on Ranking Stability**
The experimental data validates the core hypothesis of the ArrowSpace architecture: topological traversal drastically stabilizes long-tail score decay without sacrificing semantic accuracy.

With `nomic_256`, Taumode $(\tau = 0.42)$ achieved a Tolerant Recall of 1.0 (100%),  showing that the algorithm retrieves the same relevant neighbours as the cosine reference. At the same time, it maintained a Tail/Head ratio of 0.978. This flatter ranking curve indicates that documents deeper in the retrieval stack (ranks 4–25) retain high, stable confidence scores, instead of the rapid score collapse typical of traditional vector search.

**3.1.4 Semantic Fidelity & Retrieval Quality**
A common critique of re-ranking algorithms is that altering the baseline score distribution degrades overall retrieval quality. To validate ArrowSpace against this, we analyzed Semantic and Tolerant Recall[6].
Tolerant Recall measures whether spectral reranking finds documents that mean the same as the cosine method, even if their order is different. Tolerant Uplift counts how many more relevant documents are found when using spectral methods instead of strict cosine matching. This shows when spectral methods find important documents that cosine did not find or ranked lower.

![Semantic Recall Comparison](figures/semantic_recall_comparison.png)
*Figure 2: Semantic Recall Analysis comparing Cosine (τ=1.0), Hybrid (τ=0.72), and Taumode (τ=0.42) retrieval modes across 40 queries. 

*The left panels show per-query recall breakdown (Traditional, Semantic, Tolerant); middle panels compare Traditional vs Semantic recall alignment; while the right panels display Tolerant Uplift histograms, demonstrating that Taumode achieves mean uplift of +0.693 by replacing exact cosine matches with semantically equivalent neighbors.


The Uplift Histogram (Panel 3 in the figure above) visually proves the concept of "Tolerant Uplift." It demonstrates that while Taumode might drop a small number of exact Cosine matches (lowering Traditional Recall), it replaces them entirely with mathematically valid semantic neighbors. The per-query analysis (Panel 1) further demonstrates that this retrieval safety net consistently bridges the gap across varying query types, proving the system does not fail or hallucinate on edge cases, but rather retrieves structurally diverse documents of equal relevance.

**3.1.5 Sensitivity Analysis & Robustness**
To ensure the topological stability of the system is an inherent property of the manifold and not an artifact of a specific hyperparameter, we conducted a sensitivity sweep across the definition of the "head" of the ranking curve ($k \in [3, 5, 10]$).

![Head K Sweep](figures/headk_sweep.png)
*Figure 3: Sensitivity analysis showing metric stability across varying definitions of the ranking head (k ∈ [3, 5, 10]).* 

*Taumode (green) consistently maintains the highest Tail/Head ratio, lowest Tail Coefficient of Variation, and lowest score decay across all head sizes, demonstrating that spectral stability is a fundamental property of the graph structure rather than a hyperparameter artifact. Shaded regions represent standard deviation across queries.*


By varying where the head ends and the tail begins, this analysis proves ArrowSpace's structural dominance. Taumode consistently maintains the highest Tail/Head ratio, lowest Tail Coefficient of Variation (CV), and lowest score decay, regardless of the cutoff definition. The fact that the Taumode lines remain relatively flat and consistently separated from the Cosine baseline indicates that the spectral energy distribution is a fundamental geometric advantage of the ArrowSpace architecture, rather than an overfitted statistical fluke.

### 3.2 Deployment and System Architecture Implications

The benchmark findings directly influenced the architectural design of the PromptKaban semantic search engine.  
Based on the combined spectral and retrieval evaluations, the `nomic-ai/nomic-embed-text-v1.5` model truncated to 256 dimensions was selected as the production embedding configuration.

The experimental data definitively shows that for this corpus and query set, the 256-dimensional space offers the optimal equilibrium between:

- Semantic fidelity and relevance preservation
- Spectral manifold stability (minimization of topological noise)
- Ranking robustness and score resilience
- Long-tail retrieval efficacy

Integrating ArrowSpace spectral index utilizing Taumode ($\tau = 0.42$) yields a more distributed and stable score topology than a pure cosine baseline.

In the production PromptKaban environment, this topological retrieval layer is further combined with:

- **Maximal Marginal Relevance (MMR) Reranking:** To actively penalize redundancy and enforce variation among returned prompts.
- **Salience Weighting:** To prioritize structurally significant nodes within the semantic graph.
- **Engagement Metadata Fusion:** To integrate community quality signals (e.g., upvotes, likes, platform usage, and view counts) directly into the final ranking computation.

This multi-layered approach addresses a key challenge in PromptKaban: high semantic overlap within the prompt corpus. A pure cosine-similarity engine natively surfaces highly clustered, repetitive results, limiting user discovery. By contrast, the ArrowSpace-enhanced pipeline mathematically encourages semantic diversity while maintaining strict relevance thresholds.

As a result, the deployed PromptKaban system delivers a search experience where users receive prompts that are semantically relevant, structurally diverse, less repetitive, and naturally weighted by community‑validated quality signals.



## 4. Conclusion and Future Work

### 4.1 Main contributions and take-aways
For this project, we built a spectral-aware semantic search engine for the PromptKaban corpus (20,000 AI prompts) by integrating ArrowSpace graph-Laplacian indexing with nomic-embed-text-v1.5 embeddings and an MMR+salience reranker.

Important lessons learned from this work:
1. Spectral indexing improves cosine retrieval for prompt search. 
By building a graph Laplacian in the embedding space and calculating spectral scores (λ), the system showed the topological structure of the prompt manifold, helping to find dense groups (low λ) and rare content (high λ) that cosine-only search misses.

2. The base spectral blending performed better than MMR+salience reranking on our test set. 
In a complementary qualitative evaluation using 6 hand-selected PromptKaban queries, base ArrowSpace retrieval (combining cosine + spectral proximity) achieved 3 wins and 3 ties against the MMR+salience reranker, which scored 0 wins. However, the reranker introduced popularity bias, occasionally degrading the correct prompt when highly engaged but semantically adjacent prompts were present.

3. A full deployment pipeline is possible. 
The system has a FastAPI backend (arro-server), organized document representation(TinyDB + labelled field concatenation), Bayesian optimisation for tuning graph parameters, and an interactive demo with spectral diagnostic visualisations (manifold plots and lambda distributions).

4. Spectral fingerprint diagnostics provide interpretability. 
The Graph Laplacian visualization and λ distribution histogram show the dataset's structure: most prompts are grouped closely (λ ≈ 0), while some are isolated (λ = 1.0), where traditional search methods struggle.

### 4.2 Unanswered questions and future work

The experimental results showed that the 256-dimensional Nomic embedding was the best choice for balancing speed, consistency, and quality of results. It also found a problem called the "Matryoshka anomaly," where higher dimensions cause noise that makes it harder to navigate graphs.

The final system integrates spectral retrieval, cosine similarity blending, MMR reranking, salience-aware scoring, and interactive graph diagnostics. Additionally, the project resulted in a functional demo that included an audit dashboard for examining spectral statistics and manifold behaviour, a lightweight frontend interface, and a FastAPI backend.

However, there are still some limitations. The benchmark lacks extensive human relevance annotations and instead depends on internal retrieval-oriented metrics. Additionally, the evaluation was conducted on a static corpus of 20,000 prompts, and it remains unclear how the spectral index would scale to larger repositories or handle dynamic updates as new prompts are added.

Future work could improve the system with dynamic graph updates, building approximate nearest-neighbor graphs, using user feedback for better retrieval, and combining different types of data. Another interesting area to further explore is the study of temporal semantic drift inside evolving prompt corpora.

Overall, the project shows that spectral retrieval methods provide a strong alternative to only using vector-based semantic search systems, especially for large prompt repositories where topology and semantic structure are crucial.


## Bibliography

[1] L. Moriondo. *ArrowSpace: Spectral Indexing for Vector Search*.  
Journal of Open Source Software, 10(113), 9002, 2025.  
https://joss.theoj.org/papers/10.21105/joss.09002

[2] L. Moriondo. *A New Pathway for Vector Databases: Spectral Indexing using Taumode with ArrowSpace*.  
Authorea preprint, 2025.  
https://www.authorea.com/doi/full/10.22541/au.177430060.02394540/v1

[3] L. Moriondo. *Graph Wiring: Eigenstructures for Vector Datasets and LLMs*.  
TechRxiv preprint, 2025.  
https://www.techrxiv.org/doi/full/10.36227/techrxiv.177220780.02840438/v1

[4] Nomic AI. *nomic-embed-text-v1.5: Matryoshka Representation Learning for Text Embeddings*.  
Model documentation, 2025.  
https://www.nomic.ai

[5] J. Carbonell and J. Goldstein. *The Use of MMR, Diversity-Based Reranking for Reordering Documents and Producing Summaries*.  
Proceedings of SIGIR, 1998.  
https://dl.acm.org/doi/10.1145/290941.291025

[6] A. Kuffo et al. *Semantic Recall for Vector Search*.  
Proceedings of SIGIR, 2026.  
https://doi.org/10.1145/3805712.3809894

[7] L. Moriondo. *MRR-Top0: Topology-Aware Retrieval Metric*.  
Authorea preprint, 2025.  
https://www.authorea.com/doi/full/10.22541/au.177430061.18235541/v1




## Appendix A: Code Description
This appendix summarizes the implementation at a high level so that a reader can follow the full pipeline from offline indexing to the online API, without requiring access to the source code. The corresponding pipeline diagram in Section 2 illustrates the same flow.

### A.1 Notebook demo: `search_engine_demo.ipynb`

The notebook implements the full retrieval pipeline from raw PromptKaban prompts to spectral search and reranking.

**Offline indexing pipeline (corpus preparation)**  
```text
1. Load corpus and queries
   - Load dataset.json (≈20k prompts) and queries.json (evaluation queries).

2. Build structured documents
   - For each prompt:
       doc_string ← "search_document: " + title + category
                    + difficulty + tags + content
       Store {id, doc_string} in TinyDB (db.json).

3. Compute embeddings
   - Encode all doc_strings with nomic-embed-text-v1.5 → matrix (N × D).
   - Save embeddings_nomic_structured_{D}d_raw.npy + aligned ID list.

4. Build ArrowSpace index
   - Tune graph parameters (eps, k) with Bayesian/Bayes-style optimisation:
       objective blends retrieval coherence and graph connectivity metrics.
   - Build ArrowSpace index:
       (aspace, gl) ← ArrowSpaceBuilder(embeddings, best_params).

5. Spectral monitoring
   - Inspect Laplacian manifold (e.g., 3D embedding, node degree).
   - Plot spectral fingerprint (λ histogram + ECDF) to distinguish:
       - Bulk region (λ ≈ 0)
       - Long tail (λ → 1), where cosine alone struggles.
```

**Online evaluation pipeline (queries)**  
```text
1. Load or compute query embeddings.

2. For each evaluation query:
   a. Retrieve spectral candidates:
        candidates ← aspace.search(q_vec, gl, tau / alpha).
   b. Compute salience for each prompt:
        salience ← 0.35·upvotes + 0.35·likes
                   + 0.20·reputation + 0.10·log(views).
   c. Apply MMR + salience reranking:
        results ← MMR_rerank(candidates, salience_map, lam, k).
   d. Display comparison:
        - Baseline ranking (pure cosine / base relevance)
        - Spectral + MMR + salience ranking
        - Scoreboard of metrics and qualitative examples.
```

The notebook’s role is to prototype and visualize the spectral manifold, evaluate retrieval behavior, and validate design choices before deployment.

### A.2 API layer: `arro‑server` (FastAPI backend)

The backend exposes the same pipeline as a REST API so that external clients (including the demo frontend) can run spectral-aware searches.

**Natural language endpoint: `/api/prompts/nl_search`**  
```text
1. Client request
   - POST body: { query: str, k, tau, alpha, lam, salience }.

2. Input validation
   - Pydantic models enforce:
       - max_length for query (e.g., 2048 characters),
       - valid ranges for k, tau, alpha, lam, salience.

3. Query embedding
   - Build model input:
       q_text ← "search_query: " + query.
   - Compute embedding with nomic-embed-text-v1.5.

4. Spectral search and reranking
   - candidates ← aspace.search(q_vec, gl, tau / alpha).
   - results   ← MMR_rerank(candidates, salience_map, lam, k).

5. Response serialization
   - Sanitize numerical types (NumPy → JSON-safe).
   - Return PromptSearchResponse:
       { query, k, tau, lam, result_count,
         results: [ { id, title, content, tags,
                      score, salience, tau,
                      category, difficulty } ] }.
```

**Vector endpoint: `/api/prompts/search`**  
```text
1. Client request
   - POST body: { vector: list[float], k, tau, alpha, lam, salience }.

2. Input validation
   - Check len(vector) == embedding_dim (e.g., 256 or 768).
   - Validate parameter ranges as above.

3. Spectral search and reranking
   - Treat vector as precomputed query embedding.
   - Reuse same ArrowSpace search + MMR + salience pipeline.

4. Response
   - Same JSON schema as nl_search.
```

Both endpoints share a single ArrowSpace index and a single MMR + salience reranking module; they differ only in whether the query embedding is computed on the server (nl_search) or supplied by the client (search). 

### A.3 ArrowSpace components (index + tuner)

This subsection summarizes how ArrowSpace and its tuner are integrated, without showing concrete code.

```text
1. Index construction
   - Input: embedding matrix (items × features) and graph parameters
       (eps, k, topk, p, sigma, etc.).
   - ArrowSpaceBuilder:
       a. Builds an item-graph in feature space (k-NN / eps-based).
       b. Computes graph Laplacian L.
       c. Derives per-item spectral scores (Rayleigh energy + bounded
          taumode λτ).
   - Output: ArrowSpace index object (aspace) and Laplacian (gl).

2. Spectral search
   - For a query vector:
       hits ← aspace.search(query, gl, tau / alpha),
       returning a list of candidate indices with spectral-aware scores.

3. Parameter tuning (ArrowSpace tuner)
   - EpsTuner explores ranges for eps and k over multiple trials.
   - At each trial:
       a. Sample a subset of embeddings.
       b. Build a candidate graph and Laplacian.
       c. Evaluate composite objective:
           - retrieval coherence proxy (e.g., MRR-like),
           - graph connectivity (Fiedler value),
           - spectral richness (lambda dispersion).
   - The best configuration (eps*, k*, tau*, etc.) is stored and used
     to build the final production index.
   - Optional: save reports (tables and plots) summarizing the tuning
     landscape.
```



## Appendix B: Generative AI Statement

### B.1 Generative AI statement

In this project, Generative AI tools were used in a limited, assistance‑oriented way, mainly for brainstorming, code review, refactoring, and front‑end scaffolding. All generated content was reviewed, understood, tested, and, where needed, modified by the authors.

- **Text, brainstorming, and code review support**  
  - Perplexity AI was used for brainstorming ideas, reviewing encoded descriptions of the system, and assisting with code review and refactoring of selected scripts (e.g., improving readability, suggesting alternative structures).  

- **Models employed**  
  - Claude Sonnet 4.6  
  - Nemotron 3 Super  

- **Frontend development**  
  - Claude Code was used as a JavaScript / HTML / CSS helper for suggesting components and refactoring snippets.  
  - ChatGPT 5.5 was used as a JavaScript / HTML / CSS helper for alternative implementations and minor UI refinements.  

- **Backend development**  
  - Claude Code was used as a FastAPI debugging and refactoring helper (e.g., checking endpoint structure, error handling patterns).  

No generated code or text was used blindly; all contributions from these tools were integrated only after manual inspection, adaptation, and testing by the team.

