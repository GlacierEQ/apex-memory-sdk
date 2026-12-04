# Third-Party Notices

`apex-memory-sdk` is Apache-2.0 licensed and maintains zero external runtime dependencies.

## 1. `dorianbrown/rank_bm25` (`Apache-2.0`)
- **Repository**: https://github.com/dorianbrown/rank_bm25
- **Adapted components**:
  - `src/apex_memory/substrate/bm25.py`: Okapi BM25 and BM25+ (`delta`) term-saturation and document-length normalization formulation (Trotman et al., *Improvements to BM25 and Language Models Examined*), implemented with an inverted postings index.
- **License**: Apache License, Version 2.0 (https://www.apache.org/licenses/LICENSE-2.0).

## 2. Published Information Retrieval & Graph Algorithms
- Cormack, G. V., Clarke, C. L. A., & Buettcher, S. (2009), *Reciprocal Rank Fusion Outperforms Condorcet and Individual Rank Learning Methods*, SIGIR 2009 (`src/apex_memory/substrate/fusion.py`).
- Carbonell, J. & Goldstein, J. (1998), *The Use of MMR, Diversity-Based Reranking for Reordering Documents and Producing Summaries*, SIGIR 1998 (`src/apex_memory/substrate/fusion.py`).
- Haveliwala, T. H. (2002), *Topic-Sensitive PageRank*, WWW 2002 (`src/apex_memory/graph/traversal.py`).
