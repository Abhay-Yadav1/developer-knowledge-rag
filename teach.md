# RAG Improvement Log (Hinglish)

Yeh file har improvement ka audit log hai: kya badla, kyun badla, aur uska practical effect kya hai.

## 2026-11-02 — Retrieval quality: lightweight lexical reranking

### Kya badla

- `src/retrieval/retriever.py` ab vector store se requested `k` ke bajay `4 × k` candidates leta hai.
- Candidate ordering ko query ke exact words, code identifiers (jaise `MAX_RETRIES`), aur file path ke matching terms se refine karta hai.
- Final output phir bhi zyada se zyada `k` chunks rakhta hai.
- Original cosine similarity score ko nahi badla; `min_score` ab bhi usi score par apply hota hai.

### Kyun badla

Semantic embeddings meaning ke liye achhe hote hain, lekin exact function names, config keys, ya error identifiers par kabhi kabhi kamzor ho sakte hain. Wider candidate pool aur halka lexical rerank aise exact matches ko top par la sakta hai, bina nayi runtime dependency ya model ke.

### Kaise kaam karta hai

Query aur chunk text ko lowercase word tokens mein todte hain; underscore wale identifiers ek token rehte hain. Query ke kitne tokens chunk mein milte hain, is coverage se candidate ko chhota ranking bonus milta hai. Path match ko aur chhota bonus milta hai. Cosine score unchanged hai aur threshold pass karne ke liye zaroori hai.

### Is change ki seema

Yeh reranker sirf vector search ke laaye hue candidate pool ko reorder kar sakta hai. Jo relevant chunk pool mein aaya hi nahi, use yeh recover nahi karega. Isliye yeh full hybrid vector + keyword search nahi hai. Agle retrieval step mein proper keyword retrieval, jaise BM25, add karke same evaluation set par compare karna chahiye.

### Verification

Is change ke baad tests run nahi kiye gaye. Evaluation ke liye index aur question set same rakhkar baseline aur naye run ke `hit rate`, `MRR`, `precision@k`, aur per-question changes compare karein.

## 2026-12-02 — Hybrid retrieval, corrective RAG, and answer evaluation

### What changed

- `src/retrieval/bm25.py` ne dense vector aur sparse keyword retrieval ke liye in-memory BM25 index aur reciprocal rank fusion (RRF) add kiya.
- `src/retrieval/retriever.py` ab MMR, hybrid search, aur multi-query RAG Fusion modes support karta hai.
- `src/agent/rag_graph.py` ne LangGraph-based corrective retrieval loop add kiya:
  - weak retrieval par query rewrite;
  - successful retry ke baad original question ka answer;
  - retries exhaust hone par clear refusal.
- `src/evaluation/ragas_eval.py` live agent answers ko RAGAS ke saath evaluate karta hai.
- RAGAS ke two metrics hain:
  - `Faithfulness`: answer ke claims retrieved context se grounded hain ya nahi;
  - `LLMContextPrecisionWithoutReference`: retrieved context ke useful chunks ko ranking mein preference mili ya nahi.

### Why

Dense embeddings exact identifiers aur uncommon code terms miss kar sakte hain. Hybrid retrieval exact keyword matches ko add karta hai, MMR diverse evidence choose karta hai, aur multi-query RAG Fusion alternate phrasings ko combine karta hai.

Retrieval metrics batate hain ki right chunk mila ya nahi. RAGAS end-to-end answer quality batata hai: kya answer context se supported hai aur kya retrieved evidence relevant tha.

### How it works

- **MMR:** relevance aur already-selected chunks se similarity ke beech balance karta hai.
- **Hybrid:** vector aur BM25 ranked lists ko RRF se merge karta hai.
- **Multi-query:** Groq multiple search phrasings banata hai, har query retrieve hoti hai, aur fused ranking final candidates deta hai.
- **Agentic RAG:** graph weak evidence detect karke retry route karta hai; retry limit ke baad refuse karta hai.
- **RAGAS:** answerable questions ke liye agent run hota hai, chunk texts context banate hain, aur Groq judge metrics calculate karta hai.

### What I learned

- Retrieval aur answer generation ko alag se measure karna useful hai.
- Ek mode har repository ke liye best nahi hota; evaluation question set aur same index inputs preserve karna zaroori hai.
- MMR diversity improve kar sakta hai, lekin relevance-first baseline se compare karna chahiye.
- RAGAS judge bhi stochastic/model-dependent ho sakta hai, isliye small sample set ko trend ke taur par use karo.

### Limitations and next steps

- Hybrid BM25 index process ke andar memory mein rebuild hota hai.
- Multi-query aur agent modes Groq API calls aur latency add karte hain.
- RAGAS runner answerable questions par limited hai; unanswerable refusal accuracy evaluation runner se measure hoti hai.
- Next improvements: persisted BM25 index, incremental ingestion, structure-aware chunking, aur larger stable evaluation sets.

### Verification

- `README.md` aur CLI help ke against documented commands reviewed kiye gaye.
- RAGAS runner ab missing key, empty database, invalid question set, aur no selected samples ke cases ko clear errors deta hai.
