# Assignment 1 — Exploring Word Vectors (Written Analysis)

## Part 1: Count-Based Co-Occurrence Word Vectors

### Q1.5 — Co-Occurrence Plot Analysis
When reducing a Reuters-style financial co-occurrence matrix via `TruncatedSVD` to 2 dimensions:
- **Grouped terms:** Financially related words such as *oil*, *petroleum*, *energy*, *crude*, and *barrels* cluster tightly together because they share almost identical surrounding context windows in news articles. Similarly, *ecuador*, *kuwait*, and *iraq* group near oil-exporting contexts.
- **Unexpected outliers:** Words that carry multiple senses or appear in broader contexts (e.g., *industry* or *bpd*) can drift away from a single tight cluster because 2D SVD compresses all variance into just two orthogonal axes, sacrificing finer semantic distinctions.

## Part 2: Prediction-Based Word Vectors (GloVe / Word2Vec)

### Q2.2 — Polysemy and Homonymy
A single static word vector represents all senses of a polysemous word as a weighted average of its contexts. For example, *leaves* has both a botanical sense (*trees*, *foliage*) and a verb sense (*departs*, *stays*), and *bank* mixes financial (*account*, *loan*) and geographic (*river*, *shore*) neighbors. Whichever sense dominates the training corpus pulls the nearest-neighbor list toward that sense.

### Q2.3 — Synonyms vs. Antonyms
In distributional embeddings, antonyms (such as *good* and *bad*, or *happy* and *sad*) frequently have higher cosine similarity than synonyms because they occur in nearly identical syntactic frames ("The movie was ___"). Distributional similarity captures **relatedness and substitutability in context**, not strictly logical equivalence.

### Q2.4 & Q2.5 — Word Analogies (`a : b :: c : d`)
- **Working analogies:** Capital-country (*paris : france :: berlin : germany*), gender (*man : king :: woman : queen*), and morphological inflection (*walk : walked :: swim : swam*) exhibit consistent linear offset vectors $\mathbf{v}_b - \mathbf{v}_a \approx \mathbf{v}_d - \mathbf{v}_c$.
- **Failing analogies:** Relations that are non-linear, rare, or confounded by high-frequency distractors (e.g., *hand : glove :: foot : ?* sometimes returning *shoes* or *ankle* instead of *sock*) fail under 3CosAdd because cosine distance over the whole vocabulary is sensitive to frequency and polysemy.

### Q2.6 & Q2.7 — Gender and Social Bias in Word Embeddings
- **Empirical bias:** Querying analogies such as `man : doctor :: woman : ?` or `woman : worker :: man : ?` surfaces systematic occupational stereotypes (e.g., *nurse*, *homemaker* associated more strongly with female terms, and *engineer*, *boss* with male terms).
- **Origin of bias:** Embeddings mirror the statistical co-occurrence patterns of the human-authored corpora on which they are trained (news archives, Wikipedia, web crawls). Historical imbalances in reporting and language usage are faithfully encoded as geometric directions in vector space, which can amplify bias if deployed downstream without debiasing or auditing.
