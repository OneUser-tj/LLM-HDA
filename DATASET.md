# Dataset Construction

This document describes how the datasets in `src/dataset-evidence/` and
`src/dataset-path/` are constructed. All relations are scraped from the
**HERB 2.0** database ([Gao et al., Nucleic Acids Research, 2025](https://pmc.ncbi.nlm.nih.gov/articles/PMC11701625/),
http://herb.ac.cn/v2, mirror http://47.92.70.12).

## 0. Data acquisition (how the scraping works)

The HERB 2.0 website is a single-page application; every page URL returns an
empty HTML shell and all data is rendered by JavaScript calling one backend
endpoint:

```
POST http://herb.ac.cn/chedi/api/      (or http://47.92.70.12/chedi/api/)
Content-Type: application/json
{"func_name": "<verb>", ...verb-specific params...}
```

Seven verbs exist: `search_api`, `detail_api`, `browse_api`, `paper_api`,
`paper_detail_api`, `experiment_api`, `experiment_detail_api`. The dataset
relations come from the `detail_api` response tables:

| `detail_api` table | Feeds file |
|---|---|
| `herb_ingredient` (ingredient id/name/alias/formula/**Canonical SMILES**) | `H_C.txt` |
| `ingredient_target` | `C_P.txt` |
| `target_disease` (curated cross-references) | `P_D.txt` |
| `drug_paper_disease` + clinical/experiment records | evidence part of `H_D.txt` |
| `herb_disease` (statistical enrichment, p-value + FDR_BH columns) | inferred part of `H_D.txt` |

`detail_api` requires three parameters: `key_id` (entity id), `label`
(category: `Herb`/`Ingredient`/`Target`/`Disease`, must match the id prefix),
and `v` (pass the id again). Example:

```bash
curl -X POST "http://47.92.70.12/chedi/api/" -H "Content-Type: application/json" \
  -d '{"func_name":"detail_api","key_id":"HERB003444","label":"Herb","v":"HERB003444"}'
```

Caveats: responses are served as `text/html` even on success (branch on HTTP
status, not Content-Type); an unknown id returns HTTP 500; `detail_api` has no
server-side pagination (a well-studied herb can return ~800 KB in one call);
call latency is 0.2–1.5 s per request — crawl serially and politely.
`browse_api` pages through the full entity catalogs (herb / ingredient /
target / disease).

The crawl followed the association chain **herb → ingredient → protein →
disease** rather than dumping each category independently, which explains the
layered subset structure of the files:

1. `browse_api` fetched the herb catalog (568 of HERB's 6,892 herbs, after an
   upstream filter whose exact criteria are no longer recoverable);
2. per-herb `detail_api` → `herb_ingredient` table → `H_C.txt`
   (568 herbs × 11,669 ingredients);
3. per-ingredient `detail_api` → `ingredient_target` table → `C_P.txt`
   (only 5,092 of the 11,669 ingredients have targets → 10,933 targets);
4. per-target `detail_api` → `target_disease` table → `P_D.txt`
   (only 5,475 of the 10,933 targets have disease records → 1,329 diseases);
5. the disease universe was then aligned with H-D: `P_D`'s disease set and
   `H_D`'s disease set are exactly equal (1,329 = 1,329).

## 1. Entity-relation files (shared by both datasets)

The heterogeneous network consists of four entity types and three relations.
Entity IDs are HERB 2.0 **native** ids (`HERBxxxxxx`, `HBINxxxxxx`,
`HBTARxxxxxx`, `HBDISxxxxxx`), so every row can be traced back to the HERB
website (e.g. `/Detail/?v=HBIN000774&label=Ingredient`).

| File | Relation | Records | Entities | Provenance in HERB 2.0 |
|---|---|---|---|---|
| `H_C.txt` | herb – ingredient | 27,581 | 568 herbs, 11,669 ingredients | `herb_ingredient` table; herb/ingredient catalogs de-duplicated from multiple authoritative TCM databases (TCMSP, TCMID, SymMap, BATMAN-TCM, ETCM, etc.) |
| `C_P.txt` | ingredient – gene target | 93,969 | 5,092 ingredients, 10,933 targets | `ingredient_target` table; supported by (i) curated PubMed references (Stanza NLP + manual curation, graded A/B/C), (ii) high-throughput experiment DEGs (GEO/CREEDS re-analysis, \|log2FC\|≥0.5, P≤0.05), (iii) authorized databases (TTD) |
| `P_D.txt` | gene target – disease | 45,551 | 5,475 targets, 1,329 diseases | `target_disease` table (curated cross-references); disease terminology standardized against DisGeNET and cross-referenced with OMIM, HPO, Disease Ontology |

Disease universe note: the 1,329 diseases of `P_D.txt` define the disease
universe; both datasets' H-D files cover exactly this set.

## 2. Herb–disease positives: two variants

### 2.1 `dataset-evidence` (evidence-enhanced, the original dataset)

`H_D.txt` contains **32,415** positives in two parts:

1. **Evidence-based records (9,588)** — herb–disease associations with direct
   support in HERB 2.0 (`drug_paper_disease` rows backed by clinical trials,
   high-throughput experiments and literature-curated references). These pairs
   cannot be reproduced from `H_C/C_P/P_D` by path composition.
2. **Inferred records (22,827)** — taken from HERB 2.0's own `herb_disease`
   table: statistically inferred indirect associations (Fisher's exact test
   with BH correction, FDR < 0.01, ingredients/targets as middle components).
   This set is a subset of the path closure (reachable via
   `H-C → C-P → P-D`), which is why it looks "path-inferable", but the actual
   source is HERB's official inference table, not a locally computed closure.

### 2.2 `dataset-path` (pure path inference, paper-style)

`H_D.txt` contains **436,908** positives derived **exclusively** by path
composition, reproducing the construction of the paper's TCM-suite dataset:

```
(h, d) ∈ H-D  ⟺  ∃ c, p : (h,c) ∈ H-C  ∧  (c,p) ∈ C-P  ∧  (p,d) ∈ P-D
```

Rebuild it with:

```bash
python tools/build_path_dataset.py src/dataset-evidence src/dataset-path
```

The script recomputes the closure, regenerates the negative pool, and copies
the relation and embedding files. Note: the closure is dense (57.9% of the
568×1,329 universe), so the negative pool (317,964) is smaller than the
per-fold positive count during training.

## 3. Pre-trained embeddings

The model consumes fixed 64-d embeddings for all H_C ingredients
(`compound_embedding-64.txt`, 11,669 rows) and all C_P targets
(`protein_low.txt`, 10,933 rows), in the entity order established by
`src/rating.py` (first-appearance order in `H_C.txt` / `C_P.txt`).

- **Compounds**: SMILES → RDKit Morgan fingerprints (radius 2, 1024 bits)
  → pairwise Tanimoto similarity matrix → autoencoder → 64-d. The generator
  script is `generate_compound_embeddings.py` (see commit `1c0d8ec`; requires
  RDKit).
- **Proteins**: protein sequences (`all_protein_sequences.txt`) → pairwise
  sequence similarity (Biopython, per the HGHDA paper) → autoencoder → 64-d.

Embeddings are trained separately from the main model, following the HGHDA
paper's two-stage design (similarity matrices → compact embeddings).

### Herb attribute matrix (multi-hot)

`herb_attribute_multihot.txt` (568 × 45) encodes each herb's TCM properties
from `herb_summary_raw.tsv` as a multi-hot vector: 31 Property labels
(四气五味) + 12 Meridian labels (归经) + 2 missing-indicator columns (one per
field group, set when the field is NA — ~40% of herbs lack Property/Meridian
records). Rebuild with:

```bash
python tools/build_herb_attributes.py
```

Row order matches the model herb index (first appearance in `H_C.txt`);
column meanings are in `herb_attribute_vocab.txt`. Loaded by the model when
`herb.attribute.setup=on` (see `HGHDA_cold_attr.conf`), projected to 64-d by a
trainable matrix and added to the herb edge embedding.

### Herb text embedding (LLM-guided)

`herb_text_embedding-64.txt` (568 × 64): each herb's six attribute fields
(Property/Meridian/Use part/Function/Indication/Toxicity — names excluded)
are composed into one text (`herb_texts.tsv`, built by
`tools/build_herb_text.py`), encoded with the local model bge-small-en-v1.5
(384-d, CPU), compressed to 64-d by deterministic SVD and row L2-normalized
(`tools/embed_herb_text.py`; run with the numpy-1.26 shadow dir
`.venv-embed-pkgs` via PYTHONPATH, plus `USE_TF=0`). The 110 herbs with no
attribute fields get zero vectors and are isolated in the similarity graph.
Row order matches the model herb index. Used by `HGHDA_cold_text.conf`
(injection) and, via `tools/build_herb_sim.py`, `HGHDA_cold_sim.conf`
(herb-herb kNN channel).

### LLM-completed attribute embedding

`herb_texts_enriched.tsv` / `herb_text_embedding_enriched-64.txt` /
`herb_sim_enriched_knn10.txt`: same six-field format, but missing fields are
completed by a generative LLM (`tools/llm_enrich_herb_text.py`, any
OpenAI-compatible API via `LLM_API_KEY/LLM_BASE_URL/LLM_MODEL`). Values
present in HERB 2.0 are kept verbatim from the tsv — the LLM only fills
fields marked missing (structured, database-style output; no free prose).
This run (DeepSeek deepseek-chat): 539 herbs received 1,409 completed fields
(`herb_llm_filled.json` audit); raw responses cached in
`herb_llm_cache_fields.json`; only HERB006364 (Aspergillus fumigatus, a
non-medicinal fungus) stayed empty — the LLM correctly answered "Unknown"
for all six fields. LLM-completed content is model prior knowledge, used
only as auxiliary features/similarity priors, never as labels. Used by
`HGHDA_cold_llm.conf` / `HGHDA_cold_llmsim.conf`.

`herb_attr_incidence.txt` (568 × 207): herb↔attribute incidence for the
attribute hypergraph channel — the four categorical fields (Property /
Meridian / Medicinal part / Toxicity) parsed from the LLM-completed text by
`tools/build_herb_attr_incidence.py` (mean 7.2 labels/herb, 1 empty herb).
Used by `HGHDA_cold_attrch.conf` / `HGHDA_cold_both.conf` /
`HGHDA_cold_attratt.conf` (attention variant).

### Disease-side attribute data (three generations)

Disease index order = `P_D.txt` column-1 first appearance (1329 diseases).
All versions share the filename `disease_attr_incidence.txt` (overwritten per
generation; each rebuildable from committed raw data):

1. **Coarse Western (MeSH/HPO)**: `tools/fetch_disease_classes.py` crawls the
   HERB disease `summary` curated classes -> `disease_classes_raw.tsv`;
   `tools/build_disease_incidence.py` -> 1329×48 (mean 61 diseases/label).
2. **Fine Western (LLM three-level)**: `tools/llm_type_diseases.py` (DeepSeek;
   System/Category/Nature) -> `disease_types_llm.tsv` (638 categories);
   `tools/build_disease_incidence_llm.py` -> 1329×681 (mean 3.9/label,
   >10% giant-edge fuse).
3. **TCM-native (LLM 病名/病机/脏腑)**: `tools/llm_type_diseases_tcm.py`
   -> `disease_tcm_types.tsv` (341 distinct TCM disease names with pinyin,
   standard pathomechanism phrases, zangfu attribution; raw responses cached
   in `disease_llm_tcm_cache.json`); `tools/build_disease_incidence_tcm.py`
   -> 1329×1185 labels (B:/J:/Z: prefixes, giant-edge fuse).

LLM-typed content is model prior knowledge used only as channel structure /
features, never as labels.

## 4. Negative samples

All known H-D pairs are positives (rating 1). At training time
(`src/util/io.py`) an equal number of negatives is sampled at random without
replacement from `negativehdlist.txt`, the pool of all herb–disease pairs in
the universe **not** present in `H_D.txt` (rating 0). The pool is regenerated
per dataset variant by `tools/build_path_dataset.py`; the pool shipped with
`dataset-evidence` was generated for a 542-herb snapshot and does not overlap
the positives.

## 5. Switching between datasets

Configuration option `dataset.setup` selects the dataset directory
(default `./dataset`):

```
dataset.setup=-dir ./dataset-path        # paper-style pure path inference
dataset.setup=-dir ./dataset-evidence    # evidence-enhanced
```
