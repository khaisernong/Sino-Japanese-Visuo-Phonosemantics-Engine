# Sino-Japanese Visuo-Phonosemantics Engine (`cjksem`)

A modular Python framework for studying **Chinese and Japanese visuosemantics** (visual form → meaning) and **phonosemantics** (sound → meaning), with forward/encoding models, inverse/decoding models, identifiability analysis, and constrained generation.

## Quick start

```bash
# Install (core dependencies only)
pip install -e .

# Install with all optional backends
pip install -e ".[all,dev]"

# Run the test suite
pytest
```

## Project layout

```
configs/          YAML experiment configurations
data/             Raw / processed / external datasets (DVC-recommended)
src/cjksem/       Main library
  io/             Data loaders (Unihan, MakeMeAHanzi, KanjiVG, freq lists)
  preprocess/     Table building & normalisation
  grapheme/       Stroke graph + component tree + radical features
  phonology/      Chinese pinyin, Japanese mora, PanPhon wrapper
  semantics/      Embedding extraction + transparency functional τ
  models/         Forward models, inverse decoders, dynamics hooks
  eval/           RSA, MI, kNN overlap, CCA, permutation tests, graph analysis
  viz/            Simplex plots, RSA heatmaps, violins, Mermaid diagrams
  utils/          Seeds, splits, hashing
scripts/          CLI entry-points
tests/            pytest test suite
reports/          Generated figures, tables, Mermaid diagrams
```

## State spaces

| Space | Symbol | Description |
|-------|--------|-------------|
| Semantic | **S** ⊂ ℝ^d | FastText / BERT embedding vectors |
| Graphemic | **G** | Component tree + stroke graph + radical features |
| Phonological | **P** | PanPhon feature vectors (IPA) or pinyin/mora features |
| Lexicality | **L** | {0, 1} genuine vs pseudocharacter |

### Chinese (ZH)
For each character *c*: g(c), r(c) (radical), p(c) (position), q(c) (phonetic class), π(c) = (initial, final, tone), s(c), ℓ(c), f(c).

### Japanese (JA)
For each token *w*: σ(w) (script type), g(w), π(w) (mora sequence), s(w), ι(w) (indexicality), κ(w) (stratum).

**Script-choice simplex**: (V, P, I) ∈ Δ² where V = visuosemantic load, P = phonographic load, I = indexical load.

## Core modules

### Forward models
- `ZHVisuosemanticForward` — predict y from graphemic/radical features
- `ZHPhonosemanticForward` — predict semantic bias from phonological features
- `JAScriptConditionedForward` — predict y with script × phonology interactions

### Inverse decoders
- **Bayesian**: posterior(c|y) ∝ exp(β cos(s(c), s*)) × f(c)
- **Regularised**: score = cos + α log f − λ penalty_legal − λ_s penalty_script

### Alignment evaluation
- RSA (Spearman ρ), MI (binned), kNN overlap, CCA
- All with permutation null distributions
- Bonferroni and Benjamini–Hochberg FDR correction

## CLI usage

```bash
# Preprocess
python scripts/run_preprocess.py --config configs/zh.yaml --unihan data/raw/Unihan.zip

# Train forward model
python scripts/run_forward.py --config configs/zh.yaml --table data/processed/table.parquet

# Run inverse decoder
python scripts/run_inverse.py --config configs/zh.yaml --table data/processed/table.parquet

# Alignment evaluation
python scripts/run_alignment.py --config configs/zh.yaml --phon-vectors phon.npy --sem-vectors sem.npy

# Generate reports
python scripts/run_reports.py --config configs/zh.yaml
```

## Datasets and resources

| Resource | Use |
|----------|-----|
| Unicode Unihan (UAX #38) | Radical-stroke indices, readings, kPhonetic |
| MakeMeAHanzi | Stroke SVGs + component decomposition |
| KanjiVG | Japanese kanji stroke SVGs |
| SUBTLEX-CH | Chinese character/word frequencies |
| BCCWJ freq lists | Japanese word frequencies |
| PanPhon | IPA → articulatory feature vectors |
| FastText | Subword semantic embeddings |

## References

- Yang et al. (PACLIC 2018) — radical–character transparency ratings
- Tong et al. (2021) — graded semantic-radical priming
- Jiang et al. (2025) — semantic accessibility hierarchy
- Flint & Kislay (2025) — distributional phonosemantic iconicity
- Meng, Wan & Kit (2025) — diachronic Chinese sound symbolism
- Blasi et al. (2016) — cross-linguistic sound–meaning associations
- Kriegeskorte et al. (2008) — Representational Similarity Analysis

## Licence

MIT
