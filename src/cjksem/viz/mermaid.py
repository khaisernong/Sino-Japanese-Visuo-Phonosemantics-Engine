"""Mermaid diagram generators for the data model and pipeline."""

from __future__ import annotations

from pathlib import Path

# ── Static diagram templates ─────────────────────────────────────────
ZH_ENTITY_DIAGRAM = """\
graph TD
    R["Radicals (r)"] --> C["Characters (c)"]
    Q["Phonetic Classes (q)"] --> C
    C --> P["Pronunciation π"]
    C --> S["Semantics s"]
    C --> L["Lexicality ℓ"]
    C --> F["Frequency f"]
    R -.->|"transparency τ"| S
    Q -.->|"phonosemantic bias"| S
"""

JA_ENTITY_DIAGRAM = """\
graph TD
    T["Script type σ"] --> G["Graphemic form g"]
    G --> P["Phonology π"]
    G --> S["Semantics s"]
    T --> I["Indexicality ι"]
    P --> S
    K["Stratum κ"] -.->|"ideophone/mimetic"| P
    K -.-> T
    subgraph Simplex
        V["V (visuosemantic)"]
        PP["P (phonographic)"]
        II["I (indexical)"]
    end
"""

PIPELINE_DIAGRAM = """\
graph LR
    subgraph Data
        RAW["Raw data"] --> PRE["Preprocessing"]
    end
    PRE --> G["Grapheme features φ_G"]
    PRE --> PH["Phonology features φ_P"]
    PRE --> SE["Semantic embeddings φ_S"]
    G --> FWD["Forward models"]
    PH --> FWD
    SE --> FWD
    FWD --> EVAL["Evaluation / RSA / MI / kNN"]
    SE --> INV["Inverse decoders"]
    G --> INV
    PH --> INV
    INV --> EVAL
    EVAL --> VIZ["Visualisation / Reports"]
"""


def write_mermaid(content: str, path: str | Path) -> None:
    """Write a Mermaid diagram to a ``.mmd`` file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


def generate_all_diagrams(output_dir: str | Path) -> None:
    """Write all standard Mermaid diagrams to *output_dir*."""
    d = Path(output_dir)
    write_mermaid(ZH_ENTITY_DIAGRAM, d / "zh_entities.mmd")
    write_mermaid(JA_ENTITY_DIAGRAM, d / "ja_entities.mmd")
    write_mermaid(PIPELINE_DIAGRAM, d / "pipeline.mmd")
