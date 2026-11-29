# Project 11: Character N-Gram Language Identification & Malayalam Script Profiler

**Course:** M4010104 / M4020104 Programming in Python — Digital University Kerala  
**Instructor:** Dr. Sunil TT  
**Repository:** `multilingual-script-detector`

---

## Architecture Flow

```mermaid
flowchart LR
    A["Raw CSV<br/>data/raw/language_detection_17_raw.csv"] --> B["src/ingestion.py<br/>ingest_dataset()"]
    B --> C["Cleaned CSV & Audit Log<br/>data/processed/"]
    C --> D["src/analyzer.py<br/>CharacterNgramIdentifier (Q3–Q9)"]
    D --> E["src/visualizer.py<br/>Matplotlib / Seaborn / Plotly (Q10–Q12)"]
    E --> F["Static Figures<br/>reports/figures/*.png"]
    E --> G["Standalone Dashboard<br/>reports/interactive_dashboard.html"]
    H["run_pipeline.py<br/>CLI Entry Point"] --> B
    H --> D
    H --> E
```

---

## Quick Start & Execution Commands

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Run the Standalone Pipeline
```bash
python run_pipeline.py \
  --input data/raw/language_detection_17_raw.csv \
  --output-dir data/processed \
  --report-dir reports
```
*(If `data/raw/language_detection_17_raw.csv` is an empty placeholder, `run_pipeline.py` automatically falls back to the pre-cleaned `data/processed/clean_language_detection.csv` and exits with code `0` on success.)*

---

## Runtime-Computed Findings Summary (Q1–Q12)

| Phase / Question | Module | Key Runtime Findings |
| :--- | :--- | :--- |
| **Q1–Q2: Ingestion & Validation** | `src/ingestion.py` | Validated `VALID_LANGUAGES` (17 classes); cleaned dataset contains **10,329** valid records and audit log (`data/processed/lang_detect_audit.log`). |
| **Q3: OOP N-Gram Profiler** | `src/analyzer.py` | `CharacterNgramIdentifier(ngram_size=3)` builds 17 language profiles (`top_n=300`, combined vocabulary **3,481** trigrams) and enforces `ValueError` when `top_n < 10`. |
| **Q4: Vectorized Cosine Similarity** | `src/analyzer.py` | Verified `np.dot()` / `np.linalg.norm()` equivalence with `np.allclose()` (`True`). Trigram (`n=3`) accuracy: **95.48%** (Bigram `n=2`: **94.10%**). |
| **Q5: Confidence Masking & Dravidian Overlap** | `src/analyzer.py` | Mean confidence **0.4185** (std **0.1648**); **8 / 10,329 (0.08%)** samples exceed `0.85`. Shared trigrams: Malayalam∩Tamil (**88**), Malayalam∩Kannada (**41**), Tamil∩Kannada (**27**), all three (**25**). |
| **Q6: OLS Regression** | `src/analyzer.py` | `Confidence_Score = 0.3911 + 0.000221 * Char_Length`, **$R^2 = 0.1155$**; estimated minimum length for `> 95%` confidence: **2,533** characters. |
| **Q7–Q8: Pandas Audit & Script Pivot** | `src/analyzer.py` | `5x2` Script Family `pivot_table(margins=True)` across `Arabic`, `Cyrillic`, `Devanagari`, `Dravidian`, and `Latin` (overall mean length **124.80**, mean confidence **0.4194**). |
| **Q9: Discriminative Trigrams** | `src/analyzer.py` | Wide-to-long `pd.melt()` + `.nlargest(5)` identifies top Malayalam trigrams (`ക്ക`, `ന്ന`, `ിക്`, `ങ്ങ`, `ത്ത`) vs. Tamil (`க்க`, `்கள`, `ங்க`, `ும்`, `கள்`). |
| **Q10: Language Distribution Chart** | `src/visualizer.py` | Horizontal bar chart highlighting **Malayalam** (594 samples) in navy blue at `reports/figures/primary_envelope.png`. |
| **Q11: Confusion Matrix & Violin Plot** | `src/visualizer.py` | Annotated `17x17` confusion heatmap (`reports/figures/correlation_heatmap.png`) and script-family character-length violin plot (`reports/figures/distribution_regimes.png`). |
| **Q12: Interactive HTML Dashboard** | `src/visualizer.py` | Standalone Plotly dashboard with custom hover tooltips saved to `reports/interactive_dashboard.html`. |

---

## Standalone Interactive HTML Dashboard

Open `reports/interactive_dashboard.html` directly in any web browser (no server required; Plotly.js is bundled inline). It displays mean cosine confidence scores across all 17 languages grouped by script family, with hover tooltips for sample count, classification accuracy (`%`), and mean character length.

---

## Contributor Git Commit & PR Log

| Commit | Author | Date | Summary |
| :--- | :--- | :--- | :--- |
| `73396a4` | `rishurajeshcs26` | 2026-11-05 | Initial commit: Repository structure for `multilingual-script-detector` |
| `ac2a2e6` | `salini-m-cs26` | 2026-11-28 | Initialize `development_cycle.ipynb` |
| `1c7f1bf` | `rishurajeshcs26` | 2026-11-28 | Merge PR #1 (`feature/ingestion`) |
| `4bda867` | `salini-m-cs26` | 2026-11-28 | Merge PR #2 (`main`) |
| `221819c` | `salini-m-cs26` | 2026-11-28 | Phase 1 and Phase 2 development notebook |
| `e48a42a` | `salini-m-cs26` | 2026-11-28 | Data ingestion and validation (`src/ingestion.py`) |
| `eb953d6` | `salini-m-cs26` | 2026-11-29 | Cleaned dataset and audit log (`data/processed/`) |
| `27f17c9` | `rishurajeshcs26` | 2026-11-29 | Merge PR #5 (`feature/processed-data`) |
| `18aecc9` | `rishurajeshcs26` | 2026-11-29 | Merge PR #4 (`feature/ingestion`) |
| `60c9819` | `rishurajeshcs26` | 2026-11-29 | `feat(analyzer)`: implement `CharacterNgramIdentifier` for Q3–Q9 analysis |
| `14f282c` | `rishurajeshcs26` | 2026-11-29 | `feat(visualizer)`: add Q10–Q12 matplotlib, seaborn, and plotly charts |
| `98fe794` | `rishurajeshcs26` | 2026-11-29 | `feat(pipeline)`: add standalone `run_pipeline.py` CLI and generate reports |
| `b3aa4d6` | `rishurajeshcs26` | 2026-11-29 | `docs(notebook)`: add repo-relative Q3–Q12 phases and update `requirements.txt` |
| `a1e043e` | `rishurajeshcs26` | 2026-11-29 | `docs(readme)`: add architecture, runtime Q1–Q12 findings, and verified commit log |
| `8e61a17` | `rishurajeshcs26` | 2026-11-29 | `feat(data)`: populate `data/raw/language_detection_17_raw.csv` with original dataset |
