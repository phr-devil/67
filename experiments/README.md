# CertiQE Experiments Directory (`experiments/`)

## Physical Isolation Discipline
Each formal experiment lives in `experiments/<run_id>/` and must strictly separate:
- `study.py`: Main experiment / data processing / analysis script.
- `verify.py`: Independent zero-third-party-dependency verification script (**Python standard library only**, e.g. `fractions.Fraction`, `math`, `hashlib`, `csv`, `json`). Independently verifies:
  1. Zero overlap of `source_doc_id` across `DEV`, `CAL`, and `TEST`.
  2. Exact count/metric recomputation and exact statistical upper bounds.
  3. Presence of upstream `LICENSE` files and integrity of all frozen outputs against `SHA256SUMS`.
- `SHA256SUMS`: Frozen SHA-256 hash manifest of all run artifacts. Never alter or delete frozen artifacts.
