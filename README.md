# Stability of a frozen deep-learning ECG-age model under randomized dofetilide challenge

Companion analysis code for the paper *Stability of a frozen deep-learning ECG-age model under randomized dofetilide challenge: a validation study with a prospectively specified analysis plan*.

## Contents

- `analysis/` — analysis pipeline, machine-readable specification (`spec.json`), entry points (`entry_points.json`), blank output templates (`blank_templates/`), and test suite (`tests/`).
- `docs/` — supporting documentation and reference scripts. The authoritative preregistration is the sealed version `docs/PREREG_v5_0375be7005b2.md` (SHA-256 prefix 0375be7005b2); `docs/PREREG2.md` is an earlier draft kept because code comments cite its section numbers.
- `tools/` — roster structure checker used by the analysis pipeline.
- `work/required_tests.json` — frozen list of required tests (284 items) from the trust-root record.

## Requirements

Python 3.12+; see `analysis/ENVIRONMENT.md` for pinned dependencies.

## Running tests

```bash
python -m pytest -p no:cacheprovider -q analysis/tests
```

## Data sources

The pipeline requires waveform and clinical data from PhysioNet:

- ECGRDVQ — <https://physionet.org/content/ecgrdvq/>
- ECGDMMLD — <https://physionet.org/content/ecgdmmld/>
- ECGCIPA — <https://physionet.org/content/ecgcipa/>

These datasets are released under the **ODC-By v1.0** licence and must be downloaded separately; they are not included in this repository.

## Preregistration

OSF registration: <https://osf.io/7fczr/>

## License

License: MIT. See `LICENSE`.

Note: `analysis/blank_templates/qt_gate.csv` is not included here; regenerate all blank templates with `analysis.reporting.blank_templates`. Local mutation-test logs (`work/mutation-evidence/`) are also omitted because they contain machine-specific paths.
