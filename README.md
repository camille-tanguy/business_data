# Read Me First — licence clause classification

Ctrl+Agree Business Data Science project. Labels: permission, condition, limitation. RAG is separate.

## Setup
Use Python 3.13 (original DeBERTa run: 3.13.3). Create and activate a virtual environment, then:

```sh
python -m pip install -r requirements.txt
python audit_dataset.py
python -m unittest discover -s tests
python train_baselines.py
```
Requirements are an unpinned dependency inventory, not a lockfile. Original DeBERTa versions and split hashes are in `results/deberta_robust/config.json`.

## Development protocol
Preserve the existing 313 training / 96 real validation rows. Group by licence family. The audit reproduces the development character TF-IDF overlap check, not necessarily the team's independent test similarity metric. The baseline fits vocabulary and classifier only on training rows and refuses to overwrite an existing run.

## Existing experiments
`train_classifier.py` creates the original split and trains short-prompt Qwen LoRA; rerunning can overwrite results. `train_long_prompt.py` reuses the split with the rulebook. `validate_classifier.py` checks adapter reload and prompt mismatch; `improve_classifier.py` evaluates candidate scoring. `train_deberta.py` selects the best validation checkpoint. Preserve local checkpoints; they are excluded from Git.

Saved validation macro F1: short LoRA 0.7770, long LoRA 0.8021, DeBERTa 0.7425. These are not independent test results.

## Test protection
Keep the frozen test CSV locally, outside version control. Do not open it until all experimental choices are frozen. The original commit contains the test file; branch removal does not erase history. Repository visibility and history remediation require owner action.

See `Fine_Tuning_Progress_Log.md` for decisions and outstanding work.
