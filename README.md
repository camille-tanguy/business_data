# Business data — fine-tuning

Python experiments for classifying licence text, including LoRA fine-tuning and a DeBERTa classifier.

## Contents

- `data/`: training and test datasets.
- `results/`: saved metrics, predictions and validation data.
- `labelling_rulebook.md`: labelling guidelines.
- `train_classifier.py`, `train_long_prompt.py`, `train_deberta.py`: training scripts.
- `check_model.py`, `validate_classifier.py`, `improve_classifier.py`: model checks and evaluation experiments.

The local Python environment, trained adapters and model checkpoints are excluded. Scripts that load trained adapters require regenerating them first.
