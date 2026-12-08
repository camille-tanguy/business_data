# Fine-tuning progress log

## Development audit — 2026-12-09
Original commit: 1922360d18aa76211fde7af3e07de03471c29825.
Existing saved validation results (not rerun): Qwen minimal 0.1742 macro F1; rulebook 0.3236; short LoRA 0.7770; long LoRA 0.8021; DeBERTa 0.7425. DeBERTa reload agreement 96/96.

Preserve the 313/96 grouped development split for comparability. New audit and fixed classical baselines are separate scripts. No test contents accessed. Test file remains in main and history; removal from development branch does not undo public exposure.

Pending: execute new scripts, verify dataset decisions and original similarity metric, audit annotation coverage, pin dependencies and model revisions, select limited LoRA/data experiments, freeze final protocol, evaluate test once, integrate and report. No claim of new experimental results.
