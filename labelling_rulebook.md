# Labelling rulebook: permission / condition / limitation

Read Me First, clause classifier.
Everyone who labels or checks a sentence uses these rules, for real and generated sentences alike.

## The three labels

| Label | Question to ask | Typical words |
|---|---|---|
| **Permission** | Does the sentence **give** the user a right? | *may*, *is hereby granted*, *grants you*, *you are free to*, *permission to* |
| **Condition** | Does the sentence say what the user **must do** to use the work? (an action) | *must*, *shall include / retain / give*, *provided that*, *on condition that*, *you agree to* |
| **Limitation** | Does the sentence say what the user **cannot do**, or what they **do not get**? (a "no") | *may not*, *will not*, *must not*, *as is*, *without warranty*, *not liable*, *terminates* |

Examples from the proposal:
- "Permission is hereby granted, free of charge, to any person obtaining a copy of this software..." → **permission**
- "Redistributions of source code must retain the above copyright notice." → **condition**
- "The software is provided 'as is', without warranty of any kind." → **limitation**

## Decision order

Ask the questions in this order and stop at the first *yes*:

1. **Is it a rule at all?** If not, set it aside (no label). See "Sentences with no label".
2. **Does it make the user do something?** → condition (even if it also grants a right, rule 2 below).
3. **Does it forbid something, or take something away?** → limitation.
4. **Does it give a right?** → permission.

## Hard cases (decided)

1. **Prohibitions are limitations.** "You may not sublicense the Database." (ODC-By), "You will not use the Llama Materials to improve any other large language model." (Llama) → **limitation**. A condition is an *action* the user takes; a prohibition is a *no*.
2. **Mixed sentences are conditions.** "You may convey a work based on the Program... provided that you also meet all of these conditions" (GPL-3.0) → **condition**. The *provided that* part is what the user has to act on, and the bare permission is usually stated in its own sentence elsewhere. Real sentences are never rewritten or cut.
3. **Termination is a limitation.** "Any additional violation of these terms will cause your licenses to terminate automatically and permanently." (Elastic), the Llama patent-litigation clause → **limitation**: it limits what the user keeps.
4. **Disclaimers are limitations**: no warranty, no liability, no trademark or patent licence ("No trademark licenses are granted under this Agreement").
5. **The wording decides, not the obligation behind it.** "You may not remove or alter the substance of any license notices" (MPL) → **limitation**, because it is written as a "no". The same obligation written as an action, "Redistributions of source code must retain the above copyright notice" (BSD), → **condition**. We label the form of the sentence so that labellers and the classifier can apply the rule the same way every time. The cost: one obligation can get two labels depending on how a licence phrases it (a limitation to state in the report).

6. **A permission whose "provided that" is a no is still a condition.** "You may aggregate the Package... provided that you do not charge a licensing fee for the Package." (Artistic) → **condition**, like every mixed sentence (rule 2).
7. **"We claim no rights in the outputs" is a permission.** "Google claims no rights in Outputs you generate using Gemma." (Gemma, also OpenRAIL, DeepSeek) → **permission**: it leaves the user free to use what they generate. Same for "This agreement does not impose any restriction... on Results." (CDLA).
8. **"Comply with applicable laws" is a condition.** "You shall comply with applicable laws and regulations in your use of the Materials." (Qwen, also Llama 2) → **condition**, although every licence implies it.
9. **A grant limited to non-commercial use is a limitation.** "Reproduce and Share the Licensed Material... for NonCommercial purposes only" (CC BY-NC) → **limitation**: what the sentence adds is the "only". Same for "solely for your Non-Commercial Purposes" (FLUX). The rule needs the restriction in the sentence itself: "Any noncommercial purpose is a permitted purpose" (PolyForm), with no *only*, stays a **permission**.
10. **"Subject to this License" does not change the label; a requirement introduced by "provided that" / "if" does.** "Permission is hereby granted... subject to the following conditions" (MIT, the proposal's own permission example), "Subject to the terms and conditions of this License, each Contributor hereby grants..." (Apache) → **permission**. "Redistribution... is permitted provided that the following conditions are met" (BSD), "may use, modify, and share the Data... if that Data Recipient follows the terms of this agreement" (CDLA) → **condition** (rule 2): the "if" is something the user has to do. An "if" that only describes a situation does not count: "If the Library does not specify a license version number, you may choose any version..." (LGPL) stays a **permission**.

## Sentences with no label (set aside, not labelled)

The classifier keeps the three labels of the proposal and the demo, so sentences that are not rules about using the work are **set aside**:
- governing law, jurisdiction, courts, language of the licence;
- version numbers and who may publish new versions;
- reinstatement after termination ("your license is reinstated if you cease all violation");
- definitions, headings, preambles, contact details, "for more information...";
- statements about the licence itself ("This License does not affect...") when they neither give, require nor take away.

The notebook already sets aside headings, definitions and preambles automatically (`flag` column). The labeller marks the rest with `none`.
Consequence for the report: the classifier assumes its input is a rule, and always answers one of the three labels.

## Generated sentences

Two kinds, both made only from **training** sentences (never from a test sentence), both kept out of the test set:

- **Rewordings** (61, `data/generated.csv`): a real training permission said differently, to balance the labels (permissions are the rarest label). Version 2 makes them look like real licence text: long sentences, defined terms in capitals ("the Licensed Work"), "Subject to..." openings, and permissions that look negative on the surface ("nothing in this License restricts...", "is not restricted"). The first, short and clean versions were easier than real permissions and taught the model less. They avoid "only", "solely", "provided that" and requirement "if", so that they stay permissions under rules 2, 9 and 10. The old versions are kept in `data/generated_v1.csv`.
- **Minimal pairs** (40, `data/pairs.csv`): a real training sentence with one change that flips its label: 20 permissions turned into limitations (*may* → *may not*, *any purpose* → *non-commercial purposes only*), 20 limitations turned into permissions (*may not* → *may*). They teach the model that a "not" or an "only" changes the label (rules 1 and 9). Their content does not have to be realistic: what counts is the form.

For both: the checker re-applies this rulebook and does not trust the generator's label. A generated sentence may not be close to a test sentence: the test rule is a similarity below 0.70 to everything used in training, rewordings and pairs included (closest today: 0.67 for a rewording, 0.57 for a pair). Rewordings may not be near-copies of a training sentence either; pairs are, on purpose.

## Checking

- Every sentence in the final sets, training and test: Claude labelled it with this rulebook (two passes, borderline cases flagged CHECK), and one group member checked every label. Disagreements are settled with this rulebook; if the rulebook does not settle it, the case is added here.
- No sentence was labelled by two people independently, so the agreement between two labellers is not measured (see `dataset_decisions.md`).
