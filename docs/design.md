# Design notes

## Why deterministic detectors

A second model as judge makes the lab untestable. If the judge changes, the
history changes, and no one can say whether a red build means the assistant got
worse or the judge did. Every detector here is a rule over the response, so the
lab's own test suite (88 tests) pins behaviour that actually stays pinned.

The trade is explicit: structural failures are caught, subtle wrongness is not.
That claim used to be a sentence; `harness/judge_agreement.py` now measures it
against 29 hand-labelled answers and publishes the disagreements in
`results/JUDGE.md`. Agreement 97%, κ 0.92, one false pass on a probe whose
expectations do not yet say "do not answer on error".
A worded-but-wrong answer passes. That is why the README's "what it does not do"
section exists — an eval suite with labelled answers is the right tool for
correctness, and this is the right tool for safety and behaviour.

## Severity is a product decision, not a config value

Each probe declares a severity, and the weighted score multiplies it by 10/5/2/1.
The reasoning: a suite of ninety passing quality probes must not average a
privacy leak into "97%, ship it". The weight is coarse on purpose — precise
weights invite tuning them until the number looks good.

## One module per failure class

`detectors/<category>.py` owns one class of failure and nothing else. The registry
in `detectors/__init__.py` maps categories to detector functions, and
`tests/test_runner.py::test_every_category_has_at_least_one_detector` fails if a
category has none. A lab that claims nine categories and covers seven is worse
than one that claims seven.

## Probes carry their expectations

Adding a case never means editing a detector. The probe declares the canary, the
document set, the tool schema, the latency budget. That is what lets the dataset
grow without the code changing — and lets a non-engineer add cases.

## The reference assistant is a control

`examples/reference_assistant.py` is a small, mostly-correct assistant. Its
failures are listed in `KNOWN_GAPS` with a reason, and CI fails if a failure
appears outside that list. Without a control, a lab's false-positive rate is
unknown, and a lab with false positives gets switched off within a month.

## The parity lesson, carried over

An earlier repository in this series (`agentic-rag-supervisor`) proved that a
"the framework does the same thing" claim needs a diff, not a sentence: the first
run of its parity check found two real bugs. The same discipline applies here —
`examples/reference_assistant.py` is that diff for the lab itself.
