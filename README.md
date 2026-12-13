# Pythia format × training-time: pre-registration

Timestamped public record of analysis plans for phase 2 of a study on how prompt format interacts with early training dynamics in Pythia language models (EleutherAI PolyPythias).

Each plan version is committed **before** any held-out run it covers. The file `PHASE2_PLAN.sha256` records the SHA256 of each plan version. Commit timestamps on this repository are the registration record.

Hypothesis (H): in the early Pythia training window, the direction of change in in-context behaviors depends on prompt format, and the dependence holds in the hidden states, not only at the output readout.

- `PHASE2_PLAN.md` v3, part 1: Gate 0 (readout confound), with the analysis code it pins (`gate0_extract.py`, `gate0_probe.py`, `gate0_readout.py`). The scripts import the phase-1 study design (`cue-study/design.py`, `cue-study/data/blocks.json`), which is not included here.

Author: Luke Li. Analysis assistance by AI agents (Claude), as disclosed in the plan.
- `PHASE2_PLAN_410M.md`: replication of the post hoc 160M format pattern on the nine unscored PolyPythias 410M runs (seeds 1–9), with its pinned scripts (`rep410_extract.py`, `rep410_tests.py`; the probe is `gate0_probe.py`, unchanged). Committed before any 410M seed is downloaded or scored. Gate 0 (above) returned INCONCLUSIVE; this plan tests a narrower hypothesis formed after that result.
- `PLAN_LAYOUT.md` v3: does a trivial prompt-layout change move the training step at which a few-shot skill passes a fixed bar, by more than the training seed does? Pythia-160M seeds 2–9, scored on these items for the first time. Frozen items: `layout_items.json`, built by `make_layout_items.py` from the generator in `exploratory_curriculum.py`. Scripts: `layout_score.py`, `layout_tests.py`. Committed before any of seeds 2–9 is scored on these items.
- `PLAN_LAYOUT_410M.md`: replication of the layout study on the nine Pythia-410M runs (seeds 1–9, never scored on these items), plus a pre-registered midpoint-shift test and an area check. It uses the same frozen items (`layout_items.json`, sha 1c1f22a2…). Scripts: `layout_score410.py` (the registered scorer with only model size, folder and gate changed) and `layout_tests410.py`. Committed before any 410M run is scored on these items.
