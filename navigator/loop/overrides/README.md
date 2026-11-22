# Prompt overrides for condition C

Improver-editable guidance for ARC stages 1-8 (hard rule 3). Applied by `navigator/systems/arc_runner.py`
for condition C only; A and B never see these files.

- One file per stage: `<stage_key>.md`, where `<stage_key>` is one of `topic_init`, `problem_decompose`,
  `search_strategy`, `literature_screen`, `knowledge_extract`, `synthesis`. (`hypothesis_gen` and
  `literature_collect` are refused: ARC never renders them on the stage 1-8 path we run.)
- The text is appended to that stage's user prompt through ARC's `prompts.extra_prompts`.
- Any other file name ending in `.md` (other than this README) makes the run fail, because ARC silently drops
  unknown stage keys.
- The stage 8 output format (ranked JSON gaps) lives in `navigator/systems/prompts/base.yaml`, which is frozen
  and not part of the allowlist.
