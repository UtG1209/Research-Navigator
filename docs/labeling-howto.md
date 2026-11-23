# Hand labeling and freezing the judge

This is the gate before any test-topic scoring. Do these steps once, in order. Decisions: D39 in decisions.md.

## 1. Generate the pairs

You need S, A and B outputs on DEV topics only, their future pools, and the array-mode judge scores of each gap
(JudgeResult.scores, one dict per gap, in the same order as the gaps). Do not include system C or any test topic:
the tool refuses both.

The usual way is the dev baseline export (docs/runbook.md step 4), one file holding all three plus the judge
prompt's sha256; make-pairs refuses it (exit 2) if the judge prompt changed since it was scored:

```
python -m navigator.labeling.cli make-pairs --inputs labeling/inputs.json --out-dir labeling --n 100 --seed 0
```

The three separate files still work for making pairs, but their key records `prompt_sha256: null`, so freeze refuses
them; only pairs made with `--inputs` can be frozen:

```
python -m navigator.labeling.cli make-pairs \
  --outputs outputs.json --pools pools.json --judge-scores judge_scores.json \
  --out-dir labeling --n 100 --seed 0 \
  --dev-topics topicA,topicB   # only needed until navigator/topics/split.json exists
```

This writes two files and refuses to overwrite either:

- `labeling/pairs_blind.json`: what the labelers get. Only an opaque pair id, the gap, the paper title and abstract.
- `labeling/pairs_key.json`: system, topic, paper id and judge score per pair, plus the random salt behind the ids.
  Never give it to a labeler and do not open it until both people have finished labeling. Be honest about the limit:
  whoever runs make-pairs can see the key. Ideally that person does not look at it; at most commit its sha256
  (`shasum -a 256 labeling/pairs_key.json`) and commit the file itself only after labeling.

Check the printed count is 100. Commit `labeling/pairs_blind.json`.

## 2. Label (each person separately)

Each labeler runs this in their own terminal, under their own name. Do not discuss pairs or scores with each other
until both are done, and do not open the other person's labels file or the key file.

```
python -m navigator.labeling.cli label --labeler shaurya --pairs labeling/pairs_blind.json
python -m navigator.labeling.cli label --labeler utkarsh --pairs labeling/pairs_blind.json
```

- You see the gap, the paper title and abstract exactly as the judge sees them (gap cut to 600 characters, abstract
  to 1200), and the same 1-10 rubric the judge uses. Rate whether the paper works on THIS specific gap.
- Each answer is saved at once to `labeling/labels_<name>.jsonl`. Type `q` to stop; run the same command again to
  continue where you left off.
- The tool refuses a pairs file that contains system, topic or judge score fields.

## 3. Pair-mode judge scores

Freezing needs the pair-mode check (each pair judged on its own), so array mode can be compared with pair mode.
This makes about 100 live calls to the judge model in `navigator/config/base.yaml` (`judge:`). Put the key in the
environment first (`export ANTHROPIC_API_KEY=...`), then:

```
python -m navigator.labeling.cli pair-scores --blind labeling/pairs_blind.json --key labeling/pairs_key.json \
  --out labeling/pair_scores.json --cap 2
```

`--cap` is a hard USD limit. The judge LLM is built from the config with a spend tracker for that cap; responses are
cached in `cache/llm`. If some pairs fail (the judge replied badly twice), they are left out of the file and step 4
names the missing pair ids. Rerunning does not help: judge replies are cached, so a rerun replays the same bad reply.
Validate and freeze refuse while any pair is missing, so stop and decide as a team what to do and record it in
decisions.md before going on.

## 4. Validate

```
python -m navigator.labeling.cli validate --blind labeling/pairs_blind.json --key labeling/pairs_key.json \
  --labels-a labeling/labels_shaurya.jsonl --labels-b labeling/labels_utkarsh.jsonl \
  --pair-scores labeling/pair_scores.json
```

It refuses if the two labels files are the same file, have identical content, or have the same labeler name. It
prints, for array and pair mode: human-human kappa (plain and quadratic), judge-vs-human Spearman and quadratic
kappa, the number of positives (mean human score >= 7) and `ok_to_freeze`, plus `array_vs_pair`. The pre-registered
rules are: human-human quadratic kappa >= 0.6, at least 10 positives, judge-vs-human Spearman >= 0.5. They can be
made stricter in base.yaml, never weaker (the loader refuses).

If `ok_to_freeze` is false, stop and talk it through as a team. Do not relabel to pass, and do not change the rules
after seeing the result.

## 5. Freeze

```
python -m navigator.labeling.cli freeze --blind labeling/pairs_blind.json --key labeling/pairs_key.json \
  --labels-a labeling/labels_shaurya.jsonl --labels-b labeling/labels_utkarsh.jsonl \
  --pair-scores labeling/pair_scores.json --mode array
```

Freeze refuses (exit 2) unless pairs_key.json and pair_scores.json both record the sha256 of the current
`navigator/scoring/judge_prompt.txt` (make-pairs --inputs and pair-scores write it). An edited prompt, or a key from
the three-file form, means regenerating the baseline, pairs and scores.

Use `--mode pair` if `array_vs_pair.recommend_pair_mode` is true; freezing array mode is then refused. This fits the
hit threshold and writes `navigator/scoring/threshold.json` and `navigator/scoring/frozen.json` together (both or
neither); it refuses if either already exists. frozen.json records the sha256 of judge_prompt.txt and judge.py, the
mode, threshold, judge model and provider, the validation report, the rules and the sha256 of every input file.
Commit both files, the labels, the key and the pair scores right away.

## After freezing

Nothing may change in the judge prompt (`navigator/scoring/judge_prompt.txt`), `navigator/scoring/judge.py`, the judge
mode, the threshold or the judge model/provider. score_system, false_gap_rate and specificity check all of them
against `frozen.json` and refuse to run if any differ or the file is missing. Never delete or edit `frozen.json` or
`threshold.json` to get past this; before a test-topic run, `git status` should show both files and judge files clean.
