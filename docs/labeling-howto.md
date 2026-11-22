# Hand labeling and freezing the judge

This is the gate before any test-topic scoring. Do these steps once, in order. Decisions: D39 in decisions.md.

## 1. Generate the pairs

You need S, A and B outputs on DEV topics only, their future pools, and the array-mode judge scores of each gap
(JudgeResult.scores, one dict per gap, in the same order as the gaps). Do not include system C or any test topic:
the tool refuses both.

```
python -m navigator.labeling.cli make-pairs \
  --outputs outputs.json --pools pools.json --judge-scores judge_scores.json \
  --out labeling/pairs.json --n 100 --seed 0 \
  --dev-topics topicA,topicB   # only needed until navigator/topics/split.json exists
```

Check the printed count is 100. Commit `labeling/pairs.json`.

## 2. Label (each person separately)

Each labeler runs this in their own terminal. Do not discuss pairs or scores with each other until both are done,
and do not open the other person's labels file.

```
python -m navigator.labeling.cli label --labeler shaurya --pairs labeling/pairs.json
python -m navigator.labeling.cli label --labeler utkarsh --pairs labeling/pairs.json
```

- You see the gap, the paper title and abstract, and the same 1-10 rubric the judge uses. Rate whether the paper
  works on THIS specific gap.
- Each answer is saved at once to `labeling/labels_<name>.jsonl`. Type `q` to stop; run the same command again to
  continue where you left off.

## 3. Validate

Optional but recommended: get pair-mode judge scores for the same pairs, to check array mode against pair mode.
In Python, with the judge LLM from the config:

```
from navigator.labeling.cli import pair_mode_scores, read_pairs
scores = pair_mode_scores(read_pairs("labeling/pairs.json"), judge_llm)   # json.dump to labeling/pair_scores.json
```

Then:

```
python -m navigator.labeling.cli validate --pairs labeling/pairs.json \
  --labels-a labeling/labels_shaurya.jsonl --labels-b labeling/labels_utkarsh.jsonl \
  [--pair-scores labeling/pair_scores.json]
```

It prints, per mode: human-human kappa (plain and quadratic), judge-vs-human Spearman and quadratic kappa, the number
of positives (mean human score >= 7) and `ok_to_freeze`. The pre-registered rules are: human-human quadratic kappa
>= 0.6, at least 10 positives, judge-vs-human Spearman >= 0.5. With pair scores it also prints `array_vs_pair`; if
`recommend_pair_mode` is true, freeze pair mode.

If `ok_to_freeze` is false, stop and talk it through as a team. Do not relabel to pass, and do not change the rules
after seeing the result.

## 4. Freeze

```
python -m navigator.labeling.cli freeze --pairs labeling/pairs.json \
  --labels-a labeling/labels_shaurya.jsonl --labels-b labeling/labels_utkarsh.jsonl --mode array
```

(`--mode pair --pair-scores labeling/pair_scores.json` for pair mode.) This fits the hit threshold, writes
`navigator/scoring/threshold.json` and `navigator/scoring/frozen.json`, and refuses to run if either already exists.
Commit both files and the labels.

## After freezing

Nothing may change in the judge prompt (`navigator/scoring/judge_prompt.txt`), the judge mode or the threshold.
`score_system` checks the prompt's sha256, the mode and the threshold against `frozen.json` and refuses to run if any
of them differ or the file is missing. Never delete or edit `frozen.json` or `threshold.json` to get past this.
