Frozen lessons store for conditions B and C (copied into each run's snapshot).

Populated ONCE, from dev topics only (never test topics), then made read-only
(`chmod -R a-w`). Expected content: `lessons.jsonl` in ARC's EvolutionStore format.
snapshot_for() copies it fresh per (system, topic, seed) and re-stamps timestamps;
it never writes here. Empty until the dev-topic seeding run (a later task).
