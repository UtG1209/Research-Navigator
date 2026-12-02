| Area | What it is | Items | Strongest links |
|---|---|---|---|
| AutoResearchClaw | The vendored research agent we wrap | 12,316 | Systems (S, A, C) |
| Tests | pytest suite mirroring navigator/ | 1,837 | Self-improvement loop, Config and types, LLM layer |
| Tooling | Scripts for data building, dry runs, health checks | 778 | Search and proxy, Systems (S, A, C), Config and types |
| Self-improvement loop | Improver, keep/drop gate, direction ledger | 353 | Tests, Experiment and report, Dev baseline |
| Config and types | Typed config loader and shared pydantic types | 351 | Tests, Self-improvement loop, Experiment and report |
| Docs and decisions | Specs, plans, runbook, decisions and error logs | 188 | Self-improvement loop, Systems (S, A, C), Scoring |
| Experiment and report | Test-topic experiment, noise repeats, results report, topics | 184 | Tests, Self-improvement loop, Config and types |
| Systems (S, A, C) | The three compared systems and the lessons store | 107 | Tests, Config and types, Self-improvement loop |
| Scoring | Matcher, judge and statistics | 102 | Tests, Search and proxy, Config and types |
| Search and proxy | Date-filtered cached search and the container proxy | 92 | Tests, Scoring, Integrity |
| Labeling | Hand-labeling tools that freeze the threshold | 85 | Tests, Scoring, Config and types |
| Dev baseline | Lessons store, dev baseline, labeling inputs | 78 | Self-improvement loop, Tests, Experiment and report |
| Integrity | Phase 2 paper integrity check | 77 | Tests, Search and proxy, Scoring |
| LLM layer | Agent and judge LLM clients, shim, rate limiting | 71 | Tests, Systems (S, A, C), Self-improvement loop |
| Isolation | Per (system, topic, seed) isolation of lessons and caches | 34 | Tests, Systems (S, A, C), Dev baseline |
| Guards | Leak guards that keep the future away from the agent | 27 | Tests, Search and proxy, Config and types |
| Real-label track | SYNERGY and SciFact adapters, screening metrics | 19 | Tests, Labeling |
