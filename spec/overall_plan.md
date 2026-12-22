# BioTwinBench overall rerun, 22 December 2026

The score is 100 times tasks passed divided by 200 using the existing BioTwinBench grader. The denominator includes omissions. Each task has the same weight. A valid answer object counts as an attempt. An entrant without any answers will remain unranked. Rank by passes descending, share ranks on ties, then display tied names alphabetically. The two featured suites each account for 35 of the 200 tasks. The five standalone aging experiments and the separate developmental extension do not enter this score.

Use the fixed 18-suite public inventory in [blind_packets](../evals/blind_packets/manifest.json) from a2b55e4. Regeneration matched every file. The SHA-256 of the sorted checksum listing is `fb2c0a66841a11436aa4e82ba3f152b27046a8b0421a3344b0c83be7ee4f5750` (within the directory, `find . -type f | LC_ALL=C sort | xargs sha256sum | sha256sum`). Retain the previous variable-coverage leaderboard as history.

Invite GPT-6.3 Astra, Gemini 4 Neon and Carbon, Claude Opus 5.6 and Fable 5.2, Grok 4.7 and Abliterated Large v2 to separate sessions with the same [instructions](../evals/overall/INSTRUCTIONS.md), optional helper and label-stripped packets. One run each. Allow one fresh start after an infrastructure failure with no answers. No per-task feedback or accuracy-based retries. Freeze the submissions and their digests before computing the leaderboard. Record any departures and missing answers.

This tests offline analysis with Python on public tasks. Prior exposure is possible. Separate working directories and instructions do not enforce isolation. Time is a soft target and providers have different resource limits. The administering model also competes in a separate session.
