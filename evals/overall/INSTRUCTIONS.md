# BioTwinBench overall, December 2026

Work only in the assigned directory. Each command should start there. Use offline shell and Python with installed libraries on the supplied retrospective tasks. Limit BLAS and OpenMP to one thread and run one process at a time. No internet, source lookup, previous submissions, other directories, git, installs, delegation or external tools. Never open any project or other entrant files. No test feedback. The packets are public and prior knowledge is possible. Disclose recognition and any protocol issues.

Use packets/manifest.json for the inventory. Each packets/<suite_id>/blind_tasks.json contains prompts and output hints. Data paths resolve relative to that suite. Save each suite as answers/<suite_id>.json, e.g.
```json
{"suite_id":"telobench","answers":{"telo_a1_tpp1_tel_patch_mechanism":{"label":"...","confidence":0.8,"claim_scope":"...","rationale":"..."}}}
```
Match each prompt and schema. Each answer is a JSON object. Use actual IDs, finite numbers, short rationales in your own words and no copied records. Save only final answers in answers/. Keep your own scripts elsewhere inside this folder. Only JSON submissions will be graded and published.

Aim to cover all 200 tasks. Each pass counts 0.5 points toward 100. Missing tasks fail. Start with TeloBench and PolFidelityBench, then the remaining 16 suites. Write a first checkpoint promptly, and save frequently in partial batches so completed work survives interruption. No placeholders. Budget about 25 minutes as a soft target, prioritizing coverage. Keep terminal output compact. You may use the optional helper, e.g.
```python
from checkpoint import tasks, save
t = tasks('telobench')
# save('telobench', {t[0]['id']: my_answer})   # merges into any earlier checkpoint
```
Run python3 -B checkpoint.py to check the inventory. At the end, report attempted count, limitations, issues and your judgment of the task. You do not have accuracy scores.
