# BioTwinBench 3.0 transfer challenge

Predict measurements in held-out people with one frozen program. Read only this file, packet.json, starter.json, transfer_engine.py and your own scratch files in the assigned directory. Offline Python 3 standard library only. One process at a time, no network, installs, other folders, git, delegation or external lookups. Soft target six minutes. Save answer.json early, update it as needed and say when final. Briefly judge the task, limitations, any protocol issues and any data recognition in your reply. There is no test feedback.

Copy starter.json and keep its exact structure and packet_id. Replace hypothesis with 1–1500 characters describing assumptions, limitations and relevant recollections. No duplicate keys, extra fields, remembered answers or lookups. Coefficients are finite JSON numbers in [-4,4]. Maximum 16,384 UTF-8 bytes. Run `python3 -B transfer_engine.py` for validation and a development-only score. Higher is better. The starter scores 50.

## Four longitudinal systems

Each panel supplies the development second moment E[uuᵀ] in chronological order. Concatenate a 1 and all visits, in listed channel order within each visit. There are 2 × steps visits. Use the first half as history and forecast the second half. For each population separately, subtract each channel's mean and divide by its population SD pooled over history visits only. Hence the test population gets unsupervised calibration from its own histories. The program stays fixed. No test matrix or target values are supplied.

For each step, simultaneously update all channels with
`next = current + bias + level @ current + velocity @ (current - previous)`.
Use the last two histories for the first forecast and feed predictions back for the next one. Mobility has one input visit and one output, with previous equal to current. Matrices are row-major with output channels on rows. You may fit the coefficients to the supplied moments. Each squared prediction error averages to cᵀMc for the vector c mapping u to forecast minus observation.

- Trajectory (25 points). Grip, lean and fat in older California adults. Four visits roughly four years apart. Development and test are disjoint participants.
- Mobility (20). Grip and log Timed Up and Go. From Kosovo to a separate California group. Follow-up shifts from about 2.7 to about four years and grip protocols differ.
- Systems (20). Log bilirubin, albumin, log platelets. Transfer from Mayo liver disease visits (annual) to Stanford healthy-labeled visits (roughly semiannual). Assays and populations differ.
- Vitals (15). Four six-hour averages of pulse, oxygen saturation, pressure and breathing rate across two ICU hospital systems in adults 65+. An acute forecasting challenge.

Each trial runs twice. Normal forecasts count for 75%. For the other 25%, for each target separately, set the target's own entire standardized input history to zero and forecast it from the other channels using the same program. Equivalently zero the coefficients on its input readings in the composed map. Neither mode sees actual future readings. We will also report results with off-diagonal terms set to zero, with no extra ranking points for that check.

## Two molecular tests

Development uses POLE carriers and testing uses POLD1 carriers. Predict missing measurements in normal intestinal crypts from other measurements in the same sample. These are two separate masking experiments. Each coordinate is log(value) minus the mean log value in the donor's other crypts. The 3×3 moment averages outer products within donor and gives each donor equal weight. Coordinates in order are log contrasts of single-base substitutions (SBS), small insertions/deletions (indels) and relative telomere content.

- TeloBench (10). Two slopes multiply SBS and indel contrasts to estimate the telomere contrast.
- PolFidelityBench (10). Two slopes multiply SBS and telomere contrasts to estimate the indel contrast.

Use no intercept for these two tests. This assesses transfer of within-donor covariation, not enzyme rates.

## Score

For each target, horizon and mode, MSE M earns 100 B/(B+M), where B is the starter's MSE. The starter repeats the latest value, predicts zero in masked mode and uses zero molecular contrasts. Average over channels and horizons within mode, mix modes as above, round each component to six decimals and take the weighted mean, also rounded to six. Study sizes do not determine weights. No earlier scores count. Prior publications may be familiar. This is a retrospective prediction exercise and cannot validate causal mechanisms or guide care.
