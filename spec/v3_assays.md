# Transfer between clinical cohorts and between molecular backgrounds

## Systems

Follow the downloads and source credits for [Mayo](v2_clinical.md#rebuild) (only pbcseq.csv) and [Stanford](v2_ipop.md#aggregate-format-and-replay). The [builder](../scripts/build_transfer.py) checks the exact files. Keep raw observations outside the repository.

Use the 145 four-visit Mayo participants from the earlier clinical study together for development. Eligibility still requires clotting time to preserve that selection, but the only inputs and targets are natural log bilirubin, albumin and natural log platelet count. Use all four Stanford visit windows chosen by the same healthy-visit algorithm described in the Stanford notes, now requiring TBIL, ALB and PLT. Apply the same transforms to those three values. This gives 55 evaluation participants. A model trained on annual observations in people with primary biliary cholangitis has to transfer to generally shorter intervals in another population. Visit labels do not guarantee health.

Channels are standardized within each cohort on the first two readings only. An equation transfers a pattern in these standardized coordinates. The Stanford file lacks unit metadata. There is no direct conversion across protocols, rates or disease states. Prior panels used other subsets of the same sources. The test withholds a population from fitting this panel, without claiming an unpublished validation cohort.

## Molecular contrasts

Use Robinson et al., [Supplementary Table 2](v2_crypt.md#source-and-reproduction), Nature Genetics 2021, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The new adaptation keeps all 109 normal intestinal crypts. Develop on 65 samples from seven POLE donors and test on 44 from six POLD1 donors. No donor crosses groups. The two tests share the same donors and several are from small inherited subgroups.

Take natural logs of SBStotal, IDtotal and telomere_content. For each sample subtract the mean of the corresponding log readings in the *other* samples from its donor. Average the outer products of the three contrasts within donor and then equally across donors. Round moments to twelve decimals at both steps. Each molecular test predicts one contrast conditional on the other two being observed. A target's other samples define the comparison, but their target values never enter the submitted predictors. The two tasks cannot jointly reconstruct two missing measurements.

This tests whether relative differences within donors transfer between proofreading backgrounds. The comparison removes donor-level totals, so age trends and differences in mean mutation burden between groups are outside scope. Differences in sampling and sequencing can drive the associations. These data cannot identify telomerase activity, proofreading kinetics or changes over time.
