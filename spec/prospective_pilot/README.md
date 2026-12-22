# A one-question pilot for a cohort partner

Open Meadow is fictional. [The example registration](questions.json) contains no participant data. Its dates, population and thresholds are illustrative. The 0.50 baseline gives equal odds to the event happening or not. The event is a group share of **at least 25%**. These numbers are examples, with no clinical interpretation.

## Draft inquiry email

**Subject — Could we test one forecast before your next cohort wave?**

Hello,

Would your team consider a small pilot using a walking-function question already in your next scheduled survey? We would record a probability before the wave begins. Your team would retain the records and decide whether it can release a single yes or no about the group after the wave closes.

Could we first discuss the timing, question wording, cohort approval process and disclosure rules? Please leave all participant information out of any reply. We would proceed only with written approval.

Thank you,
Flygon Labs

## Custodian checklist

- [ ] Obtain written cohort approval for the question, independent witness, permitted outputs and any publication. Agree on eligibility, denominator, threshold, suppression rules and baseline before registration. Keep all records and identifiers at the site.
- [ ] Register the final wording and freeze the forecast **before 15 February 2028 at 00:00 UTC**. Give both receipts to an independent timestamp witness. Confirm no wave responses existed then.
- [ ] After the March–June wave, apply the registered rules privately. From **1 August 2028 at 00:00 UTC**, return only the approved event code, 1 for yes or 0 for no. Use `null` for insufficient data, changed wording or withheld release. The example minimum of 100 never overrides site policy.
- [ ] Verify the receipts against the witness and document when responses were first observed and when the result became public, if ever. A forecast made before observation is prospective. An already observed but confidential result is a private holdout. Later publication cannot turn it into a prospective forecast.

See the [registration and scoring guide](../prospective.md). One binary event tests the workflow. It cannot establish forecasting skill.

## Finding an independent custodian

The simplest request is for the site to score a frozen prediction using a measurement it already plans to collect. Start with one aggregate outcome and use a prior wave to propose a credible baseline. Ask the site to check that prior analyses, abstracts, dashboards and preprints have not disclosed the answer. Ask when collection begins, who can see the data, how the site will attest timing, and which aggregate outputs may be released. Never send unpublished participant records to a general chatbot, public repository or ordinary Colab notebook.

- The [NIA directory](https://www.nia.nih.gov/research/data-sharing-resources-researchers) lists longitudinal studies of aging. The [Baltimore Longitudinal Study of Aging listing](https://healthdatagateway.org/en/dataset/1926) identifies BLSAdata@nih.gov as a contact. Permissioned access requires its own approved proposal and data use agreement. Ask whether a site-run future forecast is feasible before requesting access.
- [Sage Bionetworks and DREAM](https://sagebionetworks.org/support-a-data-challenge) organize biomedical benchmarking challenges. Contact partnerwithus@sagebionetworks.org about planning and evaluation. A data owner must separately agree to participate.
- For a low-cost rehearsal, freeze a forecast ahead of a public release. The [Health and Retirement Study timetable](https://hrs.isr.umich.edu/news/general-announcements/proposals-invited-new-experimental-modules-2026) estimated preliminary 2026-wave data in July 2027. Verify timing, fields, eligibility and access before using that option. Data may already have been collected. Label this a pre-release forecast unless the site confirms collection started after prediction.
- [OSF Registrations](https://help.osf.io/article/330-create-a-preregistration) can timestamp a read-only plan, with an embargo option. Have a custodian independently retain the approved protocol and prediction receipt before collection. Do not upload confidential material. A timestamp alone cannot establish that the outcome was unknown.

These are possible contacts and procedures. No partner has agreed to provide outcomes. No message has been sent.
