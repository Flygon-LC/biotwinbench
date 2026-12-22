"""Published group summaries for the fixed longitudinal aging comparison.

Columns begin with pre, post (recovery day zero), then visits in days.
Only Skiles reports mean changes separately from the visit means used here.
"""

from dataclasses import dataclass

PMC = "https://pmc.ncbi.nlm.nih.gov/articles/PMC"
SOURCES = {
    "Rejc": PMC + "5813607/#tjp12761-tbl-0002",
    "Skiles": PMC + "13082186/#tjp70466-fig-0005",
    "Everson": PMC + "3600052/#T2",
    "Pomfret": "https://www.hods.org/pdf/content/Liver%20Regneration%20and%20Surgical%20Outcomes.pdf#page=3",
}
SUPPLEMENT = (
    "https://pmc-oa-opendata.s3.amazonaws.com/PMC13082186.1/TJP-604-3379-s001.docx"
)


@dataclass(frozen=True)
class Series:
    id: str
    study: str
    label: str
    age: int
    sample: str
    days: tuple
    means: tuple
    changes: tuple = ()

    @property
    def tissue(self):
        return "muscle" if self.study in ("Rejc", "Skiles") else "liver"

    @property
    def deltas(self):
        return self.changes or tuple(x - self.means[0] for x in self.means[1:])

    @property
    def deficit(self):
        return -self.deltas[0] / self.means[0]


_YOUNG = "18 enrolled. One missing day 2 biopsy. Counts by fibre type unspecified."
_OLDER = "18 enrolled. One missing day 7 biopsy. Counts by fibre type unspecified."
_DAYS = (7, 30, 90, 180, 365)
SERIES = (
    # Rejc Table 2, QF (cm³). Older groups differ in the extra intervention.
    Series(
        "young_mri",
        "Rejc",
        "Young · quadriceps MRI",
        23,
        "7 men",
        (14,),
        (1988, 1867, 1954),
    ),
    Series(
        "older_mri",
        "Rejc",
        "Older · quadriceps MRI",
        60,
        "8 men, control",
        (14,),
        (1663, 1524, 1613),
    ),
    Series(
        "added_mri",
        "Rejc",
        "Older · quadriceps MRI with extra intervention",
        59,
        "8 men, cognitive training and whey",
        (14,),
        (1702, 1561, 1648),
    ),
    # Skiles supplementary Table A3, cross-sectional area (µm²).
    Series(
        "young_i",
        "Skiles",
        "Young · type I fibre area",
        24,
        _YOUNG,
        (2, 7),
        (4101, 3745, 3832, 3994),
        (-357, -378, -108),
    ),
    Series(
        "older_i",
        "Skiles",
        "Older · type I fibre area",
        69,
        _OLDER,
        (2, 7),
        (3677, 3241, 3285, 3381),
        (-436, -393, -364),
    ),
    Series(
        "young_iia",
        "Skiles",
        "Young · type IIA fibre area",
        24,
        _YOUNG,
        (2, 7),
        (4542, 4197, 4135, 4314),
        (-345, -506, -228),
    ),
    Series(
        "older_iia",
        "Skiles",
        "Older · type IIA fibre area",
        69,
        _OLDER,
        (2, 7),
        (2750, 2283, 2481, 2312),
        (-467, -270, -472),
    ),
    # Everson Table 2, CT Vt/Vpre. No SPECT substitution.
    Series(
        "donors_ct",
        "Everson",
        "Right-lobe donors · CT",
        38,
        "12 enrolled. Estimated remnant n = 10, visits 8, 10, 10.",
        (11, 91, 185),
        (1, 0.31, 0.59, 0.78, 0.84),
    ),
    # Pomfret Table 3. Use the visit-specific sex strata including their own
    # day-zero estimates. The sole mean age is for the entire donor cohort.
    Series(
        "female_ct",
        "Pomfret",
        "Female donors · CT",
        36,
        "Estimated remnant n = 16, visits 16, 15, 14, 15, 11. Cohort age.",
        _DAYS,
        (100, 51.0, 59.8, 69.0, 72.9, 78.3, 79.8),
    ),
    Series(
        "male_ct",
        "Pomfret",
        "Male donors · CT",
        36,
        "Estimated remnant n = 27, visits 27, 27, 23, 22, 18. Cohort age.",
        _DAYS,
        (100, 48.5, 61.5, 71.0, 75.9, 81.2, 85.6),
    ),
)

EVIDENCE = (
    {
        "study": "Skiles · muscle",
        "source": SOURCES["Skiles"],
        "finding": "After 14 days of immobilization the older group had a larger increase in SA-β-Gal+ density from baseline on recovery days 2 and 7. The younger/older counts were 17/17 at baseline and after immobilization, then 16/17 and 17/16.",
        "limit": "Only direction is compared. The model lacks the CD11b+ p21+ macrophage subset that also increased more in older muscle at day 7.",
    },
    {
        "study": "Chia · skin",
        "source": PMC + "8135007/",
        "finding": "In 12 younger and 12 older adults after wounding, p21 rose significantly within the younger group. Neither group showed significant p16 induction.",
        "limit": "Biopsy intervals varied. Separate within-group tests cannot establish a difference between age groups.",
    },
    {
        "study": "Justice · thigh adipose",
        "source": PMC + "6001887/",
        "finding": "The study reports mean p16 positivity of 5.47% before and 2.17% after five months of resistance training with or without calorie restriction. Six of eight paired samples showed declines.",
        "limit": "The simulator lacks a separate adipose compartment. A smaller marker-positive fraction alone cannot identify removal.",
    },
    {
        "study": "Rodrigo-Torres · liver",
        "source": PMC + "12331437/",
        "finding": "In alcohol-associated hepatitis, senescence-associated transcripts declined over 28 days in paired liver samples (27 pairs). There was no clear change in p21 staining (12 pairs).",
        "limit": "These observations span two trial arms. Disease resolution differs from donor regrowth. Neither measurement separates arrest from removal.",
    },
)
