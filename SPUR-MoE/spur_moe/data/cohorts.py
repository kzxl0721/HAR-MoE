"""Source cohorts in sampler order. Counts refer to the prepared benchmark splits."""

from dataclasses import dataclass

TASKS = ("segmentation", "classification", "detection", "regression")
TASK_BY_PREFIX = dict(zip(("seg", "cls", "det", "reg"), TASKS, strict=True))
SPLITS = ("train", "val", "test")


@dataclass(frozen=True)
class Cohort:
    name: str
    organ: str
    counts: tuple[int, int, int]
    targets: int = 1  # Classes or landmarks for the variable-size heads.

    @property
    def task(self):
        return TASK_BY_PREFIX[self.name[:3]]

    @property
    def folder(self):
        return self.name.split("_", 1)[1]


COHORTS = (
    Cohort("seg_Breast", "Breast", (105, 15, 30)),
    Cohort("seg_Breast_luminal", "Breast", (165, 23, 48)),
    Cohort("seg_Cardiac", "Cardiac", (53, 7, 16)),
    Cohort("seg_Fetal_Head", "Fetal", (84, 12, 25)),
    Cohort("seg_Kidney", "Kidney", (46, 6, 15)),
    Cohort("seg_Thyroid", "Thyroid", (299, 42, 87)),
    Cohort("seg_BUS-BRA", "Breast", (1312, 187, 376)),
    Cohort("seg_BUSI", "Breast", (452, 64, 131)),
    Cohort("seg_BUSIS", "Breast", (393, 56, 113)),
    Cohort("seg_CAMUS", "Cardiac", (350, 50, 100)),
    Cohort("seg_DDTI", "Thyroid", (326, 46, 94)),
    Cohort("seg_Fetal_HC", "Fetal", (699, 99, 201)),
    Cohort("seg_KidneyUS", "Kidney", (340, 48, 99)),
    Cohort("cls_Appendix", "Appendix", (978, 142, 282), 2),
    Cohort("cls_Breast_and_BUS-BRA", "Breast", (1415, 204, 406), 2),
    Cohort("cls_Breast_luminal", "Breast", (163, 22, 51), 4),
    Cohort("cls_BUSI", "Breast", (451, 66, 130), 2),
    Cohort("cls_Liver", "Liver", (383, 57, 110), 2),
    Cohort("det_TN5000", "Thyroid", (2099, 299, 601)),
    Cohort("det_SpinalCord", "Spine", (572, 81, 165)),
    Cohort("det_UterineFibroid", "Uterus", (361, 51, 104)),
    Cohort("reg_FUGC", "Uterus", (182, 26, 52), 2),
    Cohort("reg_GestationalAge", "Fetal", (1972, 281, 565), 3),
)
ORGANS = tuple(sorted({c.organ for c in COHORTS}))
BY_NAME = {c.name: c for c in COHORTS}
