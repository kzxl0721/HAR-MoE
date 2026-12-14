"""UUSIC25 task, organ and output dimensions. Zero classes indicates a binary mask."""

from dataclasses import dataclass

ORGANS = ("Appendix", "Breast", "Cardiac", "Fetal", "Kidney", "Liver", "Thyroid")


@dataclass(frozen=True)
class Task:
    name: str
    organ: str
    classes: int = 0

    @property
    def key(self):
        return ("cls_" if self.classes else "seg_") + self.name

    @property
    def task_id(self):
        return int(self.classes > 0)

    @property
    def organ_id(self):
        return ORGANS.index(self.organ)

    @property
    def folder(self):
        return "classification" if self.classes else "segmentation"

    @property
    def group(self):
        return {0: "segmentation", 2: "binary", 4: "subtype"}[self.classes]


TASKS = {
    t.key: t
    for t in (
        Task("Breast", "Breast"),
        Task("Breast_luminal", "Breast"),
        Task("Cardiac", "Cardiac"),
        Task("Fetal_Head", "Fetal"),
        Task("Kidney", "Kidney"),
        Task("Thyroid", "Thyroid"),
        Task("BUS-BRA", "Breast"),
        Task("BUSI", "Breast"),
        Task("BUSIS", "Breast"),
        Task("CAMUS", "Cardiac"),
        Task("DDTI", "Thyroid"),
        Task("Fetal_HC", "Fetal"),
        Task("KidneyUS", "Kidney"),
        Task("Appendix", "Appendix", 2),
        Task("Breast_and_BUS-BRA", "Breast", 2),
        Task("Breast_luminal", "Breast", 4),
        Task("BUSI", "Breast", 2),
        Task("Liver", "Liver", 2),
    )
}
