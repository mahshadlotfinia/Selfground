"""
data_loader/sets.py
Created on November 15, 2026

@author: Mahshad Lotfinia
https://github.com/mahshadlotfinia
"""

from typing import Dict, List, Tuple

from data_loader.sources import bhsd, brats, busbra, camelyon17, cxr, derm, fundus, lidc, mammo, nct_crc, picai


SOURCES = {m.DATASET: m for m in (cxr, mammo, fundus, derm, nct_crc, camelyon17, bhsd, lidc, brats, picai, busbra)}
TAUGHT, UNTAUGHT = "taught", "untaught"


def modality_sets(cfg: Dict) -> List[str]:
    return list(cfg["question_sets"]["modalities"])


def modality_config(cfg: Dict, modality: str) -> Dict:
    return cfg["question_sets"]["modalities"][modality]


def findings(cfg: Dict) -> List[Tuple[str, str, Dict]]:
    return [(m, f, fc) for m in modality_sets(cfg) for f, fc in modality_config(cfg, m)["findings"].items()]


def role(fcfg: Dict) -> str:
    return str(fcfg.get("role", TAUGHT))


def taught_findings(cfg: Dict) -> List[Tuple[str, str, Dict]]:
    return [(m, f, fc) for m, f, fc in findings(cfg) if role(fc) == TAUGHT]


def dev_dataset(fcfg: Dict) -> str:
    return str(fcfg.get("dev_dataset", fcfg["dataset"]))


def dev_datasets(cfg: Dict) -> List[str]:
    return list(dict.fromkeys(dev_dataset(fc) for _, _, fc in taught_findings(cfg)))


def taught_on(cfg: Dict, dataset: str) -> List[Tuple[str, str, Dict]]:
    return [(m, f, fc) for m, f, fc in taught_findings(cfg) if dev_dataset(fc) == dataset]


def group_cap(cfg: Dict, fcfg: Dict, label: int) -> int:
    if label == 1 and "positive_group_cap" in fcfg:
        return int(fcfg["positive_group_cap"])
    return int(fcfg.get("dev_group_cap", fcfg.get("group_cap", cfg["question_sets"]["group_cap"])))
