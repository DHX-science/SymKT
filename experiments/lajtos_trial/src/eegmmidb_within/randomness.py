from __future__ import annotations

import os
import random

import numpy as np


def derive_seed(base_seed: int, subject: str, fold: int = 0, fraction_index: int = 0) -> int:
    subject_number = int(subject.removeprefix("S").removeprefix("P"))
    return int((base_seed + 1009 * subject_number + 97 * fold + 17 * fraction_index) % (2**31 - 1))


def seed_everything(seed: int, deterministic: bool = True) -> None:
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch
    except ImportError:
        return
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True

