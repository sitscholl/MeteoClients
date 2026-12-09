from dataclasses import dataclass

import pandas as pd

from ..models import RequestIssue


@dataclass
class ChunkResult:
    data: pd.DataFrame | None
    issues: list[RequestIssue]