from dataclasses import dataclass
from typing import Optional

from jumbax.core.common import dtypes

@dataclass
class CosineConfig:
    dtype: dtypes.Dtype
    n_threads: Optional[int]