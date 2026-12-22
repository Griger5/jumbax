from dataclasses import dataclass
from typing import Optional

from jumbax.core.common.config import Config

@dataclass
class CosineConfig(Config):
    n_iters: int
    n_threads: Optional[int]