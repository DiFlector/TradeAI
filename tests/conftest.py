from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for rel in ("services/shared", "services/backend", "services/ai-worker"):
    p = str(ROOT / rel)
    if p not in sys.path:
        sys.path.insert(0, p)
