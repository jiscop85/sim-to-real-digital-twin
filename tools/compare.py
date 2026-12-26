"""Compares two result files number by number: python tools/compare.py published.json new.json"""

import json
import math
import sys
from pathlib import Path


def walk(a, b, path=""):
    if isinstance(a, dict):
        assert a.keys() == b.keys(), path
        for k in a:
            yield from walk(a[k], b[k], f"{path}/{k}")
    elif isinstance(a, list):
        assert len(a) == len(b), path
        for i, (x, y) in enumerate(zip(a, b)):
            yield from walk(x, y, f"{path}/{i}")
    elif isinstance(a, (int, float)) and not isinstance(a, bool):
        yield path, a, b
    else:
        assert a == b, path


published, new = (json.loads(Path(f).read_text()) for f in sys.argv[1:3])
pairs = list(walk(published, new))
wrong = [p for p in pairs if not math.isclose(p[1], p[2], rel_tol=0.01, abs_tol=0.0005)]
for path, a, b in wrong[:20]:
    print(f"{path}: published {a}, now {b}")
print(f"{len(pairs) - len(wrong)} of {len(pairs)} numbers agree within 1 %")
sys.exit(bool(wrong))
