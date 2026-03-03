#!/usr/bin/env python3
from __future__ import annotations

import re
from typing import Dict, Iterable

_TIME_RE = re.compile(r"^TIME\s+([A-Za-z0-9_]+)=([0-9]*\.?[0-9]+(?:[eE][-+]?\d+)?)\s*$")


def parse_time_lines(lines: Iterable[str]) -> Dict[str, float]:
    """
    Parse strict timing lines:
      TIME key=value

    Returns dict key->float.
    Ignores non-matching lines.
    """
    out: Dict[str, float] = {}
    for ln in lines:
        m = _TIME_RE.match(ln.strip())
        if not m:
            continue
        key = m.group(1)
        val = float(m.group(2))
        out[key] = val
    return out