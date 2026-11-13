#!/usr/bin/env python3
"""Audit whether the numbers in learned rules exist in the cited seeds' logs.

Heuristic, not a gate: a rule may contain a derived quantity (a distance, a
ratio) that no single log line prints, and a rounded value only matches within
tolerance.  The point is to surface a number that appears nowhere in the seeds
the rule cites, which is the signature of a fabricated or misremembered fact.

Usage::

    ./.venv/bin/python3 scripts/audit_learned_rules.py \
        outputs/_editor_agent/univtac_tactile_memory_match_learned_seed_007

Reads ``derived/report.json`` for the rules and their evidence seeds, and the
bundle's ``attempt/`` and ``history/`` directories for the measurements.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

# A hyphen between two digits is a range ("1.6-5.4"), not a negative number.
NUMBER_RE = re.compile(r"(?<![\d.])-?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?")


def numbers_in(text: str, *, claimed: bool = False) -> list[float]:
    values: list[float] = []
    for match in NUMBER_RE.finditer(text or ""):
        try:
            value = float(match.group(0))
        except ValueError:
            continue
        # Small integers in a rule are seed ids or counts ("2-6 mm off",
        # "seeds 2,3,5"), not readings; checking them would only add noise.
        if claimed and value.is_integer() and abs(value) <= 30:
            continue
        values.append(value)
    return values


def seed_values(bundle: Path, seed: int, current: int) -> list[float]:
    root = bundle / "history" / f"seed_{seed:03d}"
    if not root.exists() and seed == current:
        root = bundle / "attempt"
    if not root.exists():
        return []
    values: list[float] = []
    for name in ("stdout.log", "stderr.log", "program.py", "check_detail.json"):
        path = root / name
        if path.exists():
            values.extend(numbers_in(path.read_text()))
    return values


def tolerance(value: float) -> float:
    # Logs print more digits than a rule needs; 0.2% covers rounding of a
    # reading, and a small floor covers values quoted to two decimals.
    return max(0.01, abs(value) * 0.002)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    args = parser.parse_args()
    bundle = args.bundle.resolve()
    report = json.loads((bundle / "derived" / "report.json").read_text())

    cache: dict[int, list[float]] = {}
    current = int(report.get("seed") or 0)
    total = 0
    matched = 0
    for rule in report["rules_after"]:
        seeds = list(rule.get("evidence_seeds") or [])
        claimed = numbers_in(rule["rule"], claimed=True)
        print(f"\n{rule['name']}  seeds={seeds}")
        for value in claimed:
            total += 1
            best: tuple[float, int] | None = None
            for seed in seeds:
                if seed not in cache:
                    cache[seed] = seed_values(bundle, seed, current)
                for candidate in cache[seed]:
                    delta = abs(candidate - value)
                    if best is None or delta < best[0]:
                        best = (delta, seed)
            ok = best is not None and best[0] <= tolerance(value)
            matched += ok
            mark = "ok" if ok else "MISS"
            detail = (
                f"nearest seed {best[1]}: {best[0]:.4g} away" if best else "no seeds"
            )
            print(f"  {mark:4} {value:<12g} ({detail})")
    print(f"\nmatched {matched}/{total} numeric tokens")
    return 0 if matched == total else 1


if __name__ == "__main__":
    raise SystemExit(main())
