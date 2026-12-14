"""Scan plan seeds for each move and pick one canonical plan per move.

Every seed's first candidate is planned for a lone pawn, executed without noise with the hold at
rest appended, and scored on its whole trajectory; per move, the passing seed whose grasp roll is
nearest the rest pose wins. Prints `PLAN_SEEDS=<seed per move, comma-separated>` in move order,
ready for `generate_dataset --plan-seed`. Runs in the `datagen` pixi env. Example:

    pixi run -e datagen python -m vla_chess.cli.scan_plan_seeds \
        --moves d7:d6,e7:e6 --seeds 0:160 --rest-hold 2 --workers 8 --out scan.json
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from dataclasses import asdict
from multiprocessing import Pool
from pathlib import Path

from vla_chess.analysis.plan_seeds import (
    REST_ROLL_DEG,
    PlanSeedCriteria,
    PlanSeedScore,
    choose_plan_seeds,
    score_plan_seed,
)
from vla_chess.cli.generate_dataset import parse_moves


def _score(job: tuple[str, str, int, float]) -> tuple[tuple[str, str], PlanSeedScore]:
    """Score one (source, target, seed, rest hold) job, keyed by its move."""
    source, target, seed, rest_hold = job
    return (source, target), score_plan_seed(source, target, seed, rest_hold)


def main(argv: Sequence[str] | None = None) -> int:
    """Scan the seeds of every move given on the command line.

    Args:
        argv: Command line without the program name; `sys.argv` is read when omitted.

    Returns:
        Process exit status: 0 when every move has a passing seed, 1 otherwise.
    """
    parser = argparse.ArgumentParser(prog="scan-plan-seeds", description=__doc__)
    parser.add_argument("--moves", required=True, help="source:target pairs, e.g. 'd7:d6,e7:e6'")
    parser.add_argument("--seeds", default="0:160", help="half-open seed range lo:hi")
    parser.add_argument("--rest-hold", type=float, default=2.0, help="seconds held at rest")
    parser.add_argument("--workers", type=int, default=4, help="parallel processes")
    parser.add_argument("--out", type=Path, required=True, help="JSON report of every score")
    args = parser.parse_args(argv)

    moves = parse_moves(args.moves)
    lo, hi = (int(v) for v in args.seeds.split(":"))
    jobs = [(s, t, seed, args.rest_hold) for s, t in moves for seed in range(lo, hi)]
    scores: dict[tuple[str, str], list[PlanSeedScore]] = {move: [] for move in moves}
    with Pool(args.workers) as pool:
        for done, (move, score) in enumerate(pool.imap_unordered(_score, jobs), start=1):
            scores[move].append(score)
            if done % 50 == 0:
                print(f"scored {done}/{len(jobs)}", flush=True)

    criteria = PlanSeedCriteria()
    report: dict[str, object] = {
        "criteria": asdict(criteria),
        "rest_roll_deg": REST_ROLL_DEG,
        "rest_hold": args.rest_hold,
        "scores": {
            f"{s}->{t}": [asdict(x) for x in sorted(v, key=lambda x: x.seed)]
            for (s, t), v in scores.items()
        },
    }
    try:
        chosen = choose_plan_seeds(moves, scores, criteria, REST_ROLL_DEG)
    except ValueError as err:
        report["error"] = str(err)
        args.out.write_text(json.dumps(report, indent=1))
        print(f"FAILED: {err}", flush=True)
        return 1
    report["chosen"] = {f"{s}->{t}": asdict(c) for (s, t), c in zip(moves, chosen, strict=True)}
    args.out.write_text(json.dumps(report, indent=1))
    for (s, t), c in zip(moves, chosen, strict=True):
        print(
            f"{s}->{t}: seed {c.seed}, grasp roll {c.grasp_roll_deg:.1f} deg, roll travel "
            f"{c.roll_travel_deg:.1f} deg, shove {c.shove_mm:.2f} mm, final {c.final_mm:.2f} mm",
            flush=True,
        )
    print("PLAN_SEEDS=" + ",".join(str(c.seed) for c in chosen), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
