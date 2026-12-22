"""Compare one optional pass at a time on the verified uc80 source inventory."""

import argparse
from copy import deepcopy
from concurrent.futures import ProcessPoolExecutor
import csv
import hashlib
from pathlib import Path
from statistics import geometric_mean
import sys
from tempfile import TemporaryDirectory

from ci.uc80_cases import load_programs
from ci.uc80_checks import INSTRUCTION_LIMIT
from uc386 import main
from uc386.dos_emu import assemble_and_run

INCLUDE = Path(main.__file__).parent / "lib/include"
FIELDS = ("name", "pass", "status", "bytes", "instructions", "sha256", "detail")


def measure(job):
    name, source, stdin, want, controls = job
    rows = []
    cache = {}
    with TemporaryDirectory() as tmp:
        src = Path(tmp) / "program.c"
        out = src.with_suffix(".asm")
        src.write_text(source)
        try:
            config = main.WATCOM_FLAT32
            predefines = {**main.I386_DOS_PREDEFINES, **config.predefined_macros()}
            pp = main.Preprocessor([str(INCLUDE)], target_predefines=predefines)
            unit = main._frontend_parse(pp.preprocess(source, str(src)), str(src), kr_prepass=False)
            optimizer = main.ASTOptimizer(3, type_config=config)
            unit = optimizer.optimize(unit)
        except Exception as exc:
            return [(name, "default", "error", "", "", "", str(exc)[:240])]
        for control in ("default", *controls):
            try:
                # Each build starts with a private copy of the same optimized tree.
                tree, opt = deepcopy((unit, optimizer))
                test_pass = None if control in ("default", "full-printf") else control
                gen, code = main.generate(tree, opt, src.stem, test_pass)
                calls = 0 if control == "full-printf" else gen.integer_print_calls
                key = code, calls
                if key not in cache:
                    out.write_text(main.finish_assembly(code, integer_print_calls=calls))
                    res = assemble_and_run(out, stdin_bytes=stdin.encode(), bundle_libc=False,
                                           keep_intermediate=True, timeout_seconds=480,
                                           instruction_limit=INSTRUCTION_LIMIT)
                    if res.error or res.timed_out:
                        raise ValueError(res.error or "execution timeout")
                    image = out.with_suffix(".bin").read_bytes()
                    output = res.stdout.replace("\r\n", "\n")
                    status = "pass" if output == want and res.exit_code == 0 else "wrong"
                    detail = "" if status == "pass" else repr((res.exit_code, output[:60], want[:60]))
                    cache[key] = (status, len(image), res.instructions_executed,
                                   hashlib.sha256(image).hexdigest(), detail)
                rows.append((name, control, *cache[key]))
            except Exception as exc:
                rows.append((name, control, "error", "", "", "", str(exc)[:240]))
            if control == "default" and rows[-1][2] != "pass":
                break
    return rows


def report(scores, controls):
    """Compare each control with the default. Include ties in the mean."""
    print(f"{len(scores)} scored programs. Positive percentages indicate a reduction.")
    for control in controls:
        for index, metric in enumerate(("bytes", "instructions")):
            ratios = [pair[control][index] / pair["default"][index] for pair in scores.values()]
            wins = sum(r < 1 for r in ratios)
            losses = sum(r > 1 for r in ratios)
            saved = 100 * (1 - geometric_mean(ratios))
            print(f"{control} {metric} wins={wins} losses={losses} reduction={saved:.4f}%")


def run():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("uc80", type=Path)
    ap.add_argument("-j", type=int, default=3)
    ap.add_argument("-o", type=Path, required=True)
    ap.add_argument("--controls", nargs="+", choices=sorted(set(main.CONTROLS) | {"full-printf"}),
                    default=sorted(main.CONTROLS))
    args = ap.parse_args()
    if args.j < 1 or len(set(args.controls)) != len(args.controls):
        ap.error("Use a positive worker count and specify each control once.")
    programs = load_programs(args.uc80)
    jobs = [(p.name, p.source, p.stdin, p.expected, args.controls) for p in programs]
    failures = 0
    scores = {}
    with args.o.open("w", newline="") as stream, ProcessPoolExecutor(args.j) as pool:
        writer = csv.writer(stream)
        writer.writerow(FIELDS)
        for program, rows in zip(programs, pool.map(measure, jobs), strict=True):
            writer.writerows(rows)
            if any(row[2] != "pass" for row in rows):
                failures += 1
            elif program.scored:
                scores[program.name] = {row[1]: row[3:5] for row in rows}
            stream.flush()
    print(f"{len(jobs)} programs, {failures} with errors or output differences")
    if not failures:
        report(scores, args.controls)
    return int(bool(failures))


if __name__ == "__main__":
    sys.exit(run())
