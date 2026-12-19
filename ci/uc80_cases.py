"""Read all verified test programs from a uc80 checkout."""

from dataclasses import dataclass
import hashlib
from pathlib import Path
import sys


@dataclass(frozen=True)
class Program:
    name: str
    source: str
    stdin: str
    expected: str

    def fingerprint(self):
        """Bind a known failure to this source, runtime input and reference output."""
        data = "\0".join((self.source, self.stdin, self.expected))
        return hashlib.sha256(data.encode()).hexdigest()


def verify_inventory(programs, expected, minimum=1001):
    names = {program.name for program in programs}
    if len(programs) != len(names):
        raise ValueError("The uc80 inventory contains duplicate program names.")
    if len(names) < minimum or names != set(expected):
        raise ValueError(f"Unexpected uc80 inventory ({len(names)} programs). "
                         f"Check {sorted(names.symmetric_difference(expected))}.")


def load_programs(checkout: Path):
    bench = checkout.resolve() / "bench"
    if not (bench / "corpus.py").is_file():
        raise FileNotFoundError(f"Set UC80_CHECKOUT to the uc80 directory. Cannot find {bench}/corpus.py.")
    sys.path.insert(0, str(bench))
    try:
        import check_loop_ir
        import corpus
        import early

        programs = [Program(case.name, source, case.stdin, expected)
                    for case, source, expected in corpus.verified()]
        verify_inventory(programs, corpus.references())
        loops = []
        for name, source in check_loop_ir.applications():
            digest, expected = check_loop_ir.REFERENCES[name]
            if early.digest(source) != digest:
                raise ValueError(f"Source mismatch for {name}")
            loops.append(Program("ir-" + name, source, "", expected))
        verify_inventory(loops, {"ir-" + name for name in check_loop_ir.REFERENCES}, minimum=4)
        if {p.name for p in programs} & {p.name for p in loops}:
            raise ValueError("A loop test has the same name as a corpus program.")
        return loops + programs
    finally:
        sys.path.remove(str(bench))
