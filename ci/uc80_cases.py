"""Read all verified test programs from a uc80 checkout."""

from contextlib import contextmanager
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
    scored: bool = False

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


@contextmanager
def bench_path(checkout: Path):
    bench = checkout.resolve() / "bench"
    if not (bench / "corpus.py").is_file():
        raise FileNotFoundError(f"Set UC80_CHECKOUT to the uc80 directory. Cannot find {bench}/corpus.py.")
    sys.path.insert(0, str(bench))
    try:
        yield
    finally:
        sys.path.remove(str(bench))


def load_programs(checkout: Path):
    with bench_path(checkout):
        import check_call_eval
        import check_literal_output
        import check_loop_eval
        import check_loop_ir
        import corpus
        import early
        import retention_report

        # Keep the uc80 comparison group stable. The V7 exp case and all
        # additional checks still have to pass on the 386.
        programs = [Program(case.name, source, case.stdin, expected, scored=case.name != "exp")
                    for case, source, expected in corpus.verified()]
        references = corpus.references()
        verify_inventory(programs, references)
        loops = []
        for name, source in check_loop_ir.applications():
            digest, expected = check_loop_ir.REFERENCES[name]
            if early.digest(source) != digest:
                raise ValueError(f"Source mismatch for {name}")
            loops.append(Program("ir-" + name, source, "", expected))
        verify_inventory(loops, {"ir-" + name for name in check_loop_ir.REFERENCES}, minimum=4)

        variants = [Program("ir-" + name, source, "", "ecfe\n")
                    for name, source in check_loop_ir.variants()]
        required = {"original", "unequal", "reverse", "increment", "descending",
                    "while", "explicit", "temporary", "conditional"}
        by_name = {p.name: p for p in variants}
        if not {"ir-" + name for name in required} <= by_name.keys():
            raise ValueError("Missing ModbusMaster loop variant.")
        if early.digest(by_name["ir-original"].source) != retention_report.MODBUS_SOURCE:
            raise ValueError("Review the ModbusMaster source and loop variants.")

        case, fixed, volatile, want = check_loop_eval.inputs()
        if Program(case.name, fixed, case.stdin, want, scored=True) not in programs:
            raise ValueError("The fixed loop test differs from the corpus.")
        loops.append(Program(case.name + "-volatile", volatile, "", want))

        calls = [Program(case.name, source, stdin, expected)
                 for case, source, expected, stdin in check_call_eval.inputs()]
        call_names = set()
        fresh = {spec[0] for spec in check_call_eval.FRESH}
        for spec, _, name, _, _ in check_call_eval.EXAMPLES + check_call_eval.FRESH:
            kinds = ["fixed", "changed", "volatile"]
            if spec in fresh:
                kinds.extend(["stdin-a", "stdin-b"])
            call_names.update(f"verify-{name}-{kind}" for kind in kinds)
        verify_inventory(calls, call_names, minimum=38)

        outputs = [Program(case.name, source, "", expected)
                   for case, source, expected in check_literal_output.examples()]
        verify_inventory(outputs, {"ct-" + key for key in check_literal_output.INPUTS}, minimum=4)
        extra = loops + variants + calls + outputs
        verify_inventory(extra + programs, references.keys() | {p.name for p in extra})
        return extra + programs
