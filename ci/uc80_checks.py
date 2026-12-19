"""Compare actual uc386 results with the uc80 references and known failures."""

import csv
import hashlib
import re

INSTRUCTION_LIMIT = 50_000_000


def known_failures(path, programs):
    by_name = {p.name: p for p in programs}
    known = {}
    with path.open(newline="") as stream:
        for row in csv.DictReader(stream):
            name = row["program"]
            if not row["failure"] or name in known or name not in by_name:
                raise ValueError(f"Invalid or duplicate failure for {name}")
            if by_name[name].fingerprint() != row["input_and_reference_sha256"]:
                raise ValueError(f"Review the changed test for {name}")
            known[name] = row["failure"]
    return known


def failure(program, result, asm):
    """Return a stable diagnostic. The empty string means the program passed."""
    if result.error:
        error = result.error
        if error.startswith("nasm:"):
            # NASM includes temporary paths and line numbers in each diagnostic.
            message = error.partition(": error: ")[2].split("\n", 1)[0]
            if message == "binary output format does not support external references":
                symbols = sorted(set(re.findall(r"^\s*extern\s+(\S+)", asm.read_text(), re.M)))
                return "external references " + " ".join(symbols)
            return "nasm " + (message or error)
        return re.sub(r" \(EIP=0x[0-9a-f]+\)$", "", error)
    if result.timed_out:
        if result.instructions_executed != INSTRUCTION_LIMIT:
            raise TimeoutError(f"Wall clock timeout after {result.instructions_executed} instructions")
        return f"instruction limit {INSTRUCTION_LIMIT}"
    output = result.stdout.replace("\r\n", "\n")
    if result.exit_code != 0 or output != program.expected:
        digest = hashlib.sha256(output.encode()).hexdigest()
        return f"exit {result.exit_code} stdout {digest}"
    return ""
