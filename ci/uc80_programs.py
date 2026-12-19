"""Compile, assemble and execute every program in the uc80 inventory."""

import os
from pathlib import Path

import pytest

from ci.uc80_cases import load_programs
from ci.uc80_checks import INSTRUCTION_LIMIT, failure, known_failures
from uc386 import main
from uc386.dos_emu import assemble_and_run

HERE = Path(__file__).resolve().parent
INCLUDE = Path(main.__file__).resolve().parent / "lib/include"
PROGRAMS = load_programs(Path(os.environ.get("UC80_CHECKOUT", HERE.parent.parent / "uc80")))
KNOWN = known_failures(HERE / "uc80_known.csv", PROGRAMS)


@pytest.mark.parametrize("program", PROGRAMS, ids=lambda p: p.name)
def test_program(program, tmp_path):
    src = tmp_path / "program.c"
    asm = tmp_path / "program.asm"
    src.write_text(program.source)
    assert main.main(["-I", str(INCLUDE), str(src), "-o", str(asm)]) == 0
    result = assemble_and_run(asm, stdin_bytes=program.stdin.encode(), bundle_libc=False,
                              timeout_seconds=480, instruction_limit=INSTRUCTION_LIMIT)
    actual = failure(program, result, asm)
    known = KNOWN.get(program.name)
    if actual and actual == known:
        pytest.xfail(actual)
    if actual:
        pytest.fail(f"{program.name} failed with {actual}\n"
                    f"Previous failure: {known!r}\n"
                    f"Expected output: {program.expected[:500]!r}\n"
                    f"Actual output: {result.stdout[:500]!r}\n{result.error or ''}")
    if known:
        pytest.fail(f"{program.name} now passes. Remove its entry from uc80_known.csv.")
