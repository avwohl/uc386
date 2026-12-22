"""Check the uc80 result rules without downloads or a compiler."""

from dataclasses import replace

import pytest

from ci.uc80_cases import Program, verify_inventory
from ci.uc80_checks import INSTRUCTION_LIMIT, failure, known_failures
from uc386.dos_emu import Result

PROGRAM = Program("example", "int main(void) {return 0;}", "input", "ok\n")


@pytest.mark.parametrize("field", ["source", "stdin", "expected"])
def test_failure_requires_the_same_test(tmp_path, field):
    path = tmp_path / "known.csv"
    row = f"example,{PROGRAM.fingerprint()},previous failure\n"
    path.write_text("program,input_and_reference_sha256,failure\n" + row)
    assert known_failures(path, [PROGRAM]) == {"example": "previous failure"}
    with pytest.raises(ValueError):
        known_failures(path, [replace(PROGRAM, **{field: "changed"})])
    with pytest.raises(ValueError):
        known_failures(path, [])
    path.write_text(path.read_text() + row)
    with pytest.raises(ValueError):
        known_failures(path, [PROGRAM])


def test_missing_or_duplicate_program():
    with pytest.raises(ValueError):
        verify_inventory([PROGRAM], {"example"})
    with pytest.raises(ValueError):
        verify_inventory([PROGRAM], {"example", "missing"}, minimum=1)
    with pytest.raises(ValueError):
        verify_inventory([PROGRAM, PROGRAM], {"example"}, minimum=1)


def test_output_and_exit_status():
    ok = Result(stdout="ok\r\n", exit_code=0)
    assert not failure(PROGRAM, ok, None)
    prefix = "x" * 1000
    failures = {failure(PROGRAM, replace(ok, stdout=out, exit_code=code), None)
                for out in (prefix, prefix + "x") for code in (0, 1)}
    assert len(failures) == 4


def test_wall_clock_timeout_is_always_an_error():
    result = Result(timed_out=True, instructions_executed=INSTRUCTION_LIMIT)
    assert failure(PROGRAM, result, None) == f"instruction limit {INSTRUCTION_LIMIT}"
    with pytest.raises(TimeoutError):
        failure(PROGRAM, replace(result, instructions_executed=1), None)


def test_distinguish_external_symbols(tmp_path):
    asm = tmp_path / "program.asm"
    result = Result(error="nasm: program.asm:9: error: binary output format does not support external references")
    asm.write_text("extern  _scanf\n")
    assert failure(PROGRAM, result, asm) == "external references _scanf"
    asm.write_text("extern  _scanf\nextern  _sqrtf\n")
    assert failure(PROGRAM, result, asm) == "external references _scanf _sqrtf"


@pytest.mark.parametrize("status", ["pass", "wrong"])
def test_pass_comparison(monkeypatch, tmp_path, capsys, status):
    from concurrent.futures import ThreadPoolExecutor
    import check_shared

    def measure(job):
        name = job[0]
        result = status if name == "extra" else "pass"
        size = 25 if name == "smaller" else 100
        return [(name, "default", "pass", 100, 10, "", ""),
                (name, "inline", result, size, 20, "", "")]

    programs = [replace(PROGRAM, name="smaller", scored=True),
                replace(PROGRAM, name="tie", scored=True),
                replace(PROGRAM, name="extra")]
    output = tmp_path / "comparison.csv"
    monkeypatch.setattr(check_shared, "load_programs", lambda checkout: programs)
    monkeypatch.setattr(check_shared, "measure", measure)
    monkeypatch.setattr(check_shared, "ProcessPoolExecutor", ThreadPoolExecutor)
    monkeypatch.setattr("sys.argv", ["check_shared.py", ".", "-o", str(output), "--controls", "inline"])
    assert check_shared.run() == (status != "pass")
    assert f"extra,inline,{status}" in output.read_text()
    summary = capsys.readouterr().out
    if status == "pass":
        assert "2 scored programs" in summary
        assert "inline bytes wins=1 losses=0 reduction=50.0000%" in summary
        assert "inline instructions wins=0 losses=2 reduction=-100.0000%" in summary
    else:
        assert "scored programs" not in summary
