"""Compile, assemble and execute every program in the uc80 inventory."""

import os
from pathlib import Path
import subprocess

import pytest

from ci.uc80_cases import bench_path, load_programs
from ci.uc80_checks import INSTRUCTION_LIMIT, failure, known_failures
from uc386 import main
from uc386.dos_emu import assemble_and_run, run

HERE = Path(__file__).resolve().parent
INCLUDE = Path(main.__file__).resolve().parent / "lib/include"
CHECKOUT = Path(os.environ.get("UC80_CHECKOUT", HERE.parent.parent / "uc80"))
PROGRAMS = load_programs(CHECKOUT)
KNOWN = known_failures(HERE / "uc80_known.csv", PROGRAMS)

with bench_path(CHECKOUT):
    import check_byte_extract
    import check_call_inputs
    import check_local_values
    import early
    import run as bench

    BYTE_EXAMPLES = list(check_byte_extract.examples())
    CONSOLE = list(check_local_values.programs())
    MANIFEST = bench.load_manifest()

CALLS = [p for p in PROGRAMS if p.name in check_call_inputs.NAMES]


def portable(program):
    if program.get("kind") == "size-only" or program.get("variant_time_only"):
        return False
    # Use the local tier 1 programs. The external timing suites include
    # 16-bit workloads and long runs for Z80 speed comparisons.
    if program["tier"] == 1:
        return not any("repo" in file for file in program["files"])
    return program["tier"] in (0, 2, 3)


BENCHMARKS = [p for p in MANIFEST["program"] if portable(p)]


def test_application_inventory():
    assert len(CALLS) == len(check_call_inputs.NAMES) >= 38
    assert {"sqlite", "sdefl", "utf8"} <= {case[0] for case in BYTE_EXAMPLES}
    assert len(CONSOLE) >= 18
    names = [name for _, _, inputs in CONSOLE for name in inputs]
    assert len(set(names)) == len(names) >= 39
    assert len({p["name"] for p in BENCHMARKS}) == len(BENCHMARKS)
    for tier, minimum in enumerate((1, 5, 18, 25)):
        assert sum(p["tier"] == tier for p in BENCHMARKS) >= minimum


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


def check_inputs(work, sources, inputs, expected, *, options=(), limit=INSTRUCTION_LIMIT,
                 normalize=None):
    """Build one DOS image and start a fresh emulator for each input."""
    asm = work / "app.asm"
    args = ["-I", str(work), "-I", str(INCLUDE), *options, *map(str, sources)]
    assert main.main([*args, "-o", str(asm)]) == 0
    assert inputs and inputs.keys() == expected.keys()
    image = None
    for name, stdin in inputs.items():
        kwargs = dict(stdin_bytes=stdin.encode(), timeout_seconds=480, instruction_limit=limit)
        if image is None:
            result = assemble_and_run(asm, bundle_libc=False, keep_intermediate=True, **kwargs)
            image = asm.with_suffix(".bin")
        else:
            result = run(image, **kwargs)
        assert not result.error, (name, result.error)
        assert not result.timed_out, (name, result.instructions_executed)
        assert result.exit_code == 0, (name, result.exit_code)
        output = result.stdout.replace("\r\n", "\n")
        if normalize:
            assert normalize(output) == normalize(expected[name]), name
        else:
            assert output == expected[name], name


@pytest.mark.parametrize("program", CALLS, ids=lambda p: p.name)
def test_call_inputs(program, tmp_path):
    """Change a fixed input, then select either input at run time."""
    src = tmp_path / "call.c"
    number = check_call_inputs.NAMES[program.name]
    src.write_text(check_call_inputs.change(program.source, number, False))
    second = early.host(src)
    assert second != program.expected
    for options in ((), ("--test-pass", "call-eval")):
        check_inputs(tmp_path, [src], {"fixed": ""}, {"fixed": second}, options=options)
    src.write_text(check_call_inputs.change(program.source, number, True))
    expected = {"A": program.expected, "B": second}
    for key, want in expected.items():
        assert early.host(src, stdin=key) == want
    for options in ((), ("--test-pass", "call-eval")):
        check_inputs(tmp_path, [src], {"A": "A", "B": "B"}, expected, options=options)


@pytest.mark.parametrize("case", CONSOLE, ids=lambda c: next(iter(c[2])).split(",")[0])
def test_console(case, tmp_path):
    files, sources, inputs = case
    # The host builds in C99 mode. glibc needs POSIX.1-2008 for strdup.
    # Remove the feature macro after uc80 prepares the DOS sources.
    posix = "#define _POSIX_C_SOURCE 200809L\n"
    host_files = {path: posix + files[path] for path in sources if "strdup(" in files[path]}
    try:
        expected = check_local_values.prepare(tmp_path, files | host_files, sources, inputs)
    except subprocess.CalledProcessError as exc:
        pytest.fail(f"{exc}\n{exc.stderr}")
    for path in host_files:
        source = tmp_path / path
        source.write_text(source.read_text().removeprefix(posix))
    check_inputs(tmp_path, [tmp_path / path for path in sources], inputs, expected)


@pytest.mark.parametrize("program", BENCHMARKS, ids=lambda p: p["name"])
def test_manifest(program, tmp_path):
    name = program["name"]
    sources = bench.prepare_sources(program, MANIFEST["repo"], tmp_path)
    defines = ["-D" + s for s in bench.build_defines(program, "check")]
    # Two scripts execute more than 50 million instructions on the 386.
    check_inputs(tmp_path, sources, {name: bench.get_stdin(program)},
                 {name: bench.golden_path(program).read_text()},
                 options=["-I", str(bench.BENCH), *defines],
                 limit=100_000_000, normalize=bench.normalize)


@pytest.mark.parametrize("case", BYTE_EXAMPLES, ids=lambda case: case[0])
def test_byte_extraction(case, tmp_path):
    """Use the uc80 byte examples with 32-bit arithmetic on both hosts."""
    name, declarations, function, call = case
    src = tmp_path / f"{name}.c"
    src.write_text(f"""#include <stdint.h>
#include <stdio.h>
{declarations}
{function}
int main(void) {{
    uint32_t value = 0x76543210UL + (unsigned)getchar();
    for (unsigned i = 0; i < 64; ++i) {{
        unsigned char buf[4], *end;
        {call}
        for (unsigned char *p = buf; p != end; ++p) {{
            putchar('A' + *p / 16);
            putchar('A' + *p % 16);
        }}
        value += 0x9e3779b9UL;
    }}
    putchar(10);
    return 0;
}}
""")
    inputs = {key: key for key in ("0", "A", "z")}
    expected = {key: early.host(src, stdin=key) for key in inputs}
    assert len(set(expected.values())) == len(inputs)
    check_inputs(tmp_path, [src], inputs, expected)
