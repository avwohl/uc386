# uc386 project instructions

uc386 compiles C23 for the Intel 386 under a flat 32-bit DOS extender.
Use Python for the driver and code generator. Use NASM Intel syntax for
assembly. Keep strict C23 as the default. Use `--kr` for legacy sources.

## Project rules

- Read [the design](docs/design.md) and [the code generator notes](docs/codegen.md)
  before you change the target or the runtime.
- Keep shared C semantics in [uc_core](https://github.com/avwohl/uc_core).
  Keep 386 instruction selection, costs and DOS behavior in uc386.
  The [uc80](https://github.com/avwohl/uc80) compiler targets the Z80 and CP/M.
- Use [the backlog](STANDARD_C_BACKLOG.md) for open issues.
  The [development log](docs/changes.md) ends on May 4, 2026.
- Use Simplified Technical English. Keep README.md within 150 lines.
  Put details in `docs/` and link to each topic from the README.
- Use compatible minimum versions when a dependency needs a lower bound.
  Test the current releases. Keep the Python minimum in CI and
  `pyproject.toml` consistent.

## Development environment

Use Python 3.11 or later, NASM, Bison and a host C compiler.
See [the installation guide](docs/INSTALL.md) for platform requirements.

```sh
python3 -m venv .venv
. .venv/bin/activate
python3 -m pip install --upgrade pytest unicorn upyle build -e .
```

For work on a dependency, install the local checkout in the same
environment. Select the paths that apply.

```sh
python3 -m pip install -e ../uplox -e ../uc_core -e ../upeep386 -e ../pyle -e .
```

Use the [pyle repository](https://github.com/avwohl/pyle) for the
`upyle` package. Never install the unrelated `pyle` package from PyPI.
Clone [upeep386](https://github.com/avwohl/upeep386) for work on
peephole optimization, assembly dead-code elimination or libc selection.
Do not restore old copies of dependencies from uc386 history.

## Verification

Check out uc80 next to uc386 or set `UC80_CHECKOUT` to the checkout path.
Run the [program tests](docs/optimizer_testing.md) and the project tests
before you finish. Build the ports before the addon tests.

```sh
ci/build_ports.sh
python3 -m pytest tests/ addons/ ci/test_checks.py -rs
python3 -m pytest ci/uc80_programs.py -q -rx --tb=short
python3 -m build
```

Set `FREEDOS_MP_BIN` to a built MicroPython image for the optional startup test.
For changes to upeep386, also run `python3 -m pytest ../upeep386/tests`.
For changes to the DOS executable, test the linker separately.

```sh
python3 -m uc386.main examples/hello.c -o /tmp/hello.asm
python3 -m addons.harness.exe addons/gnu/true/main.c -o /tmp/true.exe
```

Report skipped tests, output differences and regressions. Keep the original
sources, inputs and reference outputs. Keep downloads and generated files
in ignored directories.

## Optimization decisions

- Compare one change at a time with the same input, tools and other options.
  Use `check_shared.py` for the [paired tests](docs/optimizer_testing.md).
- Reject incorrect results and shortcuts that depend on a test program or its input.
  Check changed inputs and runtime input separately.
- Measure flat image bytes for code size. Compare DOS executables with the
  same extender. Report executed instructions separately from 386 cycles.
- Record wins, losses and the geometric mean on the full scored corpus.
  Keep extra checks separate. Inspect individual losses before you change a default.
- Use the 386 data widths, registers, scaled addresses and calling convention.
  Do not copy Z80 presets, register costs, cycle counts or CP/M library calls.

## Other conformance suites

The runners use `../external/c-testsuite` and `../external/llvm-test-suite`.
Use the full runs for pass counts. The default runs only compile the sources.

```sh
git clone https://github.com/c-testsuite/c-testsuite.git ../external/c-testsuite
git clone https://github.com/llvm/llvm-test-suite.git ../external/llvm-test-suite
python3 run_ctests.py --full
python3 run_gcc_torture.py --full --kr
```

Use `run_fujitsu.py` with `../external/compiler-test-suite`.
The SDCC runner is a placeholder.

## Releases

Before a release, publish any new dependencies first. Update
`pyproject.toml` and `CHANGELOG.md`. Check the wheel with dependencies
from PyPI. The [integration tests](.github/workflows/pytest.yml) use the
`main` branch of each dependency. The [package tests](.github/workflows/pypi-bounds.yml) use PyPI.

A version tag starts [release.yml](.github/workflows/release.yml).
The default GitHub token cannot start the next workflow from the release event.
After the release appears, start [publish.yml](.github/workflows/publish.yml)
with `gh workflow run publish.yml --ref "$tag"`. Verify the new version on
[PyPI](https://pypi.org/project/uc386/).
