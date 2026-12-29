# uc386 FOSS add-ons

Extract the archive and change to `uc386-foss/`. It contains the
sources, emulator tests and successfully built flat i386 images.
Look in `exe/` for any DOS/32A executables included with the build.
Run those directly under DOS. For example, use `exe\echo.exe hi` if
`echo.exe` is present.

## Run the emulator tests

Use Python 3.11 or later on the host. The `.bin` files need a flat
image loader such as `uc386.dos_emu`.

```sh
python -m pip install uc386 unicorn
python test_addons.py
python test_addons.py --name wc -v
```

The runner reads `src/<name>/manifest.toml` for each utility and test
program. It supplies arguments, input and virtual files, then checks
the exit status and any expected output. Missing images are skipped.
If `awk.bin` is present, the runner also checks that BWK awk prints
`6` for `BEGIN { print 2*3 }`, even when you select one manifest.

To run one image in Python, pass a path object to the emulator.

```python
from pathlib import Path
from uc386.dos_emu import run

result = run(Path("echo.bin"), argv=["echo", "hi"])
print(result.stdout, result.exit_code)
```

## Rebuild from source

Use the [uc386 checkout](https://github.com/avwohl/uc386) for the
build harness and compiler headers. Select the revision that matches
the archive. For local changes, copy the corresponding source files
from `src/<name>/` into `addons/gnu/<name>/` in your working copy.
Install NASM and run these commands from the checkout.

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install pytest unicorn upyle -e .
python -m addons.harness.build gnu all
python -m addons.harness.exe addons/gnu/echo/main.c -o echo.exe
```

For BWK awk, use a Unix shell, Bison and a host C compiler.
If `src/awk-bwk/upstream/` is present, copy it into
`addons/gnu/awk-bwk/` before building to use those sources.
Otherwise run `addons/gnu/awk-bwk/fetch.sh` first.

```sh
addons/gnu/awk-bwk/build.sh
python -m pytest addons/gnu/awk-bwk/test_awk_smoke.py -q
```

## Programs

The 17 manifest programs are listed below. The packager adds
`awk.bin` separately when the BWK port has been built.

| Addon       | Source         | Notes                                         |
|-------------|----------------|-----------------------------------------------|
| true        | in-tree        | exit 0                                        |
| false       | in-tree        | exit 1                                        |
| yes         | in-tree        | "y\n" × 1000 (capped — no SIGPIPE on dos_emu) |
| echo        | in-tree        | argv joining + `-n`                           |
| cat         | in-tree        | argv files + stdin (`-`)                      |
| wc          | in-tree        | -lwc over stdin                               |
| head        | in-tree        | -n N                                          |
| tail        | in-tree        | -n N                                          |
| basename    | in-tree        | strip dir + suffix                            |
| dirname     | in-tree        | strip last path component                     |
| factor      | in-tree        | trial-division prime factorisation            |
| argv_probe  | in-tree        | smoke for argc/argv delivery                  |
| open_test   | in-tree        | smoke for fopen/fread                         |
| strtol_test | in-tree        | smoke for strtol parsing                      |
| sbase-cat   | sbase upstream | via `_sbase_shim/util.c`                      |
| sbase-head  | sbase upstream | via `_sbase_shim/util.c`                      |
| sbase-tee   | sbase upstream | via `_sbase_shim/util.c`                      |
| awk         | one-true-awk   | BWK awk (optional image)                      |

## Licenses

- In-tree programs use GPL-3.0-or-later. See `LICENSE`.
- For the three sbase ports, see `SBASE-LICENSE` and `src/_sbase_shim/`.
- For BWK awk, see `AWK-LICENSE` and `src/awk-bwk/upstream/` when
  included. `src/gawk/NOTES.md` describes the separate GNU awk work.
