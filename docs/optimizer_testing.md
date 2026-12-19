# Compiler tests with the uc80 programs

The [Tests workflow](../.github/workflows/pytest.yml) runs the full inventory
on pushes and pull requests to `main`. One Linux job runs it once per change.
The usual Python and operating system matrix also runs the unit and addon tests.

## Run the program tests

1. Install NASM. Use the Python environment for uc386.
2. Check out [uc80](https://github.com/avwohl/uc80) next to uc386.
   Set `UC80_CHECKOUT` if you use a different directory.
3. Run these commands from the uc386 directory.

```sh
python3 -m pip install pytest unicorn -e .
python3 -m pytest ci/test_checks.py ci/uc80_programs.py -q -rx --tb=short --junitxml=uc80-results.xml
```

The first run downloads source archives and four loop examples.
The uc80 scripts verify the downloads and cache them under `bench/_work`.
The compiler receives only the source files. The DOS emulator supplies
the standard input at run time.
The tests use the normal uc386 command line, NASM and Unicorn.

[The loader](../ci/uc80_cases.py) reads every entry from `corpus.verified()`.
It checks the names against the reference inventory. It also checks the
extra loop examples. The current inventory has 139 early Unix programs,
362 other programs, 500 additional programs and four loop examples.
It includes `exp`, which uc80 excludes from the speed and size comparisons.
New entries in the uc80 inventory join the next run automatically.

## Read the results

Each program must exit with status 0 and produce the reference output.
The comparison converts DOS line endings to LF. The CI artifact
`uc386-uc80-results` contains the JUnit XML results.

With uc386 0.3.1 and upeep386 0.2.2, 813 of the 1,005 programs passed.
The [list of known failures](../ci/uc80_known.csv) has 192 entries.
The optimizer now preserves the return value after an indirect store.
This change corrects `gsl-ran3` and `lc-952`. The reference outputs
did not change.

| Failure | Programs |
|---|---:|
| Unresolved external references | 138 |
| Duplicate startup label | 9 |
| Missing integer constant macro | 4 |
| Different output or exit status | 36 |
| Emulator errors | 3 |
| Instruction limit | 2 |
| **Total** | **192** |

A known failure still runs. Pytest reports `XFAIL` only if the source,
input, reference output and failure match. For errors, the check compares the external symbols, assembler
diagnostic or emulator error. For output differences, it compares the exit
status and the SHA-256 of the complete output.

The emulator stops after 50 million instructions. If the time limit
expires first, the job always fails.

A new failure, a changed failure or a missing test fails CI. If a program
now passes, check the result and remove its row from the CSV. Keep the
uc80 reference output unchanged.

## Measure an optional pass

These controls are for compiler development. The regular job uses the
default compiler. It does not enable the experimental passes.

| Control | Purpose |
|---|---|
| `--no-ast-optimize` | Check the result without AST optimization. |
| `--no-peephole` | Isolate local instruction changes. |
| `--no-asm-dce` | Keep unused assembly for comparison. |
| `--test-pass NAME` | Add one optional pass to the normal AST optimizer. |

Run [check_shared.py](../check_shared.py) for paired measurements.
Omit `--controls` to test each optional pass separately.

```sh
python3 check_shared.py ../uc80 -o comparison.csv --controls call-eval licm
```

The script first runs the default build of each program. For each correct
result it tests each selected pass on a fresh copy of the same AST.
It can reuse a run when the assembly is identical. It reports all errors,
including known failures, and returns a nonzero status if any program fails.

Image bytes measure size. The emulator counts executed instructions.
These counts cannot establish a speed gain in 386 clock cycles.

## Results of the first comparison

We measured the optional passes with uc386 `520773f`, uc_core `182478b`
and the uc80 programs from `b78b90e`. These measurements preceded the
return value fix in upeep386 0.2.2.

All 12 optional passes preserved the expected results for the 811 programs
that passed with the default settings. The table uses the 807 corpus programs
in that group. Each pair uses the same source, input and compiler settings
except for the pass in the first column. A positive number means a reduction
in the geometric mean. A negative number means an increase.

| Pass | Smaller images | Larger images | Bytes saved | Instructions saved |
|---|---:|---:|---:|---:|
| `address-reuse` | 26 | 2 | 0.0241% | 0.0178% |
| `call-eval` | 38 | 0 | 1.1839% | 2.2791% |
| `dead-functions` | 13 | 0 | 0.0102% | 0.0010% |
| `dead-store` | 27 | 0 | 0.0627% | 0.0147% |
| `empty-call` | 0 | 0 | 0% | 0% |
| `inline` | 3 | 2 | −0.0035% | 0.0074% |
| `known-args` | 23 | 0 | 0.0141% | 0.0607% |
| `licm` | 2 | 4 | −0.0015% | 0.0759% |
| `loop-eval` | 0 | 0 | 0% | 0% |
| `loop-ir` | 0 | 0 | 0% | 0% |
| `ptr-const` | 0 | 0 | 0% | 0% |
| `range-div` | 0 | 0 | 0% | 0% |

The first address reuse test gave 22 incorrect results. The pass missed
writes to an index when the parser stored the operator in a token.
The pass now reads operators from tokens and strings. The table gives
the results after that correction.

The four additional runs below test `loop-ir` outside the corpus.
The target uses a sequence of shifts and arithmetic instructions.
The sensor example kept the original code.

| Example | Bytes off | Bytes on | Instructions off | Instructions on |
|---|---:|---:|---:|---:|
| Sensor | 1,736 | 1,736 | 65,404 | 65,404 |
| Flight controller | 1,732 | 1,704 | 35,603 | 24,595 |
| Crash report | 1,661 | 1,657 | 24,663 | 14,487 |
| Bootloader | 1,704 | 1,676 | 18,492 | 12,276 |

Only direct call evaluation saved 1% in image size on this subset.
The 194 failures in that run prevented a complete comparison. All 12 optional passes
remain off by default. The common optimizer still runs in the default build.

## Additional local tests

The uc80 program job uses the default uc386 settings. It does not need
the optional addon binaries. We built the addons separately.

- The AWK build used the DOS time implementation from
  `freedos_micro_python`. A temporary header disabled `SA_SIGINFO` because
  the DOS headers lack `siginfo_t`.
- For DOOM, we gave each local `anim_t` type a separate name.
  A temporary header kept the Boolean macros out of the enum.
  The emulator supplies `HOME` in the guest environment.
- With upeep386 0.2.1, we stopped the MicroPython build after 70 minutes
  in the compiler. With upeep386 0.2.2, the full build took 9 minutes
  49 seconds. All 164 FreeDOS MicroPython tests passed with the default
  settings and with `--no-peephole`. See the [build results](../CHANGELOG.md#031--2026-12-19).
