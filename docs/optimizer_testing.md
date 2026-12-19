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

All 1,005 programs passed with uc386 0.4.0. The
[list of known failures](../ci/uc80_known.csv) now contains only the
column names. The test sources, inputs and reference outputs did not
change. The corrections apply to the compiler and DOS library.

In uc386 0.3.1, 813 programs passed. The table shows the 192 failures
in that release.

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

## Check which output routines the linker includes

Run this comparison to measure the effect of the floating-point formatter.

```sh
python3 check_shared.py ../uc80 -o output.csv --controls full-printf
```

The default build can omit the floating-point formatter. All calls to
`printf` and `fprintf` must be direct and have no floating-point arguments.
The compiler checks the argument types. The linker checks the references
in the assembly. An indirect reference, a variable argument list passed to
`vprintf` or `vfprintf`, or missing type data keeps the full formatter.
The linker does not examine format strings or test inputs.

The `full-printf` control keeps the formatter for all calls to these
functions. Both builds use the same integer output routines.
One example prints its argument count. It takes 1,520 bytes by
default and 4,036 bytes with the full formatter.

### Results for the DOS linker

This general size optimization passed the 1% rule. We compared both
settings with uc80 `2642add`, uc_core 0.6.0 and upeep386 0.2.2.
All 1,005 programs gave the correct results with both settings.
The 1,000 scored programs omit V7 `exp` and the four extra loop tests.

| Programs | Smaller images | Larger images | Reduction in bytes | Increase in instructions |
|---|---:|---:|---:|---:|
| All 1,005 | 525 | 0 | 31.3278% | 0.0062% |
| Scored 1,000 | 520 | 0 | 31.1615% | 0.0059% |

The percentages use geometric means. The baseline is this version with
the **full formatter**. The percentages do not compare releases.
The example that prints its argument count took 1,516 bytes in 0.3.1.

Twelve programs executed more instructions. In `asin`, the omission of
the formatter made `atan` the last function in the code section.
The assembler optimizer kept the stack frame for that function.
Its 15 calls took 45 more instructions in total.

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

## Test the ports

The Linux job for the latest Python and the release job both run
[ci/build_ports.sh](../ci/build_ports.sh). To repeat this test locally,
install Bison, NASM, a host C compiler and the test dependencies.
Run `ci/build_ports.sh` in the uc386 directory.

- BWK awk builds with the standard DOS headers. The five tests passed
  with parsers from Bison 2.3 and 3.8.2.
- Doom builds from 58 source files. Each file can declare its own
  `anim_t`. The startup test checks initialization through the WAD loader.
  The emulator supplies `HOME`. The test has no WAD and stops before play.

The release job checks that each archive contains its binary. It then
runs the tests from the extracted archives. The optional DOS/32A build
of `doom.exe` is separate from the required `doom.bin` test.

## FreeDOS MicroPython

The port has its own repository. We used FreeDOS MicroPython 0.2.4
and the local uc386 wheel to compile 242 source files.
The image took 617,904 bytes. All 164 port tests and all 584 uc386
unit and addon tests passed with this image.

An earlier build passed the startup test but failed four port tests.
The compiler rounded a product of two `long double` values to
four bytes. The DOS target uses eight bytes for this type.
The new regression test checks the size and arithmetic result with
both optimizers on and off.

The 0.3.1 image took 611,824 bytes. The new image uses 6,080 more bytes.
See the [0.3.1 results](../CHANGELOG.md#031--2026-12-19).
