# Compiler tests with the uc80 programs

The [Tests workflow](../.github/workflows/pytest.yml) runs the full inventory
in one Linux job on pushes and pull requests to `main`.
The usual Python and operating system matrix also runs the unit and addon tests.

## Run the program tests

1. Install NASM and a C compiler with a `cc` command. Use the uc386 Python environment.
2. Check out [uc80](https://github.com/avwohl/uc80) next to uc386.
   Set `UC80_CHECKOUT` if you use a different directory.
3. Run these commands from the uc386 directory.

```sh
python3 -m pip install pytest unicorn -e .
python3 -m pytest ci/test_checks.py ci/uc80_programs.py -q -rx --tb=short --junitxml=uc80-results.xml
```

The first run downloads source archives and individual source files.
The uc80 scripts verify the downloads. The scripts store files in
`bench/_work` and `bench/_cache` in the uc80 checkout.
The tests use the uc386 driver, NASM and the DOS emulator in Unicorn.
The DOS compiler receives no runtime input.

[The loader](../ci/uc80_cases.py) checks each program name against the
uc80 inventory. The 1,057 cases for the paired comparison include the
following groups.

- 139 early Unix programs and 862 other programs from `corpus.verified()`.
  V7 `exp` must pass. The other 1,000 programs determine the scores.
- Four loop applications, nine forms of the ModbusMaster loop and one
  loop with volatile input.
- 38 direct calls with fixed, changed, volatile or runtime inputs.
- Four unmodified programs and their reference outputs from c-testsuite.

Run [the application tests](../ci/uc80_programs.py) in the same job.

- Change one fixed input in each of 38 programs. Build a version
  with runtime input. Run the same binary with inputs A and B.
  Compare all 114 results with native C results. Repeat with `--test-pass call-eval`.
- Run 18 console applications with 39 inputs. Some applications combine
  several C source files.
- Check byte extraction in SQLite, sdefl and utf8.h. Run each binary
  with three input bytes and compare the output with native C.
- Run 49 entries from the uc80 manifest with the original check options
  and reference outputs. Include the startup test, five local tier 1
  programs, 18 tier 2 benchmarks and 25 tier 3 scripts.
  Omit size-only entries, timing variants and external tier 1 suites.
  Some external suites assume 16-bit integers or use long Z80 timing runs.

## Read the results

Each program must exit with status 0 and produce the reference output.
The comparison converts DOS line endings to LF. The manifest tests also
use the uc80 rules for tabs, trailing spaces and final blank lines.
The CI artifact `uc386-uc80-results` contains the JUnit XML results.

All 1,268 input checks passed with uc80 `8314eac`. The total counts
each input once. Several pytest tests run more than one input.
The extra run with `call-eval` also passed all 114 checks.

All 1,005 programs in the previous inventory passed with uc386 0.4.0. The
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

The emulator stops after 50 million instructions for most tests.
The scripts for `mille` and `umchess` need more instructions.
The manifest tests allow 100 million instructions.
A timeout after 480 seconds always fails the test.

A new failure, a changed failure or a missing test fails CI. If a program
now passes, check the result and remove its row from the CSV. Keep the
uc80 reference output unchanged.

## Measure an optional pass

Use the following controls for compiler development. CI uses the default
settings and repeats the 38 input checks with `call-eval`.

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

The CSV contains all 1,057 cases. After a successful run, the script
reports the 1,000 scored pairs for each pass.
The application tests do not affect the scores.

A win means fewer bytes or instructions. A loss means more.
The geometric mean includes ties.
A positive percentage gives the reduction from the default build.

The size measurement uses the flat DOS image. The emulator counts
executed instructions. An instruction count does not establish a speed
gain in 386 clock cycles.

## Results for the full 386 comparison

We used uc80 `8314eac`, uc_core 0.6.1, uplox 3.3.2 and upeep386 0.2.2
with the [386 address checks](../src/uc386/_peephole.py).
All 1,057 cases gave the expected results with the default settings
and with each of the 12 optional passes.

Keep all 12 passes off by default. No pass reduced the geometric mean
of image size by 1%. The 386 can use scaled addresses and 32-bit
registers. Z80 register costs and cycle counts do not apply.

- `call-eval` reduced both size and instruction count in 39 of 1,000
  programs. No program lost on either measure. The reductions across
  all 1,000 programs were 0.9808% in bytes and 1.8681% in instructions.
- `dead-store` reduced image size in 45 programs. One image grew by
  four bytes. The mean reduction was 0.0631%.
- `address-reuse` reduced image size in 34 programs. Two images grew
  by four and twelve bytes. The mean reduction was 0.0205%.
  Six programs executed more instructions, including 17,265 more in `lc-52`.
- `known-args` reduced image size in 20 programs and `dead-functions`
  in 13. No images grew. The mean reductions were 0.0103% and 0.0083%.
- `inline` and `licm` increased mean image size by 0.0033% and 0.0013%.
  The inline pass added 152 bytes to `ex-atbash-cipher` and 60 to `tcl-demo`.
- `empty-call`, `loop-eval`, `loop-ir`, `ptr-const` and `range-div`
  changed neither measure on the scored programs.

The extra cases show where a pass can help. With `call-eval`, 13 of
20 examples with fixed or changed constants had smaller images.
All ten volatile and eight runtime cases kept identical binaries.
With `loop-ir`, 11 of 13 loop examples had smaller images and executed
fewer instructions. The sensor and `while` examples had no change.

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
