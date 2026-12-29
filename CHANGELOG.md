# Changelog

Notable changes to uc386. Releases before 0.2.5 are described on the
[GitHub releases page](https://github.com/avwohl/uc386/releases).

## 0.5.0 — 2026-12-29

- Build a [FreeDOS add-on CD](docs/freedos.md) for uc386 and MicroPython.
  Include the FDIMPLES package lists and the compressed FDNPKG index.
- Resolve runtime callbacks defined by the program before assembly.
  This lets NASM assemble the MicroPython packet driver.
- Warn when an implicit conversion changes an integer literal. Use
  `-Werror=constant-conversion` to reject the conversion. Reject literals
  that exceed all permitted types before constant folding.
- Keep block-scope static objects separate. Use the declaration's scope
  for addresses, array rows and `sizeof` in static initializers.
- Use the selected `_Generic` expression's type and value. Support C23
  `va_start(ap)`, Boolean constants, `nullptr_t` and `<stdbit.h>`.
  Use the source function name and array size for `__func__`.
- Match the fast integer format macros and wide character types to DOS
  storage. Add C locale collation, calendar formatting and single-byte
  conversion checks. Correct `raise` for ignored and invalid signals.
- Declare the byte argument of `memset` and `memchr` as `int`. The runtime
  uses the low byte. Calls such as `memset(p, -1, n)` no longer warn.
- Require upeep386 0.2.3 or later for signed displacements in folded
  array indexes. This removes NASM overflow warnings in the AWK parser.
- Add [portable regression tests](tests/test_uc80_regressions.py) from
  [uc80](https://github.com/avwohl/uc80/tree/8314eac/tests).

## 0.4.1 — 2026-12-22

- Require uc_core 0.6.1 or later. Keep attribute names, brackets and DOS
  qualifiers inside C string literals.
- Preserve EAX when repeated stores use EAX as a base or index.
  The previous optimizer could overwrite the address in `mille`.
- Correct `pow` for a zero base and a fractional exponent. The error
  changed the result of `empire-trefonas`.
- Extend the [uc80 program tests](docs/optimizer_testing.md) to cover
  more loops, function calls, console programs and scripted applications.
  Report image size and instruction counts for the 386 separately.

## 0.4.0 — 2026-12-19

- Keep typedef names separate when the compiler combines C files.
  A typedef in another file could change the size of a value.
- Allow a C object or function named `start`. Add the integer constant
  macros to `stdint.h`. Keep Boolean macros in `stdbool.h`.
- Use the DOS date and time for `time`. The DOS clock has no time zone.
  The library uses the same calendar for `localtime` and `gmtime`.
  The signed 32-bit `time_t` range ends in 2038.
- Add formatted input for byte streams and strings. Keep one byte of
  input for `ungetc` on each stream. Add `strtok` and math functions.
- Correct 64-bit decimal output, field widths, precision and floating-point
  output. Omit the floating-point formatter when the compiler and linker
  can show that the program cannot use it.
- Correct mixed integer and floating-point conversions. Round x87
  arithmetic to the declared precision. Keep the full precision of
  `long double` in arithmetic expressions. Correct inverse trigonometric
  functions and powers with integer exponents.
- Preserve the sort and search state when the program calls a comparison
  function. Restore the stack after each sort.
- Require BWK awk and Doom builds in Linux CI and in release tests.
  Check both binaries in the extracted archives. The Doom test ends at
  the WAD loader.
- The FreeDOS MicroPython build passed all 164 port tests. The new
  image uses 6,080 more bytes than the 0.3.1 build.
- All 1,005 programs in the [uc80 test inventory](docs/optimizer_testing.md)
  passed. Remove the 192 resolved failures from the list. Keep the
  original inputs, reference outputs and instruction limit.

## 0.3.1 — 2026-12-19

- Require upeep386 0.2.2 or later. This version preserves return values
  after indirect stores and reduces the time to optimize large files.
- Keep the BSS above DOS memory in flat binaries. Only the memory
  address changes. The file needs no extra space.
- Keep DOS buffers outside the image, the program segment prefix and
  the packet driver. Report an error when the allocation cannot fit.
  These changes let the emulator run large programs with the peephole
  optimizer off.
- Remove `gsl-ran3` and `lc-952` from the list of known failures.
  Both programs pass with the return value fix in upeep386.
  Of the 1,005 programs, 813 passed. The other 192 failures did
  not change.

We built FreeDOS MicroPython 0.2.4 from 242 source files with these
changes and the fixes in upeep386. The optimized build took 9 minutes
49 seconds. All 164 port tests passed with each build.

| Peephole optimizer | Image size in bytes | Tests passed |
|---|---:|---:|
| On | 611,824 | 164 |
| Off | 1,025,528 | 164 |

## 0.3.0 — 2026-12-19

### Fixed

- Apply C integer conversions to signed and unsigned operands before
  the compiler folds expressions or selects instructions. This corrects
  comparisons of 64-bit variables and conditional expressions with different
  integer types.
- Preserve a constant offset in a static pointer to a string literal.
- Accept a string address in a static 32-bit integer after an explicit cast.
  This also works for adjacent string literals.
- Set the program segment prefix and the environment after large DOS images.
- Correct the DOS file search results for wildcards and file attributes.

### Tests

- Run the [uc80 programs](docs/optimizer_testing.md) with uc386 on pushes
  and pull requests to `main`. Compare each result with the uc80 reference.
- Use uc_core 0.6.0 or later for the shared AST optimizer. Test one
  additional pass at a time. Keep these passes off by default.

### Changed

- Remove the upper limit on the version of `uc_core`. Each week, the
  `pypi-bounds` workflow tests uc386 with dependencies from PyPI.
- CI uses Python `3.x` (the newest release) in place of 3.12 and 3.13, and
  the latest DJGPP release in place of v3.4.

## 0.2.6 — 2026-11-05

No change to uc386's own source since 0.2.5 (two README edits only). This
release raises the `uc_core` floor, so that a fresh `pip install uc386`
resolves uc_core 0.4.2 and its fixes rather than 0.4.1.

### Changed

- `uc_core` floor raised to `>=0.4.2` (the `<0.5` cap is unchanged). 0.4.2 is
  the 38 commits since 0.4.1, mostly preprocessor and parser fixes:
  `__VA_OPT__` and `#__VA_ARGS__`, a self-named macro and an alias call
  through an argument, the GNU comma paste, `__COUNTER__`, `_Pragma` and
  pragma lines in `-E` text, a macro parameter replaced only in identifier
  tokens; a label before `asm(...)`, a case or default label before a
  declaration or a statement word; a block use of a tag that declares the
  tag, a parameter that hides a file-scope enumerator; `volatile` kept for
  typedef, struct, union and enum types. The uc_core CHANGELOG has each one.

Measured on 2026-11-05: in a fresh Python 3.12 venv, `pip install .` took
uc_core 0.4.2, upeep386 0.2.1 and uplox 3.3.1 from PyPI, and the suite with
`unicorn` installed gave 498 passed, 1 skipped (the MicroPython test, which
needs a built `micropython.bin`) - the same as against uc_core 0.4.1.

Nothing here changes uc386's own command line, output format, or generated
code beyond what uc_core changes.

## 0.2.5 — 2026-08-20

No change to uc386's own source since 0.2.4. This release exists to raise the
dependency floors, so that a fresh `pip install uc386` resolves the sibling
versions that carry the fixes below rather than the older ones pip would
otherwise be free to choose.

### Changed

- `upeep386` floor raised to `>=0.2.1`. 0.2.1 fixes two peephole faults, both
  of which reached ordinary uc386 output and both of which were found by
  bisecting an addons harness whose failures disappeared under
  `--no-peephole`:

  The optimizer collapsed `fld tword [esi]` followed by `fmulp st1, st0`
  into `fmul tword [esi]`. `fld` has an m80fp form; no x87 arithmetic
  instruction does — FADD/FMUL/FSUB/FDIV take m32fp or m64fp only. The
  result was an unencodable instruction, and NASM rejected the whole file
  with "invalid operand sizes", so every build that pulled in the printf
  float path failed to assemble.

  Separately, a `call` was assumed to clobber eax/ecx/edx, which holds for
  cdecl but not for the bundled hand-written libc, whose hot helpers take
  arguments in registers. The argument setup was folded away as dead and the
  callee read whatever the register happened to hold, so printing a number
  faulted on a wild address. Deadness is now derived per callee from the asm
  being optimized instead of from a fixed allowlist.

- `uc_core` floor raised to `>=0.4.1` (the `<0.5` cap is unchanged). 0.4.1 is
  four preprocessor and frontend fixes: `__has_include` / `__has_include_next`
  now exist, stringification no longer drops backslashes, a function-like
  macro's opening `(` may sit on the next line, and the DOS qualifier eraser
  no longer eats a struct, union or enum tag that happens to be spelled
  `near`, `far` or `huge`.

- `uplox` floor raised to `>=3.3.0`, matching what `uc_core` 0.4.1 requires.

Nothing here changes uc386's own command line, output format, or generated
code beyond what those dependencies change.
