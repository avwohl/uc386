# The 386 code generator

[The driver](../src/uc386/main.py) uses the uc_core preprocessor, parser
and AST optimizer. The parser uses uplox and the C grammar from uc_core.
For multiple source files, the driver gives file-local symbols and
typedefs distinct names before the driver combines the syntax trees.

[The code generator](../src/uc386/codegen.py) emits one NASM file.
[The optimizer](https://github.com/avwohl/upeep386) processes the user
assembly first. The driver removes dead code, adds the DOS runtime,
then optimizes the combined assembly and removes dead code again.

## Flat memory and types

The target uses 32-bit `int`, `long` and pointers. A `long long` has
64 bits. The x87 handles floating-point operations. Both `double` and
`long double` use eight bytes in memory.

The frontend uses `WATCOM_FLAT32` to fold `sizeof`. The backend uses
`CodeGenerator._BASIC_SIZES` to allocate storage. Keep the checks for
`--int`, `--long`, `--long-long` and `--ptr` in the driver. A mismatch
can make a copy overwrite an adjacent object. A change to a type width
also requires a review of arithmetic, conversions and predicates such
as `_is_long_long`.

- `_FuncCtx` tracks names, types and slots by scope. The frame allocation
  pass rounds ordinary local slots up to a multiple of four bytes.
  `_ebp_addr` uses negative displacements for locals and positive displacements for parameters.
- `_load_to_eax` extends a byte or word with `movsx` or `movzx` according
  to signedness. `_store_from_eax` writes only the required bytes.
- `_type_of` and `_size_of` supply the types and strides for pointer
  arithmetic. `_add_sub` scales the integer operand for either order of
  addition. Pointer subtraction gives a difference in elements.
- `_index_address` computes the address for loads, stores and `&arr[i]`.
  An inner array decays to an address. A variable-length row needs its
  stride at run time.
- `_resolved_var_type` infers omitted array lengths from initializers.
  `_array_init` handles element widths and zeroes the rest of the array.
- The generator looks up local names first. Initialized globals and
  string literals go into `.data`. Uninitialized globals go into `.bss`.
- A function has separate stacks for `break` and `continue`. A `switch`
  inside a loop changes only the target of `break`. The generator collects
  labels before the first forward `goto`.
- Each block-scope static declaration gets a separate label. The generator
  saves the visible static names at that declaration. It uses those names
  later to emit addresses, array offsets and `sizeof` values in `.data`.

## Integer constants

The driver uses uc_core to select the type of each literal before the
optimizer runs. A decimal literal without a `U` suffix must fit a signed
type. For example, write `18446744073709551615ULL` for the largest
`unsigned long long`. An out-of-range literal is an error even in `sizeof`.

The driver warns if an implicit conversion of a literal changes its value.
For example, `unsigned short n = 70000;` stores 4464 on the 386. The warning
shows the source line, destination width and both values. Use
`-Werror=constant-conversion` to stop before assembly output. Use an
explicit cast when you intend the conversion.

The check covers literals with optional unary signs in initializers,
assignments, fixed function arguments and returns. It checks array elements
and fields when their types are known. It does not evaluate arbitrary
expressions or infer a destination for variadic arguments.

## C23 and DOS headers

- `<stddef.h>` defines `nullptr_t`. It has the size and alignment of
  `void *` and a distinct type in `_Generic`.
- `<stdbit.h>` supplies the C23 bit operations for the five standard
  unsigned integer types. The generic macros evaluate their argument once.
- `wchar_t` is an unsigned 16-bit value. `wint_t` and `sig_atomic_t` are
  signed 32-bit values. The fast integer types for 8, 16 and 32 bits use
  the 32-bit register width.
- The C locale compares unsigned bytes. `strxfrm` returns the full length
  without the terminator. The calendar uses English names. DOS supplies
  no time zone, so `strftime` emits no text for `%z` and `%Z`. An unsupported
  conversion or insufficient buffer space returns zero.
- `raise` calls the handler synchronously. It restores `SIG_DFL` before
  the call. A handler can install itself again. `SIG_IGN` leaves the
  signal ignored.

## Calls and returns

The default calling convention is cdecl. The caller pushes arguments
from right to left and removes the arguments after the call.
The first argument starts at `[ebp + 8]` in a function with a frame.
The compiler rounds structure arguments up to a multiple of four bytes.
For a structure return, the caller supplies a hidden first argument
(`__retptr__`). The callee writes the result through that pointer and
returns the pointer in EAX.

`va_start(ap)` uses the first slot after the fixed arguments. This accounts
for the hidden return pointer and the padded size of each parameter.
The two-argument form uses the same slot and ignores the second expression.

A direct call uses `call _name`. For an indirect call, the compiler
evaluates the function pointer after the arguments. The expressions
`(*fp)()` and `fp()` call the same function. A 32-bit integer result
uses EAX. A 64-bit integer result uses EDX:EAX.

Pass arguments to assembly helpers on the stack. The optimizer can
remove a load into a caller-saved register before a call.
See `__stdio_flag_ptr` and `__set_errno_dos` in the
[DOS library](../src/uc386/lib/i386_dos_libc.asm).
A store can still need EAX for its address even when EAX is dead
after the store. [The address checks](../src/uc386/_peephole.py)
apply to both assembly passes.

For a constant array index, the optimizer adds the scaled index to the
displacement and keeps the low 32 bits. It writes the result as a signed
offset for NASM. For example, a load of `p[-3]` with four-byte elements
uses `[eax - 12]` when EAX holds `p`. The same rule applies to a push.

## Startup and console output

The entry stub saves the arguments before FPU and BSS initialization.
The stub calls `_main` and exits through `INT 21h`, function `4Ch`.
AL holds the exit status. A return from `main` bypasses `exit()`.

The DOS library buffers console output by line. The startup stub has
a placeholder, `_FLUSH_HOOK`. After the compiler processes all calls,
`generate()` uses `_uses_buffered_stdio()` to decide whether to emit
a flush. The flush preserves EAX. Programs without buffered output
can omit the buffer code.

When a new library function uses buffered console output, add the
function to `_BUFFERED_STDIO_SYMS`. Test a final line without a newline
and a nonzero return from `main`.
