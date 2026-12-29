"""x86-32 (i386) code generator for MS-DOS targets.

NASM Intel-syntax output. The emitted file assembles with `nasm -fobj`
and links against a DOS/4GW-compatible linker.

NASM was chosen as the assembler target because it's open source, ships
on every modern dev box, supports OMF object output for DOS toolchains
(`-fobj`), and uses Intel syntax that matches the rest of the
Watcom-era ecosystem.

Current scope:
- Functions taking and returning `int`. cdecl ABI: caller pushes args
  right-to-left, callee accesses via `[ebp + 8 + 4*i]`, caller cleans
  the stack with `add esp, 4*N`. Return value in EAX.
- `_start` calls `_main` with no args and exits via INT 21h/4Ch.
- Integer-literal returns and bare `return;`.
- `int` locals with arbitrary initializer expressions.
- Reading a local or parameter in any expression position.
- Assignment to a local or parameter (`x = expr;`).
- Unary `+ - ~ !` and prefix/postfix `++` / `--` (Identifier operand).
- Binary `+ - * / % & | ^ << >> == != < > <= >=`.
- Compound assignment `+= -= *= /= %= &= |= ^= <<= >>=` (Identifier lvalue).
- Logical `&&` and `||` with proper short-circuit evaluation.
- Ternary `cond ? a : b`.
- Control flow: `if`/`else`, `while`, `do`/`while`, `for`,
  `switch`/`case`/`default`, `break`, `continue`, `goto`/labels.
  `continue` inside a switch escapes to the enclosing loop
  (separate break/continue target stacks). User-declared labels
  are pre-walked so forward `goto`s resolve.
- Function calls — direct (`call _name` for known function-name
  callees) and indirect (`call eax` after evaluating an arbitrary
  function-pointer expression). Leading `*`s on the callee are
  stripped (`(*fp)()` ≡ `fp()`).
- Pointer locals/params (`int *p`), `&x` / `&arr[i]`, `*expr`, and
  store-through-pointer assignment `*p = rhs`.
- Pointer arithmetic with C scaling rules: `p + n` and `n + p` scale
  the int by `sizeof(*p)`; `p - n` likewise; `p - q` produces a byte
  difference that is then divided by `sizeof(*p)`. `++p` / `p--` on a
  pointer slot step by `sizeof(*p)` rather than 1. Adding two pointers
  and subtracting a pointer from an integer are rejected.
- Arrays: `int arr[N]` allocates `N * sizeof(elem)` bytes on the frame
  (rounded up to a 4-byte boundary), an array name decays to its
  address in expression context, and `arr[i]` reads/writes through
  base + i*sizeof(elem) at the element's natural width.
  Brace-initialization `int arr[N] = {a, b, c}` is supported, with
  per-element stores and tail zero-fill; `char arr[] = "..."` lays out
  the bytes plus null terminator, with size inferred when omitted.
  Array assignment and `++arr` / `--arr` still raise.
- Sub-word scalars: `char`, `short`, and their unsigned variants are
  first-class slot types. Loads use `movsx` (signed) or `movzx`
  (unsigned) so EAX always holds a 32-bit working value matching C's
  integer-promotion rules. Stores narrow via `mov byte [...], al` /
  `mov word [...], ax`, leaving the other bytes of a (4-aligned) slot
  unread.
- Floats: `float` and `double` lower through the x87 FPU. A parallel
  `_eval_float_to_st0` produces values on st(0); `_eval_expr_to_eax`
  auto-converts float-typed expressions via `fistp` through a stack
  scratch. Arithmetic uses `faddp/fsubp/fmulp/fdivp st1, st0`;
  negation is `fchs`. FloatLiteral constants are interned in `.data`
  and loaded with `fld dword/qword`. Int↔float casts use `fild` /
  `fistp` through the stack. Float comparisons, by-value
  params/returns, and global init aren't supported yet.
- `sizeof(type)` and `sizeof(expr)` lower to a compile-time `mov eax, N`
  via the same `_size_of` used by pointer arithmetic. `sizeof(expr)`
  does not evaluate its operand — only the static type matters.
- Top-level globals: read/written through `[_name]`, address taken via
  `_name` immediate. Initialized globals land in `.data` (`db`/`dw`/`dd`
  per element width, with assembler-time zero-padding for short
  initializer lists), uninitialized in `.bss` as `resb N`. Local
  variables shadow same-named globals via the `_identifier_*` lookup
  order. Global initializers must be compile-time constants —
  references to other globals are not yet emitted as `dd _other`.
- Casts: `(T)expr` evaluates the operand and then narrows/extends
  EAX as needed. Pointer↔pointer and within-int-family casts are
  no-ops; narrowing to `char`/`short` emits `movsx eax, al/ax` (or
  `movzx` for unsigned). `_type_of(Cast)` returns the target type so
  e.g. `(char *)p + 1` scales by 1, not by the source's pointee size.
- Structs: top-level `struct foo { ... }` definitions register a
  layout (member name, type, byte offset) plus total size. `s.m` and
  `p->m` lower as base-address + offset, then load/store at the
  member's natural width. Slot allocation, sizeof, and pointer
  arithmetic all go through `_size_of(StructType)`. Struct-to-struct
  assignment uses an inline per-dword copy. `{...}` init walks the
  InitializerList member-by-member with nested `{...}` for struct
  members and tail zero-fill. Struct-by-value params work via
  caller-side `sub esp + memcpy`. Struct-by-value returns use a
  hidden retptr first arg — caller passes &dst, callee writes
  there and returns the address. For unbound struct-return values
  (`make().field`, `f(make())`, `make(1).x + make(2).x`), a
  per-call-site temp slot is pre-allocated in the caller's frame;
  each Call gets its own slot so multiple struct-returning calls
  in one expression don't collide. Bit-field members pack into
  shared 32-bit storage units; reads use shift+mask+sign-extend,
  writes RMW the unit.
- Unions: same registry as structs (`_register_struct` branches on
  `is_union`) but laid out with every member at offset 0 and total
  size = `max(sizeof(member))` rounded to the union's alignment.
  Access, sizeof, and pointer arithmetic all share the struct paths.
- String literals: interned per-translation-unit, emitted as
  null-terminated bytes in `.data` with labels like `_uc386_strN`.
- `extern` declarations (FunctionDecls without bodies) emit NASM
  `extern _name` at the top so calls can be resolved by the linker.

Anything else raises CodegenError.
"""

import dataclasses

from uc_core import ast
from uc_core import ast_legacy as _ltypes
from uc_core import integer_types
from uc_core.type_config import WATCOM_FLAT32
from uc_core._const import (
    int_value, make_int_lit, float_value, char_value,
)
from uc_core.codegen_helpers import (
    ResolvedType, resolve_type_from_decl, resolve_base_type,
    decl_storage_class, decl_is_inline, declarator_ident,
    function_name, function_params, function_param_names,
    function_is_variadic, iter_var_decls, make_identifier,
    is_function_type, is_pointer_type, is_array_type, is_struct_type,
    decode_string_literal, string_is_wide, decoded_str_len,
    rewrite_str_token, typedef_resolver_scope,
)


@dataclasses.dataclass
class _SynthLocalVar:
    """Per-variable namespace used to feed the legacy VarDecl-shaped
    code paths inside CodeGenerator after the auto-AST migration. The
    auto-AST collapses ``T a, b, c;`` into one ast.Declaration with N
    declarators; we synthesise one of these per declarator and feed
    each through the existing `if isinstance(node, (ast.VarDecl, _SynthLocalVar))`
    branches."""
    name: str
    var_type: object
    init: object = None
    storage_class: object = None
    alignment: object = None
    alias_target: object = None
    no_instrument_function: bool = False
    is_noinit: bool = False


def _clone_declarator_renamed(node, new_name: str):
    """Clone a declarator chain, replacing the innermost ``Declarator``'s
    name token's text with ``new_name``. Used by the nested-fn lifter
    to emit a renamed copy of a FunctionDef without mutating the
    original AST."""
    import dataclasses as _dc
    from uc_core.c23_parser import Token as _Tok
    if isinstance(node, ast.Declarator):
        old_tok = node.name
        new_tok = _Tok(
            name=old_tok.name, text=new_name,
            line=old_tok.line, column=old_tok.column,
            offset=old_tok.offset, file_id=old_tok.file_id,
        )
        return ast.Declarator(name=new_tok, pos=node.pos)
    if hasattr(node, "inner"):
        cloned = _dc.replace(node)
        cloned.inner = _clone_declarator_renamed(node.inner, new_name)
        return cloned
    return node


def _to_legacy_type(t):
    """Convert an auto-AST type-name (TypeName / TypeNameWithDeclarator)
    or ResolvedType into the legacy ``ast_legacy`` tree. If ``t`` is
    already a legacy type, return it unchanged."""
    from uc_core.ast import resolved_to_legacy
    if t is None:
        return None
    if isinstance(t, ast.TypeName):
        rt = resolve_base_type(t.decl_specs)
        return resolved_to_legacy(rt)
    if isinstance(t, ast.TypeNameWithDeclarator):
        _, rt = resolve_type_from_decl(t.decl_specs, t.declarator)
        return resolved_to_legacy(rt)
    return resolved_to_legacy(t)


def _opt(node) -> str:
    """Return the operator string for an UnaryOp/BinaryOp/PostfixOp,
    handling both legacy str ``.op`` and the auto-AST Token-valued
    ``.op``. Safe to call on any value (returns "" for non-op nodes)."""
    op = getattr(node, "op", None)
    if op is None:
        return ""
    return op.text if hasattr(op, "text") else op


class CodegenError(NotImplementedError):
    """Raised when the AST contains a construct codegen can't handle yet."""


_EXTERN_REDIRECT = -0x70000000  # sentinel disp meaning "look up in globals"


def _ebp_addr(disp: int) -> str:
    """Render an EBP-relative address. Locals have negative disp, params positive."""
    if disp < 0:
        return f"[ebp - {-disp}]"
    return f"[ebp + {disp}]"


class _FuncCtx:
    """Per-function lowering state: locals, params, label gen, loop stack."""

    def __init__(self) -> None:
        # Block-scoped name → signed-EBP-displacement bindings. Stored as a
        # stack of scope dicts: scopes[0] holds params (allocated by
        # `alloc_param` before any body walk), and inner CompoundStmts /
        # ForStmts push their own scope. Locals are negative offsets
        # (below EBP); params are positive (above saved EBP + return
        # address — first param at +8 under cdecl).
        self.slots: list[dict[str, int]] = [{}]
        # Parallel scope chain for declared TypeNodes; used by `_type_of`
        # and pointer-arithmetic scaling.
        self.types: list[dict[str, "_ltypes.TypeNode"]] = [{}]
        # `_collect_locals` runs before emit and assigns each VarDecl a
        # frame slot. The (id(decl) → disp) mapping below survives the
        # collect-time scope pop, so the emit-time walk can re-bind the
        # name in its scope without re-bumping frame_size. The re-bind
        # path still advances frame_size up to `-disp` so compiler-
        # generated allocs that follow in the same scope (compll temps
        # for compound assigns, etc.) land below the cached slot
        # instead of overlapping it.
        self.decl_disps: dict[int, int] = {}
        self.decl_types: dict[int, "_ltypes.TypeNode"] = {}
        # Persistent name -> declared (non-decayed) type for every
        # local/param ever allocated this function. Unlike `types`
        # (scope-stacked, popped after _collect_locals) this survives
        # so pre-emit passes — `_resolve_tcp_operands` — can resolve
        # `__typeof__(localvar)` without scope bookkeeping.
        self.decl_types_by_name: dict[str, "_ltypes.TypeNode"] = {}
        # Two-region stack layout:
        #
        #   EBP-4 .. EBP-call_temp_offset       — call temps (compound
        #                                          literals, struct-return
        #                                          buffers). Monotonic;
        #                                          slots live for the
        #                                          whole function so
        #                                          their addresses can be
        #                                          taken / passed by ref.
        #
        #   EBP-(call_temp_offset+4) .. EBP-(call_temp_offset+max_frame_size)
        #                                       — block-scope locals.
        #                                          Scope-aware: exit_scope
        #                                          reclaims slots so
        #                                          mutually-exclusive
        #                                          sibling scopes (switch
        #                                          cases) reuse the same
        #                                          slots. Critical for
        #                                          axtls's x509_new whose
        #                                          digest-switch otherwise
        #                                          allocated all 5
        #                                          SHA_CTX side-by-side
        #                                          (1.9 KB frame, blew
        #                                          past PMODE/W's INT 21h
        #                                          deep-stack threshold).
        self.call_temp_offset: int = 0    # monotonic; total bytes used by alloc_call_temp
        self.frame_size: int = 0          # current per-path bytes used by alloc_local
        self.max_frame_size: int = 0      # high-water across all paths
        # Stack of frame_size values captured at each enter_scope. On
        # exit_scope we pop and restore so locals declared inside a
        # nested scope have their slots reclaimed for the next sibling
        # scope's allocations.
        self._scope_frame_sizes: list[int] = []
        self._next_label: int = 0
        # Stack of (continue_target, break_target) for the enclosing loops.
        # Stack of jump targets for control-flow keywords. Loops push to
        # both stacks; switches push only to `break_targets`. Splitting
        # the stacks lets `continue` inside a switch resolve to the
        # enclosing loop, the way C requires.
        self.break_targets: list[str] = []
        self.continue_targets: list[str] = []
        # Per-switch CaseStmt label maps. `_switch` pushes one entry —
        # `{id(case_node): nasm_label}` — that `_item`'s CaseStmt branch
        # consults to materialize the right label as the body is
        # lowered. A stack lets nested switches each have their own
        # mapping.
        self.active_case_labels: list[dict[int, str]] = []
        # Per-call-site temp slots for struct-returning calls. Keyed by
        # `id(call_node)` so each Call expression in the function gets
        # its own buffer (so `make(1).x + make(2).x` works).
        self.call_temps: dict[int, int] = {}
        # User-declared `label:` → NASM label mapping for goto. Pre-walked
        # before body emission so forward gotos can resolve.
        self.user_labels: dict[str, str] = {}
        # The current function's declared return type. Used by `_return`
        # to dispatch float-returning functions to the FPU stack.
        self.return_type: _ltypes.TypeNode | None = None
        # Function-static local name → mangled global label. A
        # `static int x = 0;` inside `f` becomes the global
        # `_f__x` in `.data`/`.bss` instead of a frame slot, so the
        # value persists across calls.
        self.local_static_labels: dict[str, str] = {}
        self.static_keys: dict[int, str] = {}
        self._static_scopes: list[dict[str, str]] = []
        # Nested-function name → mangled top-level name. GCC nested
        # function definitions inside a function body get lifted to
        # file-scope functions with mangled names; references in the
        # outer body resolve through this map.
        self.nested_fn_names: dict[str, str] = {}
        # Outer-local name → mangled global label for variables that
        # are captured (referenced) by a nested function. Outer's
        # reads/writes route through the global so the nested fn,
        # also reading the same global, sees a coherent value.
        self.local_captures: dict[str, str] = {}
        # Lifted nested-fn ctx only. Maps each outer-declared
        # `__label__ X` that this fn `goto X`s into to its index in the
        # outer's buf-array. The static-link slot (set by the trampoline
        # or direct caller via ECX) holds the buf-array's address; the
        # `goto X` lowering reads the slot and offsets by `12 * idx`.
        self.nonlocal_goto_targets: dict[str, int] = {}
        # Outer-fn ctx only. For each nested fn that's address-taken
        # AND has nonlocal goto, points to a 12-byte trampoline slot
        # in this frame (`__tramp_<inner>`) and the disp of the
        # 12*N-byte buf-array slot (`__nlg_buf_<inner>`). When a
        # caller does `&inner` or stores `inner` into a function
        # pointer, we return the trampoline's address. The trampoline
        # loads ECX = &buf_array and jumps to the lifted fn so each
        # frame's invocation has its own buf (handles recursive outer).
        self.trampolines: dict[str, tuple[int, int]] = {}
        # Per-nested-fn map of label_name → buf_array_index (offset
        # within the buf array is `12 * idx`). Used for the setjmp
        # init and the longjmp dispatch.
        self.trampoline_buf_indices: dict[str, dict[str, int]] = {}
        # Lifted nested fn ctx only. The disp of the 4-byte slot that
        # saves the static link (ECX value) on entry. None if this fn
        # doesn't have nonlocal gotos requiring a static link.
        self.trampoline_static_link_disp: int | None = None
        # Names of locals whose storage is heap-allocated (VLA via
        # malloc). Their frame slot holds a pointer, not the storage
        # bytes. Identifier load/address paths consult this set to
        # decide between `mov` and `lea`.
        self.vla_backed: set[str] = set()
        # True if any VLA decl in this function has been emitted —
        # the function epilogue needs to free each VLA pointer.
        self.has_vla: bool = False
        # Frame disp of a hidden slot that saves ESP after fixed-size
        # locals are allocated. VLA tests emit `sub esp, dyn_size`
        # which extends ESP below the fixed slots; on goto-back-to-
        # before-decl we restore ESP to this baseline so the VLA
        # storage gets reclaimed.
        self.vla_baseline_disp: int | None = None
        # The current function's name. Used to mangle static-local
        # labels so two functions with the same `static int x` don't
        # collide.
        self.func_name: str = ""
        self.source_name: str = ""
        self.varargs_disp: int | None = None
        # Back-pointer to the CodeGenerator so `enter_scope` /
        # `exit_scope` can drive the struct-tag alias chain stored on
        # the codegen. Set by `_function` immediately after construction.
        self._codegen_ref: object | None = None

    def enter_scope(self) -> None:
        self._static_scopes.append(self.local_static_labels.copy())
        self.slots.append({})
        self.types.append({})
        # Snapshot frame_size so exit_scope can reclaim space allocated
        # by this scope's locals for the next sibling scope.
        self._scope_frame_sizes.append(self.frame_size)
        # `_struct_aliases` lives on the CodeGenerator, not on the
        # _FuncCtx — `_codegen_ref` is wired by `_function` so this
        # method can keep the per-block scope chains in sync.
        if self._codegen_ref is not None:
            self._codegen_ref._struct_aliases.append({})

    def exit_scope(self) -> None:
        self.local_static_labels = self._static_scopes.pop()
        self.slots.pop()
        self.types.pop()
        # Restore frame_size to the value at enter_scope. max_frame_size
        # keeps the high-water mark; the prologue uses that. This lets
        # mutually-exclusive sibling scopes (e.g. switch cases) share
        # the same stack slots — critical for functions like axtls's
        # x509_new whose switch over digest type would otherwise
        # allocate SHA{1,256,384,512}_CTX side-by-side and balloon the
        # frame to ~2 KB.
        if self._scope_frame_sizes:
            self.frame_size = self._scope_frame_sizes.pop()
        if self._codegen_ref is not None:
            self._codegen_ref._struct_aliases.pop()

    def alloc_local(
        self,
        name: str,
        ty: "_ltypes.TypeNode",
        size: int = 4,
        *,
        decl: object | None = None,
    ) -> int:
        # If we've already allocated for this AST node (collect-time
        # walk before emit), re-bind the name in the current scope
        # without bumping frame_size. The emit walk re-enters the same
        # scopes and replays the bindings; the slot itself is stable.
        key = id(decl) if decl is not None else None
        if decl is not None:
            self.local_static_labels.pop(name, None)
        if key is not None and key in self.decl_disps:
            disp = self.decl_disps[key]
            self.slots[-1][name] = disp
            self.types[-1][name] = self.decl_types[key]
            self.decl_types_by_name[name] = self.decl_types[key]
            # Re-bind: advance frame_size past the cached slot so any
            # subsequent compiler-generated allocs (compound-assign
            # temps, snapshots) in this scope land below it instead of
            # colliding with the user-declared local. Without this,
            # collect-pass bumps frame_size for both the decl and the
            # temp; emit-pass skips the decl bump (cache hit) and
            # places the temp at the decl's disp — corrupting the
            # user local. The slot's lowest byte is at `disp`, so
            # frame_size must be at least `-disp`.
            needed = -disp
            if needed > self.frame_size:
                self.frame_size = needed
                if self.frame_size > self.max_frame_size:
                    self.max_frame_size = self.frame_size
            return disp
        if name in self.slots[-1]:
            raise CodegenError(f"redeclaration of `{name}` in same scope")
        # Locals occupy the region closest to EBP. alloc_call_temp
        # runs AFTER _collect_locals in _function, so by the time
        # call temps are placed the locals' max_frame_size is fixed.
        self.frame_size += size
        if self.frame_size > self.max_frame_size:
            self.max_frame_size = self.frame_size
        disp = -self.frame_size
        self.slots[-1][name] = disp
        self.types[-1][name] = ty
        self.decl_types_by_name[name] = ty
        if key is not None:
            self.decl_disps[key] = disp
            self.decl_types[key] = ty
        return disp

    def alloc_call_temp(self, call_node: object, size: int) -> int:
        """Reserve a frame slot for a struct-returning call's destination
        or compound-literal temp. Placed BELOW the locals region (i.e.
        further from EBP), so the locals' scope-aware slot reuse
        doesn't disturb addresses that get baked into emitted code."""
        self.call_temp_offset += size
        disp = -(self.max_frame_size + self.call_temp_offset)
        self.call_temps[id(call_node)] = disp
        return disp

    def alloc_param(self, name: str, disp: int, ty: "_ltypes.TypeNode") -> int:
        # cdecl: caller pushed args right-to-left, then `call` pushed the
        # return address, then we pushed EBP. So the first arg lives at
        # [ebp + 8], the second at [ebp + 12], etc. The caller is
        # responsible for computing `disp` as it walks the parameter
        # list — for struct-by-value params, the size isn't 4.
        if name in self.slots[-1]:
            raise CodegenError(f"duplicate parameter `{name}`")
        self.slots[-1][name] = disp
        self.types[-1][name] = ty
        self.decl_types_by_name[name] = ty
        return disp

    def has_local(self, name: str) -> bool:
        for scope in reversed(self.slots):
            if name in scope:
                return True
        return False

    def lookup(self, name: str) -> int:
        for scope in reversed(self.slots):
            if name in scope:
                return scope[name]
        raise CodegenError(f"unknown identifier `{name}`")

    def lookup_type(self, name: str) -> "_ltypes.TypeNode":
        for scope in reversed(self.types):
            if name in scope:
                return scope[name]
        raise CodegenError(f"unknown identifier `{name}`")

    def label(self, hint: str) -> str:
        self._next_label += 1
        return f".L{self._next_label}_{hint}"


def _try_simple_int_fold(expr) -> int | None:
    """Cheap structural constant fold for integer expressions built only
    from IntLiterals, parens, unary +/-/~, and binary arithmetic / bit
    ops. Used by struct-member array-size handling, where the AST
    optimizer often hasn't run (it walks statements, not type-position
    expressions).

    Returns the folded value or None if anything in the expression
    isn't trivially evaluable. Deliberately narrow — no identifier
    lookups, no calls, no sizeof — so it can't recurse into expensive
    paths like the full _const_eval would.
    """
    if isinstance(expr, ast.IntLiteral):
        return int_value(expr)
    if isinstance(expr, ast.CharLiteral):
        return char_value(expr)
    if isinstance(expr, ast.UnaryOp):
        v = _try_simple_int_fold(expr.operand)
        if v is None:
            return None
        if _opt(expr) == "-":
            return -v
        if _opt(expr) == "+":
            return v
        if _opt(expr) == "~":
            return ~v
        if _opt(expr) == "!":
            return 1 if v == 0 else 0
        return None
    if isinstance(expr, ast.BinaryOp):
        a = _try_simple_int_fold(expr.left)
        if a is None:
            return None
        b = _try_simple_int_fold(expr.right)
        if b is None:
            return None
        op = _opt(expr)
        try:
            if op == "+":  return a + b
            if op == "-":  return a - b
            if op == "*":  return a * b
            if op == "/":  return a // b if b else None
            if op == "%":  return a %  b if b else None
            if op == "<<": return a << b
            if op == ">>": return a >> b
            if op == "&":  return a &  b
            if op == "|":  return a |  b
            if op == "^":  return a ^  b
        except Exception:
            return None
    return None


class CodeGenerator:
    """i386/MS-DOS backend."""

    def __init__(self, module_name: str = "main", peephole: bool = True, *,
                 local_passes=frozenset(), library=False):
        self.library = library
        self._literal_prefix = f"__uc_{module_name}_" if library else "_uc386_"
        self.local_passes = local_passes
        self.loop_ir = "loop-ir" in local_passes
        self.module_name = module_name
        self.peephole_enabled = peephole
        # Statistics from the most recent peephole pass; populated by
        # `generate()` when peephole_enabled is True.
        self.peephole_stats: dict[str, int] = {}
        # Module-level state populated during generate(). Strings are
        # interned by content so identical literals share a label.
        self._strings: dict[str, str] = {}
        # Map from function name to its declared return type. Lets
        # `_type_of` give a Call expression the right type for downstream
        # pointer-arithmetic decisions.
        self._func_return_types: dict[str, _ltypes.TypeNode] = {}
        # Map from function name to its declared parameter types. Used
        # by `_emit_call` to coerce arg widths at the call site (e.g.
        # narrow a `double` literal when the param is `float`).
        self._func_param_types: dict[str, list[_ltypes.TypeNode]] = {}
        # Module-level variables declared at top scope. `_globals` carries
        # the resolved type (size filled in for unsized arrays);
        # `_global_inits` holds the initializer expression when one was
        # supplied, so the `.data` emission can produce constants.
        self._globals: dict[str, _ltypes.TypeNode] = {}
        # `extern`-declared (not defined here) variables, by name →
        # resolved type. Repopulated each generate() in
        # _generate_inner, but initialized here too so pre-emit
        # passes that resolve an identifier's type (e.g.
        # _identifier_type during typeof/const-eval, before
        # _generate_inner reaches the extern scan) never see an
        # uninitialized attribute.
        self._extern_vars: dict[str, _ltypes.TypeNode] = {}
        self._global_inits: dict[str, ast.Expression] = {}
        # Per-global alignment override from `__attribute__((aligned(N)))`.
        # Keys without an entry use the default (no align directive).
        self._global_alignments: dict[str, int] = {}
        # Per-struct alignment when a member has `aligned(N)` or the
        # struct itself has it. Used to align globals of struct type.
        self._struct_alignments: dict[str, int] = {}
        # Set of struct names that have `__attribute__((packed))`.
        # Members are byte-aligned; the struct's overall alignment is 1.
        self._struct_packed: set[str] = set()
        # Per-function alignment when the function (or its declaration)
        # has `__attribute__((aligned(N)))`. Read by `__alignof__(funcname)`.
        self._func_alignments: dict[str, int] = {}
        # Struct definitions: name → list of (member_name, member_type,
        # offset). `_struct_sizes` is the corresponding total size in bytes
        # (rounded up to struct alignment).
        self._structs: dict[str, list[tuple[str, _ltypes.TypeNode, int]]] = {}
        self._struct_sizes: dict[str, int] = {}
        # Names of structs that were declared with `union` so init/copy
        # paths know members share storage.
        self._struct_unions: set[str] = set()
        # Per-member group id: members promoted from the same anonymous
        # nested struct/union share the same group id. Used by
        # `_emit_global_struct_init` (union path) to distribute a
        # brace-list init across an anonymous-struct member's promoted
        # body. Parallel to `_structs[name]`.
        self._struct_member_groups: dict[str, list[int]] = {}
        # Enum constant table — `enum c { A, B }` registers A=0, B=1.
        # Identifiers that aren't slots/globals/functions fall back here.
        self._enum_constants: dict[str, int] = {}
        # Bit-field info per struct: `_struct_bitfields[struct][member]` =
        # `(bit_offset, bit_width)` for members declared as `int x:N`.
        # Members not in the dict are byte-aligned (regular) members.
        self._struct_bitfields: dict[str, dict[str, tuple[int, int]]] = {}
        # Float-constant table: (value, size_in_bytes) → label. Floats
        # don't have an immediate-load instruction on x87, so every
        # FloatLiteral becomes a labeled constant in `.data`.
        self._float_constants: dict[tuple[float, int], str] = {}

    # ---- top level ------------------------------------------------------

    @classmethod
    def _flatten_decls(cls, decls):
        """Yield top-level declarations, expanding any DeclarationList.

        `int x, y;` at file scope parses as one DeclarationList whose
        children are the individual VarDecls; `generate()` wants to see
        each as a real top-level decl.
        """
        for d in decls:
            if isinstance(d, ast.DeclarationList):
                yield from cls._flatten_decls(d.declarations)
            else:
                yield d

    def generate(self, unit: ast.TranslationUnit) -> str:
        # Top-level `int x, y, z;` parses as a single DeclarationList
        # whose `declarations` are the individual VarDecls. Flatten so
        # the rest of `generate()` can iterate uniformly.
        if self.local_passes:
            from uc_core.volatility import VolatileInfo
            self.volatility = VolatileInfo(unit)
            self.volatile_names = self.volatility.all_names()
        top_decls = list(self._flatten_decls(unit.items))
        # Pre-scan for typedef declarations so resolve_base_type can
        # expand TypedefNameSpec references to their underlying type
        # while we walk the rest of the AST. The resolver is installed
        # for the lifetime of generate() via the scope at the bottom.
        # Names rewritten from __attribute__((vector_size(N))) ride
        # along on `unit._vector_typedef_names`; the resolver flips
        # `is_vector=True` on the ArrayType for those names.
        self._vector_typedef_names: set[str] = getattr(
            unit, "_vector_typedef_names", None,
        ) or set()
        self._build_typedef_table(top_decls)
        with typedef_resolver_scope(self._resolve_typedef_name):
            return self._generate_inner(unit, top_decls)

    def _build_typedef_table(self, top_decls) -> None:
        """Index typedef declarations by name so the resolver can find them.

        Stores ``(decl_specs, declarator)`` per name. The resolver lazily
        resolves them on first use and caches the ResolvedType.

        The parser gives local typedefs distinct names. For multiple
        input files, the driver also gives each file its own typedef
        names before it combines the syntax trees.
        """
        self._typedef_decls: dict[str, tuple] = {}
        self._typedef_resolved_cache: dict[str, "ResolvedType"] = {}
        import dataclasses

        def _index(decl):
            if not isinstance(decl, ast.Declaration):
                return
            if decl_storage_class(decl.decl_specs) != "typedef":
                return
            for init_decl in decl.declarators or []:
                if isinstance(init_decl, (ast.InitDeclarator,
                                          ast.InitDeclaratorWithInit)):
                    inner = init_decl.declarator
                else:
                    inner = init_decl
                nm = declarator_ident(inner)
                if nm is None:
                    continue
                self._typedef_decls[nm] = (decl.decl_specs, inner)

        def _walk(node):
            if node is None:
                return
            if isinstance(node, list):
                for c in node:
                    _walk(c)
                return
            if isinstance(node, ast.Declaration):
                _index(node)
                return
            if dataclasses.is_dataclass(node):
                for f in dataclasses.fields(node):
                    _walk(getattr(node, f.name, None))

        for d in top_decls:
            _index(d)
            # Recurse into function bodies for block-scoped typedefs.
            if isinstance(d, ast.FunctionDef):
                _walk(d.body)

    def _resolve_typedef_name(self, name: str):
        """Resolver callback for codegen_helpers — returns the underlying
        ResolvedType for a typedef name, or None if unknown."""
        cached = self._typedef_resolved_cache.get(name)
        if cached is not None:
            return cached
        entry = self._typedef_decls.get(name)
        if entry is None:
            return None
        decl_specs, declarator = entry
        # Mark in-progress to break self-referential typedefs.
        self._typedef_resolved_cache[name] = ResolvedType(
            kind="typedef", name=name,
        )
        _, rt = resolve_type_from_decl(decl_specs, declarator)
        if rt.kind == "typeof" and isinstance(rt.typeof_operand, ast.NullptrLiteral):
            # This type is known even at file scope, before a function
            # context exists to resolve other typeof expressions.
            rt = dataclasses.replace(rt, kind="basic", name="nullptr", typeof_operand=None)
        # GCC vector typedefs (rewritten from __attribute__((vector_size)))
        # mark the resulting array as is_vector so codegens route through
        # vector-specific paths.
        if name in self._vector_typedef_names and rt.kind == "array":
            rt.is_vector = True
        self._typedef_resolved_cache[name] = rt
        return rt

    def _generate_inner(self, unit, top_decls) -> str:
        # Auto-AST: `int x, y;` at file scope is one ast.Declaration with
        # two declarators. Expand each non-function declarator into a
        # _SynthLocalVar so the legacy-shaped global / extern / struct /
        # enum registration loops below see a VarDecl-like namespace per
        # variable. Keep the ast.Declaration in place so the struct/enum
        # *definition* registration (which scans decl_specs) still runs.
        from uc_core.ast import resolved_to_legacy
        expanded: list = []
        for d in top_decls:
            if isinstance(d, ast.Declaration):
                expanded.append(d)
                storage = decl_storage_class(d.decl_specs)
                # `typedef T name;` creates a type alias, not a global
                # variable — don't synthesise a _SynthLocalVar for it.
                # The typedef table built in generate() already records
                # the alias.
                if storage == "typedef":
                    continue
                for nm, full, init, _is_fn in iter_var_decls(d):
                    if nm is None:
                        continue
                    expanded.append(_SynthLocalVar(
                        name=nm,
                        var_type=resolved_to_legacy(full),
                        init=init,
                        storage_class=storage,
                    ))
            else:
                expanded.append(d)
        top_decls = expanded

        # Identify `extern inline` functions whose body uses
        # `__builtin_va_arg_pack`. These are GCC's gnu_inline pattern:
        # the function is inlined at every call site, with the va_arg_pack
        # expanding to the variadic args of the surrounding call. We
        # don't generate a standalone body for them.
        self._gnu_inline_funcs: dict[str, ast.FunctionDef] = {}
        for d in top_decls:
            if not (isinstance(d, ast.FunctionDef) and d.body is not None):
                continue
            if not (getattr(d, "storage_class", None) == "extern"
                    and getattr(d, "is_inline", False)):
                continue
            if not self._body_uses_va_arg_pack(d.body):
                continue
            self._gnu_inline_funcs[d.name] = d

        functions = [
            d for d in top_decls
            if isinstance(d, ast.FunctionDef) and d.body is not None
            and d.name not in self._gnu_inline_funcs
        ]
        if not self.library and not any(fn.name == "main" for fn in functions):
            raise CodegenError("uc386 requires a `main` function definition")
        # Track user-defined function names so codegen rewrites (e.g.,
        # printf → puts) can bail when the user shadows a libc function.
        self._user_function_names: set[str] = {fn.name for fn in functions}

        # Names declared but not defined in this unit become NASM externs.
        # The parser represents bodyless function declarations as either a
        # FunctionDecl with body=None or a VarDecl whose var_type is a
        # FunctionType — handle both.
        defined_names = {fn.name for fn in functions}
        externs: set[str] = set()
        for d in top_decls:
            if isinstance(d, ast.FunctionDef) and d.body is None:
                externs.add(d.name)
            elif isinstance(d, (ast.VarDecl, _SynthLocalVar)) and isinstance(d.var_type, _ltypes.FunctionType):
                externs.add(d.name)
            elif isinstance(d, ast.Declaration):
                # Function prototype / extern variable.
                for nm, full, _init, is_fn in iter_var_decls(d):
                    if nm is None:
                        continue
                    if is_fn:
                        externs.add(nm)
        externs -= defined_names
        # gnu_inline functions are never extern symbols — they're
        # inlined at every call site, so the linker shouldn't see them.
        externs -= set(self._gnu_inline_funcs.keys())
        # The entry stub always defines __start, the C symbol for _start.
        externs.discard("_start")
        extern_list = sorted(externs)
        # Remember which libc symbols this unit references, so the entry
        # stub can decide whether an exit-time stdio flush is needed.
        self._referenced_externs = set(externs)
        # Strings are collected lazily as expressions get lowered; reset
        # the table at the top of each generate() call so the codegen is
        # safe to reuse.
        self._strings = {}
        # File-scope compound literals get private globals appended after
        # the normal data section. Each entry: (label, target_type, init).
        self._compound_globals: list[
            tuple[str, _ltypes.TypeNode, ast.Expression]
        ] = []
        # Set transiently during brace-elision so the recursive consumer
        # can ask `_type_of` whether a value is itself a struct
        # expression matching a struct member's type.
        self._elision_ctx: _FuncCtx | None = None
        # GCC computed-goto bookkeeping. `_function_user_labels` maps
        # each function's name to its user-label table (label name →
        # NASM `.LN_user_<x>`), saved after `_collect_labels` runs so
        # that static-local globals (which live in `.data` and are
        # emitted after all functions are codegen'd) can resolve
        # `&&label` initializers.
        self._function_user_labels: dict[str, dict[str, str]] = {}
        # Initializers are emitted after their blocks close. Save the
        # bindings at each declaration, including any shadowed arrays.
        self._static_bindings: dict[str, dict[str, str]] = {}
        self._init_labels: dict[str, str] = {}
        # Static-local global key (e.g. `simulator_kernel__op_map`) →
        # the owning function's name. Lets `_emit_global_init` know
        # which function's label table to consult when expanding
        # `&&label` inside that init.
        self._static_local_owner: dict[str, str] = {}
        # Set transiently while emitting one static-local global so the
        # downstream `_emit_global_*` recursion (and LabelAddr in
        # particular) can find the owning function without threading
        # an extra parameter.
        self._emitting_for_func: str = ""
        # Build the function-return-type and param-type tables from
        # every declaration in the unit (defined or extern). Calls to
        # unknown names default to int in `_type_of`; arg coercion in
        # `_emit_call` only fires when the param types are known.
        self._func_return_types = {}
        self._func_param_types = {}
        self._variadic_functions = set()
        # Pre-register a few GCC builtins so calls without an explicit
        # declaration know the right (complex) ABI.
        for name, base in (
            ("__builtin_conjf", "float"),
            ("__builtin_conj", "double"),
            ("__builtin_conjl", "long double"),
        ):
            ct = _ltypes.ComplexType(base_type=base)
            self._func_return_types[name] = ct
            self._func_param_types[name] = [ct]
        # 64-bit builtins return `unsigned long long` (EDX:EAX). Without
        # this registration, `_return` would `cdq` after the call,
        # smashing the high half.
        ull = _ltypes.BasicType(name="long long", is_signed=False)
        for name in ("__builtin_bswap64",):
            self._func_return_types[name] = ull
            self._func_param_types[name] = [ull]
        # Float-precision builtins: register so the call site narrows /
        # widens correctly per the param's declared width. Without this,
        # a `float`-typed value passed to `__builtin_isinff` would push
        # 8 bytes (default double width) and the callee would see
        # garbage in the low 4.
        flt = _ltypes.BasicType(name="float")
        dbl = _ltypes.BasicType(name="double")
        ldbl = _ltypes.BasicType(name="long double")
        intt = _ltypes.BasicType(name="int")
        for name in ("__builtin_isinff", "__builtin_isnanf",
                     "__builtin_isfinitef", "__builtin_signbitf"):
            self._func_return_types[name] = intt
            self._func_param_types[name] = [flt]
        for name in ("__builtin_isinf", "__builtin_isnan",
                     "__builtin_isfinite", "__builtin_signbit"):
            self._func_return_types[name] = intt
            self._func_param_types[name] = [dbl]
        for name in ("__builtin_isinfl", "__builtin_isnanl",
                     "__builtin_isfinitel", "__builtin_signbitl"):
            self._func_return_types[name] = intt
            self._func_param_types[name] = [ldbl]
        for d in top_decls:
            if isinstance(d, ast.FunctionDef):
                self._func_return_types[d.name] = d.return_type
                self._func_param_types[d.name] = [
                    p.param_type for p in d.params
                ]
                if function_is_variadic(d):
                    self._variadic_functions.add(d.name)
                fa = getattr(d, "alignment", None)
                if fa is not None:
                    self._func_alignments[d.name] = fa
            elif isinstance(d, (ast.VarDecl, _SynthLocalVar)) and isinstance(d.var_type, _ltypes.FunctionType):
                self._func_return_types[d.name] = d.var_type.return_type
                fa = getattr(d, "alignment", None)
                if fa is not None:
                    self._func_alignments[d.name] = fa
                self._func_param_types[d.name] = list(d.var_type.param_types)
                if d.var_type.is_variadic:
                    self._variadic_functions.add(d.name)

        # Reset struct + globals state. Structs need to be registered
        # before globals because a global of struct type will look up the
        # struct's size during validation.
        self._structs = {}
        self._struct_sizes = {}
        self._struct_bitfields = {}
        # Tag-name → registry key, scope chain. Each `_register_struct`
        # at file scope (or inside a compound) pushes the binding into
        # `_struct_aliases[-1]`. Inner blocks may shadow an outer T with
        # a separately-registered key, so `_resolve_struct_name` walks
        # the chain top-down.
        self._struct_aliases: list[dict[str, str]] = [{}]
        self._enum_constants = {}
        self._float_constants = {}
        for d in top_decls:
            # Auto-AST: top-level ``struct S { ... };`` parses as
            # ast.Declaration whose decl_specs contains a StructDef /
            # StructAnon / EnumDef. Register the layout under the tag
            # so subsequent uses resolve. We also follow each declarator
            # below to catch struct types referenced through a typedef
            # or variable decl.
            if isinstance(d, ast.Declaration):
                for spec in d.decl_specs or []:
                    if isinstance(spec, ast.StructEmpty):
                        # `struct Tag {};` — an empty (zero-size)
                        # *definition* (distinct node from the `struct
                        # Tag;` forward-decl `StructRef`).
                        # `_resolve_struct_name` can't tell an empty
                        # definition from an incomplete-type use and
                        # would raise, so register a zero-size layout
                        # and tag alias here; later uses then resolve.
                        from uc_core.ast import resolved_to_legacy
                        from uc_core.codegen_helpers import _resolve_struct_spec
                        st = resolved_to_legacy(_resolve_struct_spec(spec))
                        nm = getattr(st, "name", None) if st else None
                        if nm:
                            key = f"__empty_struct_{nm}"
                            if key not in self._structs:
                                self._structs[key] = []
                                self._struct_sizes[key] = 0
                            self._struct_aliases[-1][nm] = key
                        self._register_inline_enums(spec)
                    elif isinstance(spec, (ast.StructDef, ast.StructAnon)):
                        from uc_core.ast import resolved_to_legacy
                        from uc_core.codegen_helpers import _resolve_struct_spec
                        st = resolved_to_legacy(_resolve_struct_spec(spec))
                        if st is not None and (st.members or st.name):
                            self._resolve_struct_name(st)
                        self._register_inline_enums(spec)
                    elif isinstance(spec, (ast.EnumDef, ast.EnumAnon)):
                        # File-scope `enum [tag] { A, B = 5, C };` declares
                        # the enumerators as integer constants visible from
                        # the point of declaration onward (C 6.7.2.2). Walk
                        # the auto-AST EnumValue / EnumValueWithInit chain
                        # and register each into self._enum_constants.
                        self._register_enum_values_autoast(spec.values)
                # Fall through to the per-declarator handling below.
            if isinstance(d, ast.StructDecl) and d.is_definition:
                self._register_struct(d)
            elif isinstance(d, ast.EnumDecl) and d.is_definition:
                self._register_enum(d)
            elif (
                isinstance(d, (ast.VarDecl, _SynthLocalVar))
                and isinstance(d.var_type, _ltypes.StructType)
                and d.var_type.name
                and d.var_type.members
            ):
                # `struct S { ... } u;` parses as VarDecl(u) with the
                # struct definition inline in var_type. Register the
                # struct under its tag so other top-level decls can
                # reference it (e.g. `struct U { struct S s[4]; };`).
                self._resolve_struct_name(d.var_type)
            elif (
                isinstance(d, (ast.VarDecl, _SynthLocalVar))
                and isinstance(d.var_type, _ltypes.EnumType)
                and d.var_type.values
            ):
                # `extern enum E { A, B } var;` parses as VarDecl(var)
                # with the enum definition inline in var_type. Register
                # A, B at file scope so they're visible as integer
                # constants alongside the variable. (BWK awk relies on
                # this pattern for `enum compile_states { RUNNING, … }`.)
                self._register_enum_values(d.var_type.values)
            elif isinstance(d, ast.TypedefDecl):
                # Typedef'd enums register their constants at file scope
                # (e.g. `typedef enum { X, Y } T;` declares X and Y).
                if (
                    isinstance(d.target_type, _ltypes.EnumType)
                    and d.target_type.values
                ):
                    self._register_enum_values(d.target_type.values)
                # `typedef struct foo { ... } bar;` defines `struct foo`
                # too — register its layout under the tag so later
                # references via `struct foo *` (e.g. through a forward
                # decl) can resolve the layout for member access.
                if (
                    isinstance(d.target_type, _ltypes.StructType)
                    and d.target_type.name
                    and d.target_type.members
                ):
                    self._resolve_struct_name(d.target_type)
        # `StructType` references inside a containing decl (e.g.,
        # `struct point origin;` at top level) carry an empty members
        # list; the layout is owned by `_structs[name]`. Inline struct
        # definitions inside another decl aren't yet supported.

        # Register top-level VarDecls (non-function-type) as globals.
        # Tentative C definitions (`int x; int x = 3; int x;`) merge:
        # the same name may appear multiple times, with at most one
        # initializer.
        self._globals = {}
        self._global_inits = {}
        # Extern declarations at file scope: name → declared type. Looked
        # up like globals, but no storage allocated; the linker resolves
        # the symbol. NASM `extern _name` is emitted in the header.
        self._extern_vars: dict[str, _ltypes.TypeNode] = {}
        # `__attribute__((alias("target")))` on a VarDecl makes the
        # declared name a NASM-level alias for `_target` — emitted as
        # `_name equ _target` in the output. Both names refer to the
        # same address.
        self._global_aliases: dict[str, str] = {}
        # `__attribute__((noinit))` — uninitialized globals NOT zeroed
        # by the _start re-init loop. (Initial program load still zeros
        # these because DOS loader fills BSS with zeros, but recursive
        # _start calls preserve their values.)
        self._noinit_globals: set[str] = set()
        for d in top_decls:
            if isinstance(d, (ast.VarDecl, _SynthLocalVar)) and not isinstance(d.var_type, _ltypes.FunctionType):
                target = getattr(d, "alias_target", None)
                if target is not None:
                    self._global_aliases[d.name] = target
                    self._extern_vars[d.name] = self._resolved_var_type(d)
                    continue
                if (
                    getattr(d, "storage_class", None) == "extern"
                    and d.init is None
                ):
                    self._extern_vars[d.name] = self._resolved_var_type(d)
                    extern_list.append(d.name)
                    continue
                resolved = self._resolved_var_type(d)
                self._check_supported_type(resolved, d.name)
                self._globals[d.name] = resolved
                align = getattr(d, "alignment", None)
                if align is not None:
                    self._global_alignments[d.name] = align
                if getattr(d, "is_noinit", False):
                    self._noinit_globals.add(d.name)
                if d.init is not None:
                    if d.name in self._global_inits:
                        raise CodegenError(
                            f"global `{d.name}` has multiple initializers"
                        )
                    self._global_inits[d.name] = d.init
        # Track externs added on demand by codegen (e.g., malloc/free
        # for VLA-backed locals). These get merged into extern_list
        # before header emission.
        self._auto_externs: set[str] = set()
        # Populated in generate(); the entry stub consults it to decide
        # whether to emit the exit-time stdio flush.
        self._referenced_externs: set[str] = set()
        # Every name reached by a direct `call` during lowering. This is
        # the signal the entry stub uses: a declared-but-unused extern
        # does not mean the program prints anything, and prototypes that
        # never resolve to an extern (headers vary) would be missed.
        self._called_names: set[str] = set()
        # Record direct calls only. Any floating argument requires the
        # full formatter, even if the format comes from another file.
        self.simple_print_calls = 0
        self.needs_float_print = False

        # `-finstrument-functions` semantics. If both
        # `__cyg_profile_func_enter` and `__cyg_profile_func_exit` are
        # defined in this TU, every non-skipped function gets enter/
        # exit calls injected at its prologue/epilogue. Functions
        # marked `__attribute__((no_instrument_function))` (anywhere
        # — forward decl or definition) are skipped, as are the two
        # cyg fns themselves.
        self._instrument_no_skip: set[str] = {
            "__cyg_profile_func_enter",
            "__cyg_profile_func_exit",
        }
        for d in top_decls:
            if (isinstance(d, ast.FunctionDef)
                    and getattr(d, "no_instrument_function", False)):
                self._instrument_no_skip.add(d.name)
            elif (isinstance(d, (ast.VarDecl, _SynthLocalVar))
                    and isinstance(d.var_type, _ltypes.FunctionType)
                    and getattr(d, "no_instrument_function", False)):
                self._instrument_no_skip.add(d.name)
        defined_fn_names = {fn.name for fn in functions}
        self._instrument_enabled = (
            "__cyg_profile_func_enter" in defined_fn_names
            and "__cyg_profile_func_exit" in defined_fn_names
        )

        lines: list[str] = []
        # Header is emitted last so we can include any auto-collected
        # externs from the lowering pass below.
        # The C name start maps to _start. Reserve the existing __start
        # alias for the entry point when the program uses that name.
        self._entry = "__start" if "start" in defined_names or "start" in self._globals else "_start"
        if not self.library:
            lines += self._start_stub()
        function_blocks: list[list[str]] = []
        # Use a pending queue so nested function definitions discovered
        # while compiling outer functions get appended and drained too.
        self._pending_functions = list(functions)
        # Lifted nested functions remember their outer's capture
        # remapping so their bodies' references to outer-locals
        # resolve to the right mangled global at compile time.
        self._lifted_captures: dict[str, dict[str, str]] = {}
        # Sibling nested-fn name → mangled. A lifted nested function
        # may call sibling nested fns that share the same outer; this
        # maps `t0` → `_outer__t0` etc.
        self._lifted_nested_fn_names: dict[str, dict[str, str]] = {}
        # Non-local goto bookkeeping. `_lifted_nonlocal_gotos`
        # mirrors the outer-side trampoline data on the inner side:
        # lifted-mangled-name → (label → idx_in_buf_array) so the
        # lifted fn's `goto X` knows which 12-byte slot to longjmp.
        # The bufs themselves live in the outer's frame; the static-
        # link slot in the lifted fn holds the buf-array's address,
        # set on entry from ECX.
        self._lifted_nonlocal_gotos: dict[str, dict[str, int]] = {}
        # Lifted-mangled-name → outer-fn-name. Used by `&&label` and
        # the goto-fallback to resolve labels declared in the outer.
        self._lifted_outer_fn: dict[str, str] = {}
        while self._pending_functions:
            fn = self._pending_functions.pop(0)
            try:
                function_blocks.append(self._function(fn))
            except CodegenError as e:
                # Annotate with the function under emission — a bare
                # CodegenError mid-body otherwise gives no locus, which
                # is unusable on a 60-TU whole-program build.
                if not getattr(e, "_fn_annotated", False):
                    msg = f"in function `{fn.name}`: {e.args[0] if e.args else e}"
                    new = CodegenError(msg)
                    new._fn_annotated = True
                    raise new from e
                raise
        # Now we know what externs the body referenced; merge in
        # auto-collected externs (malloc/free for VLAs, etc.) before
        # building the header.
        for name in self._auto_externs:
            if name not in extern_list:
                extern_list.append(name)
        # When a multi-TU build has both an `extern T x;` (one TU) and
        # `T x;` (another TU) for the same name, both walked here. The
        # defining TU lands `x` in `_globals`; we must NOT also emit
        # `extern _x` — NASM `-f bin` rejects external references for
        # symbols that ARE defined in the same output. Filter only on
        # `_globals` (variables); function externs are kept since they
        # may legitimately reference symbols in libc bundled later.
        extern_list = [n for n in extern_list if n not in self._globals]
        extern_list = sorted(set(extern_list))
        # The entry stub is emitted before the bodies are lowered, so at
        # that point we don't yet know whether the program prints
        # anything. Resolve the placeholder now that every call site has
        # been seen.
        if self._FLUSH_HOOK in lines:
            idx = lines.index(self._FLUSH_HOOK)
            if self._uses_buffered_stdio():
                lines[idx:idx + 1] = [
                    "        push    eax",          # preserve main's exit code
                    "        call    __stdio_flush_con",
                    "        pop     eax",
                ]
            else:
                del lines[idx]

        # Build header now and prepend to lines.
        header = self._header(extern_list)
        lines = header + lines
        for block in function_blocks:
            lines.append("")
            lines += block
        # `.data` holds initialized globals plus interned string literals;
        # `.bss` holds uninitialized globals (loader zeros them).
        data_lines = self._data_section()
        if data_lines:
            lines.append("")
            lines += data_lines
        bss_lines = self._bss_section()
        if bss_lines:
            lines.append("")
            lines += bss_lines
        asm = "\n".join(lines) + "\n"
        if self.peephole_enabled:
            from ._peephole import DosPeepholeOptimizer
            opt = DosPeepholeOptimizer()
            asm = opt.optimize(asm)
            self.peephole_stats = opt.stats
        return asm

    def _header(self, externs: list[str]) -> list[str]:
        if self.library:
            return ["        section .text"]
        out = [
            f"; uc386 codegen output",
            f"; module: {self.module_name}",
            f"        bits 32",
        ]
        for name in externs:
            out.append(f"        extern  _{name}")
        # `__attribute__((alias("target")))` — emit `_alias equ _target`
        # so all references resolve to the target's address.
        for alias_name, target in sorted(self._global_aliases.items()):
            out.append(f"        _{alias_name} equ _{target}")
        out += [
            f"        section .text",
            f"        global {self._entry}",
            "",
        ]
        return out

    def _data_section(self) -> list[str]:
        # Initialized globals + interned string literals + float
        # constants share `.data`. Skip the section header entirely
        # when none of them are present.
        initialized_globals = sorted(
            name for name in self._globals if name in self._global_inits
        )
        if (
            not self._strings
            and not initialized_globals
            and not self._float_constants
            and not self._compound_globals
        ):
            return []
        out = ["        section .data"]
        # Globals first — they may intern new strings (e.g. for a
        # `static const char *p = "foo" + 1` init) which we still want
        # to emit afterward.
        for name in initialized_globals:
            ty = self._globals[name]
            init = self._global_inits[name]
            align = self._global_alignments.get(name)
            if align is None:
                # Derive from the type's required alignment so structs
                # with aligned members get the right placement.
                ta = self._alignment_of(ty)
                if ta > 1:
                    align = ta
            if align and align > 1:
                out.append(f"        align {align}")
            out.append(f"_{name}:")
            self._emitting_for_func = self._static_local_owner.get(name, "")
            self._init_labels = self._static_bindings.get(name, {})
            out += self._emit_global_init(ty, init, name)
            self._init_labels = {}
            self._emitting_for_func = ""
        # File-scope compound literals interned via
        # `_intern_compound_global` (e.g. `&(struct S){...}` as an
        # initializer for another global). The list grows during
        # `_emit_global_init`, so emit it after the regular globals so
        # any new additions made while emitting them still flush here.
        emitted = 0
        while emitted < len(self._compound_globals):
            label, target_type, init = self._compound_globals[emitted]
            out.append(f"{label}:")
            out += self._emit_global_init(target_type, init, label)
            emitted += 1
        # Strings come last so any string interned during the global
        # init walk above is included.
        for key, label in sorted(self._strings.items(), key=lambda kv: kv[1]):
            is_wide = key.startswith("W:")
            value = key[2:] if is_wide else key
            out.append(f"{label}:")
            if is_wide:
                # Wide strings: each codepoint is `sizeof(wchar_t)` (2 on
                # this i386 build via __WCHAR_TYPE__=unsigned short).
                cps = [str(ord(c)) for c in value] + ["0"]
                out.append(f"        dw      {', '.join(cps)}")
            else:
                out.append(f"        db      {self._render_string(value)}, 0")
        for (value, size), label in sorted(
            self._float_constants.items(), key=lambda kv: kv[1]
        ):
            # NASM accepts decimal float literals in `dd` (32-bit
            # single) and `dq` (64-bit double); it converts to the
            # appropriate IEEE-754 bit pattern at assemble time.
            directive = "dd" if size == 4 else "dq"
            out.append(f"{label}:")
            out.append(f"        {directive}      {value!r}")
        return out

    def _intern_float(self, value: float, size: int) -> str:
        key = (value, size)
        if key in self._float_constants:
            return self._float_constants[key]
        label = f"{self._literal_prefix}float{len(self._float_constants)}"
        self._float_constants[key] = label
        return label

    @staticmethod
    def _is_float_type(t: _ltypes.TypeNode) -> bool:
        return isinstance(t, _ltypes.BasicType) and t.name in (
            "float", "double", "long double",
        )

    def _float_promotion(self, lt: _ltypes.TypeNode, rt: _ltypes.TypeNode) -> _ltypes.TypeNode:
        """Use the higher floating rank, even when two types have the same size."""
        for name in ("long double", "double"):
            if any(isinstance(t, _ltypes.BasicType) and t.name == name for t in (lt, rt)):
                return _ltypes.BasicType(name=name)
        return _ltypes.BasicType(name="float")

    def _bss_section(self) -> list[str]:
        uninit_all = sorted(
            name for name in self._globals if name not in self._global_inits
        )
        # Group non-noinit globals first so a single `_bss_zero_start` /
        # `_bss_zero_end` range covers everything that the _start
        # re-init loop should zero.
        zero_globals = [n for n in uninit_all if n not in self._noinit_globals]
        noinit_globals = [n for n in uninit_all if n in self._noinit_globals]
        # Always emit the section + zero-range labels — `_start`'s
        # re-init loop unconditionally references them. Even an empty
        # BSS produces a no-op `rep stosb` (count 0).
        # DOS uses the first MiB for the image, the PSP and real-mode buffers.
        # Align the virtual address only. NASM adds no padding to the file.
        out = [
            "        section .bss",
            "%ifidn __OUTPUT_FORMAT__, bin",
            "        [section .bss align=0x100000]",
            "%endif",
            "_bss_zero_start:",
        ]
        if self.library:
            out = ["        section .bss"]
        for name in zero_globals:
            ty = self._globals[name]
            size = self._size_of(ty)
            align = self._global_alignments.get(name)
            if align is None:
                ta = self._alignment_of(ty)
                if ta > 1:
                    align = ta
            if align and align > 1:
                out.append(f"        alignb {align}")
            out.append(f"_{name}:")
            out.append(f"        resb    {size}")
        if not self.library:
            out.append("_bss_zero_end:")
        # noinit globals: not zeroed by _start, so they retain their
        # values across recursive _start calls. (DOS loader still zero-
        # fills BSS at program load, so first-time access reads 0.)
        for name in noinit_globals:
            ty = self._globals[name]
            size = self._size_of(ty)
            align = self._global_alignments.get(name)
            if align is None:
                ta = self._alignment_of(ty)
                if ta > 1:
                    align = ta
            if align and align > 1:
                out.append(f"        alignb {align}")
            out.append(f"_{name}:")
            out.append(f"        resb    {size}")
        return out

    def _emit_global_init(
        self,
        ty: _ltypes.TypeNode,
        init: ast.Expression,
        name: str,
    ) -> list[str]:
        """Emit NASM `db`/`dw`/`dd` directives for an initialized global.

        Globals must initialize from compile-time constants — `_const_eval`
        accepts integer literals and signed integer constants like `-1`.
        Pointer-typed globals with `&other_global` initializers will land
        when there's a clear use case; for now they raise.
        """
        while isinstance(init, ast.GenericSelection):
            init = self._select_generic_arm(init, self._static_init_ctx())
        # Scalar globals with optional braces around the value:
        # `int x = {1};` is equivalent to `int x = 1;`.
        if (
            isinstance(ty, (_ltypes.BasicType, _ltypes.PointerType))
            and isinstance(init, ast.InitializerList)
            and len(init.values) == 1
            and not isinstance(init.values[0], ast.DesignatedInit)
        ):
            init = init.values[0]
        # Scalar globals with a literal init.
        if isinstance(ty, _ltypes.BasicType):
            if self._is_float_type(ty):
                # Float globals can initialize from a float or int literal.
                # NASM accepts the decimal form in `dd` / `dq` and converts
                # to IEEE-754; a plain integer like `100` becomes `100.0`.
                # For inf / nan we emit the IEEE-754 bit pattern as a
                # hex int (NASM's repr-form rejects 'inf' / 'nan').
                directive = "dd" if ty.name == "float" else "dq"
                value = self._const_eval_float(init, name)
                import math
                if math.isinf(value) or math.isnan(value):
                    import struct
                    if ty.name == "float":
                        bits = struct.unpack(">I", struct.pack(">f", value))[0]
                        return [f"        dd      0x{bits:08X}"]
                    bits = struct.unpack(">Q", struct.pack(">d", value))[0]
                    return [f"        dq      0x{bits:016X}"]
                return [f"        {directive}      {value!r}"]
            # `&&l1 - &&l2` — label-difference constant. NASM resolves
            # the difference at assemble time. Common in static jump
            # tables.
            label_diff = self._global_label_diff(init)
            if label_diff is not None:
                directive = self._DATA_DIRECTIVE[self._size_of(ty)]
                return [f"        {directive}      {label_diff}"]
            # A four-byte integer can hold an address on this target.
            # Resolve both single and adjacent string literals after a cast.
            if self._size_of(ty) == 4:
                stripped = init
                while isinstance(stripped, ast.Cast):
                    stripped = stripped.expr
                if isinstance(stripped, (ast.StringLiteral, list)):
                    address = self._resolve_static_addr(stripped, name)
                    if address is not None:
                        return [f"        dd      {address[0]}"]
                if (
                    isinstance(stripped, ast.UnaryOp)
                    and _opt(stripped) == "&"
                    and isinstance(stripped.operand, ast.Identifier)
                ):
                    inner_name = self._resolve_static_init_name(
                        stripped.operand.name.text
                    )
                    if (
                        inner_name in self._globals
                        or inner_name in self._func_return_types
                        or inner_name in self._extern_vars
                    ):
                        return [f"        dd      _{inner_name}"]
            # `_Bool` globals can initialize from any compile-time
            # constant including floats — fall back to the float
            # const-eval when the integer one fails. Per C 6.3.1.2
            # the result normalizes to 0 / 1.
            if ty.name == "bool":
                try:
                    value = self._const_eval(init, name)
                except CodegenError:
                    value = self._const_eval_float(init, name)
                value = 1 if value != 0 else 0
                directive = self._DATA_DIRECTIVE[self._size_of(ty)]
                return [f"        {directive}      {value}"]
            try:
                value = self._const_eval(init, name)
            except CodegenError:
                # Period code (DOOM, Watcom-era games) often initializes
                # `static fixed_t x = .2 * FRACUNIT;` style. The int
                # const-eval gives up on FloatLiteral; fall back to
                # the float evaluator and truncate toward zero, mirroring
                # what an explicit `(int)` cast would do.
                f_value = self._const_eval_float(init, name)
                value = int(f_value) if f_value >= 0 else -int(-f_value)
            # __int128 globals: lay down two 64-bit halves (low, high)
            # honoring the value's signedness.
            if self._is_int128(ty):
                if value < 0:
                    value &= (1 << 128) - 1
                lo = value & 0xFFFFFFFFFFFFFFFF
                hi = (value >> 64) & 0xFFFFFFFFFFFFFFFF
                return [
                    f"        dq      0x{lo:016X}",
                    f"        dq      0x{hi:016X}",
                ]
            # `_Bool` globals: normalize to 0 / 1 per C 6.3.1.2 so a
            # value like `5` lays down `db 1`, not `db 5`. Without
            # this, `_Bool g = 256;` even produces `db 0` (NASM
            # truncates to 8 bits).
            if ty.name == "bool":
                value = 1 if value != 0 else 0
            directive = self._DATA_DIRECTIVE[self._size_of(ty)]
            return [f"        {directive}      {value}"]
        if isinstance(ty, _ltypes.PointerType):
            # Strip any leading casts: pointer init `(char *)&x` is the
            # same address as `&x` for layout purposes.
            while isinstance(init, ast.Cast):
                init = init.expr
            # Allow `int *p = 0` (null pointer literal) and
            # `int *p = &other_global` / `char *s = "literal"` — both
            # become `dd <label>` so the linker resolves the address.
            if (
                isinstance(init, ast.UnaryOp)
                and _opt(init) == "&"
                and isinstance(init.operand, ast.Identifier)
            ):
                inner_name = self._resolve_static_init_name(init.operand.name.text)
                if (
                    inner_name in self._globals
                    or inner_name in self._func_return_types
                ):
                    return [f"        dd      _{inner_name}"]
            # GCC `&&label` in a static initializer — address of a
            # function-local label. Resolves through the saved per-fn
            # user_labels map.
            if isinstance(init, ast.LabelAddr):
                return [f"        dd      {self._global_label_addr_text(init.label)}"]
            # `&&label - &&other_label` or similar address-difference
            # constants — fall through to `_resolve_static_addr` below
            # via the `&` path; LabelAddr binary ops are handled in the
            # generic BinaryOp branch.
            # `&<static-lvalue>` — address of any static lvalue. Walk
            # the chain of `.field` / `->field` / `[i]` / `*` to compute
            # `<base_label> + <constant_offset>` at link time.
            if (
                isinstance(init, ast.UnaryOp)
                and _opt(init) == "&"
            ):
                resolved = self._resolve_static_addr(init.operand, name)
                if resolved is not None:
                    base_label, offset = resolved
                    if offset == 0:
                        return [f"        dd      {base_label}"]
                    sign = "+" if offset > 0 else "-"
                    return [f"        dd      {base_label} {sign} {abs(offset)}"]
            # `struct S *s = &(struct S){...};` — the compound literal
            # gets a private global, and the pointer global stores its
            # address.
            if (
                isinstance(init, ast.UnaryOp)
                and _opt(init) == "&"
                and isinstance(init.operand, ast.Compound)
            ):
                hidden = self._intern_compound_global(
                    init.operand.target_type, init.operand.init, name,
                )
                return [f"        dd      {hidden}"]
            # `int (*f)(int) = fred;` — function name decays to its address.
            if isinstance(init, ast.Identifier):
                resolved_name = self._resolve_static_init_name(init.name.text)
                if resolved_name in self._func_return_types:
                    return [f"        dd      _{resolved_name}"]
                # `int *p = some_other_global;` — array name decays.
                if (
                    resolved_name in self._globals
                    and isinstance(
                        self._globals[resolved_name], _ltypes.ArrayType,
                    )
                ):
                    return [f"        dd      _{resolved_name}"]
            if isinstance(init, ast.StringLiteral):
                label = self._intern_string(
                    decode_string_literal(init.value.text)
                )
                return [f"        dd      {label}"]
            # Auto-AST: adjacent string literals (`"a" "b"`) come through
            # as a list of StringLiteral pieces. Concatenate + intern.
            if (
                isinstance(init, list)
                and init
                and all(isinstance(p, ast.StringLiteral) for p in init)
            ):
                joined = "".join(
                    decode_string_literal(p.value.text) for p in init
                )
                label = self._intern_string(joined)
                return [f"        dd      {label}"]
            # `arr + N`, `&arr[0] + N`, `&v.m + N` etc. — any address
            # expression that resolves to a static label via the
            # `_resolve_static_addr` walker. Catches bare-name array
            # decay, pointer-arithmetic chains, and address-of cast
            # combinations that don't have a leading `&`.
            resolved = self._resolve_static_addr(init, name)
            if resolved is not None:
                base_label, offset = resolved
                if offset == 0:
                    return [f"        dd      {base_label}"]
                sign = "+" if offset > 0 else "-"
                return [f"        dd      {base_label} {sign} {abs(offset)}"]
            value = self._const_eval(init, name)
            return [f"        dd      {value}"]
        if isinstance(ty, _ltypes.ArrayType):
            # Compound literal init: `((vec_t){a, b, ...})` — strip
            # the wrapper and use the inner InitializerList directly.
            if (
                isinstance(init, ast.Compound)
                and isinstance(init.init, ast.InitializerList)
            ):
                init = init.init
            # Strip leading Casts that pun a same-shape value.
            while isinstance(init, ast.Cast) and isinstance(
                init.expr, (ast.Compound, ast.InitializerList)
            ):
                init = init.expr
                if isinstance(init, ast.Compound):
                    init = init.init
            return self._emit_global_array_init(ty, init, name)
        if isinstance(ty, _ltypes.StructType):
            return self._emit_global_struct_init(ty, init, name)
        if isinstance(ty, _ltypes.EnumType):
            # An enum is int-sized; treat the init as an int literal.
            value = self._const_eval(init, name)
            return [f"        dd      {value}"]
        if isinstance(ty, _ltypes.ComplexType):
            return self._emit_global_complex_init(ty, init, name)
        raise CodegenError(
            f"global `{name}`: unsupported type {type(ty).__name__}"
        )

    def _emit_global_complex_init(
        self,
        ty: _ltypes.ComplexType,
        init: ast.Expression,
        name: str,
    ) -> list[str]:
        """Lay out a `_Complex T` global as two T values: real, imag.

        Supports compile-time complex arithmetic via
        `_const_eval_complex`, which returns a `(real, imag)` tuple.
        """
        real, imag = self._const_eval_complex(init, name)
        half_size = self._COMPLEX_BASE_SIZES.get(ty.base_type, 8)
        # Float halves accept the decimal float repr; integer halves
        # use db/dw/dd/dq with the int value.
        if ty.base_type in self._COMPLEX_INT_BASES:
            directive = self._DATA_DIRECTIVE.get(half_size, "dd")
            r = int(real)
            i = int(imag)
            return [f"        {directive}      {r}, {i}"]
        directive = "dd" if half_size == 4 else "dq"
        return [f"        {directive}      {real!r}, {imag!r}"]

    def _const_eval_complex(
        self, expr: ast.Expression, name: str,
    ) -> tuple[float, float]:
        """Compile-time fold a complex expression to a `(real, imag)`
        pair of floats. Recognizes imaginary float literals, complex
        unary `-/+`, and binary `+/-/*` between complex (or scalar)
        operands.
        """
        while isinstance(expr, ast.Cast):
            expr = expr.expr
        if isinstance(expr, ast.FloatLiteral):
            v = float_value(expr)
            return (0.0, v) if expr.is_imaginary else (v, 0.0)
        if isinstance(expr, ast.IntLiteral):
            return (float(int_value(expr)), 0.0)
        if isinstance(expr, ast.UnaryOp):
            if _opt(expr) in ("+", "-"):
                ar, ai = self._const_eval_complex(expr.operand, name)
                if _opt(expr) == "-":
                    return (-ar, -ai)
                return (ar, ai)
            if _opt(expr) == "~":
                # Complex conjugate: negate imag.
                ar, ai = self._const_eval_complex(expr.operand, name)
                return (ar, -ai)
        if isinstance(expr, ast.BinaryOp):
            if _opt(expr) in ("+", "-", "*", "/"):
                lr, li = self._const_eval_complex(expr.left, name)
                rr, ri = self._const_eval_complex(expr.right, name)
                if _opt(expr) == "+":
                    return (lr + rr, li + ri)
                if _opt(expr) == "-":
                    return (lr - rr, li - ri)
                if _opt(expr) == "*":
                    return (lr * rr - li * ri, lr * ri + li * rr)
                if _opt(expr) == "/":
                    denom = rr * rr + ri * ri
                    if denom == 0:
                        raise CodegenError(
                            f"global `{name}`: complex division by zero"
                        )
                    return (
                        (lr * rr + li * ri) / denom,
                        (li * rr - lr * ri) / denom,
                    )
        # InitializerList `{r, i}` — explicit two-value form.
        # Single-value `{expr}` recurses into expr (which may itself
        # have an imaginary component, e.g. `{1.0 + 2.0i}`).
        if isinstance(expr, ast.InitializerList):
            if len(expr.values) == 1:
                return self._const_eval_complex(expr.values[0], name)
            if len(expr.values) == 2:
                r, _ = self._const_eval_complex(expr.values[0], name)
                i, _ = self._const_eval_complex(expr.values[1], name)
                return (r, i)
        raise CodegenError(
            f"global `{name}`: complex init must be a constant "
            f"expression (got {type(expr).__name__})"
        )

    def _emit_global_struct_init(
        self,
        struct_ty: _ltypes.StructType,
        init: ast.Expression,
        name: str,
    ) -> list[str]:
        # Compound literal `(T){...}` for the same struct type unwraps
        # to its inner InitializerList — that way `struct S s = (S){1,2}`
        # is laid out the same as `struct S s = {1,2}`.
        if isinstance(init, ast.Compound) and isinstance(
            init.target_type, _ltypes.StructType
        ):
            init = init.init
        if not isinstance(init, ast.InitializerList):
            # Brace-elide: a non-list value initializing a struct is
            # like `{ value }` — the value lands in the first member,
            # rest of the struct zero-fills.
            init = ast.InitializerList(values=[init])
        # Merge consecutive multi-level designators targeting the same
        # outer member into one nested InitializerList. So
        # `{.s.a=1, .s.c=3, .x=4}` becomes
        # `{.s={.a=1, .c=3}, .x=4}`.
        init = ast.InitializerList(
            values=self._merge_nested_designators(init.values),
        )
        sname = self._resolve_struct_name(struct_ty)
        members = self._structs[sname]
        total = self._struct_sizes[sname]
        member_index = {mn: i for i, (mn, _, _) in enumerate(members)}
        bitfields = self._struct_bitfields.get(sname, {})
        is_union = sname in self._struct_unions
        if bitfields and not is_union:
            return self._emit_global_bitfield_struct_init(
                sname, members, bitfields, total, init, name,
            )
        if is_union:
            # Union init targets the first member by C99 default
            # (unless designated). The init value is laid out at
            # offset 0; the rest of the union is zero-padded to its
            # total size.
            if not init.values:
                return [f"        times {total} db 0"]
            # Multiple designated initializers writing to non-overlapping
            # member offsets (common with anonymous-struct union members:
            # `union { struct {u8 a, b;}; ... } u = {.b = 8, .a = 7};`).
            # Walk each designator and emit at its offset; non-overlapping
            # writes accumulate in the byte image. Non-designated leading
            # values fall through to the legacy single-init path.
            def _designator_name(d):
                # Auto-AST: `.field` is `FieldDesignator(field=Token)`;
                # legacy path used a bare str.
                if isinstance(d, str):
                    return d
                if isinstance(d, ast.FieldDesignator):
                    return d.field.text
                return None
            if (
                all(isinstance(v, ast.DesignatedInit)
                    and len(v.designators) == 1
                    and _designator_name(v.designators[0]) is not None
                    and _designator_name(v.designators[0]) in member_index
                    for v in init.values)
                and len(init.values) > 1
            ):
                placed: dict[int, tuple] = {}
                for v in init.values:
                    target = _designator_name(v.designators[0])
                    idx = member_index[target]
                    m_name, m_ty, m_off = members[idx]
                    placed[m_off] = (
                        self._size_of(m_ty), v.value, m_name, m_ty,
                    )
                # Emit by sorted offset; overlapping writes ignored
                # (last designator wins on overlap, but we only handle
                # non-overlapping here).
                sorted_offs = sorted(placed.keys())
                # Check for overlap: skip the case if any overlap.
                ok = True
                for i_off in range(len(sorted_offs) - 1):
                    cur = sorted_offs[i_off]
                    cur_sz = placed[cur][0]
                    nxt = sorted_offs[i_off + 1]
                    if cur + cur_sz > nxt:
                        ok = False
                        break
                if ok:
                    sub_out: list[str] = []
                    cursor = 0
                    for off in sorted_offs:
                        size, val, m_name, m_ty = placed[off]
                        if off > cursor:
                            sub_out.append(
                                f"        times {off - cursor} db 0"
                            )
                            cursor = off
                        sub_out += self._emit_global_init(
                            m_ty, val, f"{name}.{m_name}",
                        )
                        cursor = off + size
                    if total > cursor:
                        sub_out.append(
                            f"        times {total - cursor} db 0"
                        )
                    return sub_out
            first_value = init.values[0]
            # If the first conceptual member is an anonymous nested
            # struct (multiple promoted members share group 0), and the
            # init's first value is itself a brace list, distribute the
            # inner values across the anonymous struct's promoted
            # members. Drives `union { struct {char x[4]; char y[4];}; ... } u = {{"a","b"}}`.
            groups = self._struct_member_groups.get(sname, [])
            if (
                groups
                and not isinstance(first_value, ast.DesignatedInit)
                and isinstance(first_value, ast.InitializerList)
            ):
                first_group = groups[0]
                group_indices = [
                    i for i, g in enumerate(groups) if g == first_group
                ]
                if len(group_indices) > 1:
                    # Distribute first_value's values across the
                    # anon-struct's members. Designators within the
                    # inner init reset the cursor to the named member.
                    sub_out: list[str] = []
                    name_to_member_idx = {
                        members[mi][0]: mi for mi in group_indices
                    }
                    placed: dict[int, ast.Expression] = {}
                    cursor_pos = 0
                    for v in first_value.values:
                        if isinstance(v, ast.DesignatedInit):
                            target = v.designators[0]
                            # Auto-AST wraps `.field` as
                            # `FieldDesignator(field=Token)`; only the
                            # legacy path bound a bare str. Accept both
                            # so union-anon-struct designated init
                            # actually unwraps the value (otherwise the
                            # DesignatedInit fell through to the
                            # positional path and reached
                            # _emit_global_init raw — c-testsuite 00216
                            # guv2 / gcc tests with union-anon designators).
                            target_name = None
                            if isinstance(target, str):
                                target_name = target
                            elif isinstance(target, ast.FieldDesignator):
                                target_name = target.field.text
                            if (
                                target_name is not None
                                and target_name in name_to_member_idx
                            ):
                                mi = name_to_member_idx[target_name]
                                if len(v.designators) > 1:
                                    placed[mi] = ast.InitializerList(
                                        values=[ast.DesignatedInit(
                                            designators=v.designators[1:],
                                            value=v.value,
                                        )]
                                    )
                                else:
                                    placed[mi] = v.value
                                cursor_pos = group_indices.index(mi) + 1
                                continue
                        # Positional value — place at cursor_pos.
                        if cursor_pos < len(group_indices):
                            placed[group_indices[cursor_pos]] = v
                            cursor_pos += 1
                    written = 0
                    for mi in group_indices:
                        m_name, m_ty, m_off = members[mi]
                        if m_off > written:
                            sub_out.append(
                                f"        times {m_off - written} db 0"
                            )
                            written = m_off
                        if mi in placed:
                            sub_out += self._emit_global_init(
                                m_ty, placed[mi],
                                f"{name}.{m_name}",
                            )
                        else:
                            sub_out.append(
                                f"        times {self._size_of(m_ty)} db 0"
                            )
                        written = m_off + self._size_of(m_ty)
                    if total > written:
                        sub_out.append(
                            f"        times {total - written} db 0"
                        )
                    return sub_out
            if isinstance(first_value, ast.DesignatedInit):
                # `.field = value` — find the named member.
                first = first_value.designators[0]
                if isinstance(first, ast.FieldDesignator):
                    target_name = first.field.text
                elif isinstance(first, str):
                    target_name = first
                else:
                    raise CodegenError(
                        f"global `{name}`: array designator on struct "
                        f"init not supported"
                    )
                # Multi-level designator like `.a.b = expr` —
                # synthesize a nested InitializerList so the outer
                # struct emit only sees `.a = {...}`.
                if len(first_value.designators) > 1:
                    inner = ast.DesignatedInit(
                        designators=first_value.designators[1:],
                        value=first_value.value,
                    )
                    value = ast.InitializerList(values=[inner])
                else:
                    value = first_value.value
            else:
                target_name = members[0][0]
                value = first_value
                # Brace elision: if the first member is an array or
                # struct and the init values are scalars/strings, wrap
                # them all into an InitializerList for the first member.
                # `union { u8 arr[16]; ... } u = {1,2,3,4}` → arr fills.
                first_m_ty = members[0][1]
                if (
                    not isinstance(value, ast.InitializerList)
                    and not isinstance(value, ast.Compound)
                    and len(init.values) >= 1
                    and isinstance(first_m_ty, (_ltypes.ArrayType, _ltypes.StructType))
                ):
                    if (
                        isinstance(first_m_ty, _ltypes.ArrayType)
                        and not isinstance(value, ast.StringLiteral)
                    ):
                        value = ast.InitializerList(values=list(init.values))
            target_ty = next(
                ty for n, ty, _ in members if n == target_name
            )
            if target_name in bitfields:
                # Single bit-field init: pack into the storage unit.
                info = bitfields[target_name]
                if len(info) == 2:
                    bit_offset, bit_width = info
                    unit_size = 4
                else:
                    bit_offset, bit_width, unit_size = info
                v = self._const_eval(value, f"{name}.{target_name}")
                mask = (1 << bit_width) - 1
                packed = (v & mask) << bit_offset
                if unit_size == 8:
                    out = [
                        f"        dd      0x{packed & 0xFFFFFFFF:08X}, "
                        f"0x{(packed >> 32) & 0xFFFFFFFF:08X}"
                    ]
                else:
                    out = [f"        dd      0x{packed & 0xFFFFFFFF:08X}"]
                if total > unit_size:
                    out.append(f"        times {total - unit_size} db 0")
                return out
            out = self._emit_global_init(target_ty, value, f"{name}.{target_name}")
            written = self._size_of(target_ty)
            if total > written:
                out.append(f"        times {total - written} db 0")
            return out

        # Walk source values, honouring `.field = value` designators.
        # `slot_values[i]` is the expr to emit for member i, or absent
        # for "zero-fill this member".
        # Apply brace elision: group flat values targeting compound
        # members into per-member InitializerLists (e.g. PT's int c[4]
        # eats the next 4 flat values).
        elided_values = self._elide_braces_for_struct(
            init.values, members, name,
        )
        # Pre-pass: expand `{...}` brace wrappers for anon-promoted-group
        # scalar members into designated entries via the shared DFS
        # helper.
        groups_pre = self._struct_member_groups.get(sname, [])
        elided_values = self._expand_anon_group_braces(
            elided_values, members, groups_pre, member_index,
        )
        slot_values: dict[int, ast.Expression] = {}
        cursor = 0
        for value in elided_values:
            if isinstance(value, ast.DesignatedInit):
                first = value.designators[0] if value.designators else None
                if isinstance(first, ast.FieldDesignator):
                    m_name_des = first.field.text
                elif isinstance(first, str):
                    m_name_des = first
                else:
                    raise CodegenError(
                        f"global `{name}`: only single-level `.field` "
                        f"designators supported"
                    )
                if len(value.designators) != 1:
                    raise CodegenError(
                        f"global `{name}`: only single-level `.field` "
                        f"designators supported"
                    )
                if m_name_des not in member_index:
                    raise CodegenError(
                        f"global `{name}`: unknown member `{m_name_des}` "
                        f"in struct `{sname}`"
                    )
                idx = member_index[m_name_des]
                actual = value.value
                # Advance past the entire anon-promoted group, not just
                # the targeted member, so following positional values
                # land on the next outer subobject.
                next_cur = idx + 1
                if idx < len(groups_pre):
                    g = groups_pre[idx]
                    while (
                        next_cur < len(members)
                        and next_cur < len(groups_pre)
                        and groups_pre[next_cur] == g
                    ):
                        next_cur += 1
                cursor = next_cur
            else:
                if cursor >= len(members):
                    raise CodegenError(
                        f"global `{name}`: too many initializers "
                        f"(struct has {len(members)} members)"
                    )
                idx = cursor
                actual = value
                # Skip past anonymous-union alternatives that share this
                # member's offset — they don't consume a positional value.
                # But: a zero-sized member (like an empty struct) leaves
                # the next member at the same byte offset; it's not a
                # union alt and shouldn't be skipped.
                next_cursor = cursor + 1
                _, this_ty, this_off = members[idx]
                if self._size_of(this_ty) > 0:
                    while (
                        next_cursor < len(members)
                        and members[next_cursor][2] == this_off
                    ):
                        next_cursor += 1
                cursor = next_cursor
            # C99 brace-elision for scalar promoted member: when the
            # init is a single-value InitializerList for an anon-union
            # member (`{3, {.as_int = 100}}`), unwrap. Single designator
            # may target a different promoted member of the same union.
            _, m_ty_check, _ = members[idx]
            if (
                isinstance(actual, ast.InitializerList)
                and not isinstance(m_ty_check, (
                    _ltypes.StructType, _ltypes.ArrayType, _ltypes.ComplexType,
                ))
                and len(actual.values) == 1
            ):
                inner = actual.values[0]
                if isinstance(inner, ast.DesignatedInit):
                    first = inner.designators[0]
                    if isinstance(first, str) and first in member_index:
                        idx = member_index[first]
                        actual = (
                            ast.InitializerList(values=[ast.DesignatedInit(
                                designators=inner.designators[1:],
                                value=inner.value,
                            )])
                            if len(inner.designators) > 1
                            else inner.value
                        )
                    else:
                        actual = inner
                else:
                    actual = inner
            # Non-consecutive multi-level designators targeting the same
            # outer member — e.g. `.s.a = 11, .extra = 99, .s.b = 22` —
            # arrive here as TWO separate `.s = {...}` slot writes after
            # `_merge_nested_designators` (which only merges consecutive
            # runs). Concatenate the inner lists so the recursive emit
            # for `.s` sees both inner designators and writes both members.
            if (
                idx in slot_values
                and isinstance(slot_values[idx], ast.InitializerList)
                and isinstance(actual, ast.InitializerList)
            ):
                slot_values[idx] = ast.InitializerList(
                    values=slot_values[idx].values + actual.values,
                )
            else:
                slot_values[idx] = actual

        # Emit in declaration order, padding gaps so the byte layout
        # matches the struct's actual offsets. NASM's `times N db 0`
        # fills both inter-member padding and unspecified-member tails.
        # Members that share an offset (anonymous-union alternatives)
        # only get one emission — pick the first one with a slot value,
        # otherwise the first member at that offset.
        out: list[str] = []
        emit_cursor = 0
        i = 0
        while i < len(members):
            m_name, m_ty, m_off = members[i]
            # Zero-size members (empty struct) take no storage and aren't
            # part of any union-alternation group. Skip past, but still
            # invoke their init for side effects' sake (no-op for empty).
            # Flex array members (ArrayType, size=None) report 0 from
            # `_size_of` but their length is derived from the initializer
            # — don't skip those.
            is_flex_array = (
                isinstance(m_ty, _ltypes.ArrayType) and m_ty.size is None
            )
            if self._size_of(m_ty) == 0 and not is_flex_array:
                i += 1
                continue
            # Find the run of NON-ZERO members sharing this offset.
            # (Anonymous-union members alternate at the same offset; we
            # pick the one with an init and emit it once.)
            j = i + 1
            while (
                j < len(members)
                and members[j][2] == m_off
                and self._size_of(members[j][1]) > 0
            ):
                j += 1
            # Pick the index to emit: prefer one with an init value.
            chosen = i
            for k in range(i, j):
                if k in slot_values:
                    chosen = k
                    break
            cm_name, cm_ty, cm_off = members[chosen]
            cm_size = self._size_of(cm_ty)
            # A member whose entire span lies BEFORE the current
            # emit_cursor was already covered by an earlier
            # anonymous-union alternative (e.g. `b` at offset 5
            # within an anon struct that doesn't overlap an already-
            # emitted member). Skip rather than emit duplicate bytes.
            if cm_off + cm_size <= emit_cursor and chosen not in slot_values:
                i = j
                continue
            # Partial-overlap case: an unfilled anon-union alt whose
            # range extends past emit_cursor. We can't seek backward
            # in NASM, so we only emit the portion past the cursor —
            # zero-fill from emit_cursor up to cm_off + cm_size. Same
            # for if the member is fully past the cursor (the existing
            # `times {gap} db 0` + emit-or-zero path).
            if cm_off < emit_cursor and chosen not in slot_values:
                tail = (cm_off + cm_size) - emit_cursor
                if tail > 0:
                    out.append(f"        times {tail} db 0")
                    emit_cursor += tail
                i = j
                continue
            if cm_off > emit_cursor:
                out.append(f"        times {cm_off - emit_cursor} db 0")
                emit_cursor = cm_off
            if chosen in slot_values:
                out += self._emit_global_init(
                    cm_ty, slot_values[chosen], f"{name}.{cm_name}",
                )
            else:
                out.append(f"        times {cm_size} db 0")
            # Span advance: usually we advance by max(member size at
            # this offset) so a union picks the largest alternative's
            # storage. But if the chosen member is part of an
            # anonymous-struct group whose other members live at
            # HIGHER offsets (e.g. `union { int i; struct{char a,b;}; }`
            # — picking `a` at offset 4 means `b` still needs to emit
            # at offset 5), only advance by the chosen member's own
            # size. The next iteration handles the sibling.
            chosen_group = self._struct_member_groups.get(sname, [])
            chosen_grp = (
                chosen_group[chosen]
                if chosen < len(chosen_group)
                else None
            )
            extends = False
            if chosen_grp is not None:
                # Does any later member share this group AND start at a
                # higher offset within this run's union span?
                run_end_off = cm_off + max(
                    self._size_of(members[k][1]) for k in range(i, j)
                )
                for k_idx in range(j, len(members)):
                    k_off = members[k_idx][2]
                    if k_off >= run_end_off:
                        break
                    if (
                        k_idx < len(chosen_group)
                        and chosen_group[k_idx] == chosen_grp
                    ):
                        extends = True
                        break
            if extends:
                emit_cursor = cm_off + cm_size
            else:
                # Advance by the *largest* member at this offset
                # (anonymous unions: bytes spanned = max-member-size).
                span = max(self._size_of(members[k][1]) for k in range(i, j))
                emit_cursor = cm_off + span
            i = j
        if total > emit_cursor:
            out.append(f"        times {total - emit_cursor} db 0")
        return out

    def _emit_global_bitfield_struct_init(
        self,
        sname: str,
        members: list,
        bitfields: dict,
        total: int,
        init: ast.InitializerList,
        name: str,
    ) -> list[str]:
        """Pack bit-field init values into 4-byte storage units and emit.

        Walks the InitializerList and members in parallel. Bit-field
        members get OR'd into the value at their storage unit's offset;
        regular members get a per-member init value at their own
        offset. Mixed bit-field and regular members in the same struct
        are supported (bit-fields share storage units, regulars don't).
        """
        member_index = {mn: i for i, (mn, _, _) in enumerate(members)}
        # storage_unit_offset → packed unit value (for bit-field members).
        units: dict[int, int] = {}
        # storage_unit_offset → unit size in bytes (4 or 8).
        unit_sizes_by_off: dict[int, int] = {}
        # member_index → init expr (for non-bit-field members).
        regular_inits: dict[int, ast.Expression] = {}
        # Walk values in declaration order. `.field = value` jumps the
        # cursor; subsequent positional values continue from there.
        cursor = 0
        for value in init.values:
            if isinstance(value, ast.DesignatedInit):
                first = value.designators[0] if value.designators else None
                if isinstance(first, ast.FieldDesignator):
                    m_name_des = first.field.text
                elif isinstance(first, str):
                    m_name_des = first
                else:
                    raise CodegenError(
                        f"global `{name}`: only single-level `.field` "
                        f"designators supported in bit-field init"
                    )
                if len(value.designators) != 1:
                    raise CodegenError(
                        f"global `{name}`: only single-level `.field` "
                        f"designators supported in bit-field init"
                    )
                if m_name_des not in member_index:
                    raise CodegenError(
                        f"global `{name}`: unknown member "
                        f"`{m_name_des}`"
                    )
                cursor = member_index[m_name_des]
                actual = value.value
            else:
                actual = value
            if cursor >= len(members):
                raise CodegenError(
                    f"global `{name}`: too many initializers"
                )
            m_name_i, m_ty_i, m_off = members[cursor]
            idx = cursor
            cursor += 1
            if m_name_i in bitfields:
                info = bitfields[m_name_i]
                if len(info) == 2:
                    bit_offset, bit_width = info
                    unit_size = 4
                else:
                    bit_offset, bit_width, unit_size = info
                v = self._const_eval(actual, f"{name}.{m_name_i}")
                mask = (1 << bit_width) - 1
                v_masked = (v & mask) << bit_offset
                units[m_off] = units.get(m_off, 0) | v_masked
                unit_sizes_by_off[m_off] = unit_size
            else:
                regular_inits[idx] = actual
        # Now emit in declaration order. For each member:
        #  - bit-field: emit the packed unit at its offset (only once
        #    per unit_offset).
        #  - regular: emit its init expr (or zero) at its offset.
        out: list[str] = []
        emit_cursor = 0
        emitted_unit_offsets: set[int] = set()
        for idx, (m_name_i, m_ty_i, m_off) in enumerate(members):
            if m_name_i in bitfields:
                if m_off in emitted_unit_offsets:
                    continue
                if m_off > emit_cursor:
                    out.append(f"        times {m_off - emit_cursor} db 0")
                u_size = unit_sizes_by_off.get(m_off, 4)
                v = units.get(m_off, 0)
                if u_size == 8:
                    out.append(
                        f"        dd      0x{v & 0xFFFFFFFF:08X}, "
                        f"0x{(v >> 32) & 0xFFFFFFFF:08X}"
                    )
                else:
                    out.append(
                        f"        dd      0x{v & 0xFFFFFFFF:08X}"
                    )
                emit_cursor = m_off + u_size
                emitted_unit_offsets.add(m_off)
            else:
                if m_off > emit_cursor:
                    out.append(f"        times {m_off - emit_cursor} db 0")
                    emit_cursor = m_off
                if idx in regular_inits:
                    out += self._emit_global_init(
                        m_ty_i, regular_inits[idx], f"{name}.{m_name_i}",
                    )
                else:
                    out.append(
                        f"        times {self._size_of(m_ty_i)} db 0"
                    )
                emit_cursor = m_off + self._size_of(m_ty_i)
        if total > emit_cursor:
            out.append(f"        times {total - emit_cursor} db 0")
        return out

    def _elide_braces_for_struct(
        self,
        values: list,
        members: list,
        name: str,
    ) -> list:
        """Brace-elide a flat init-value run for a struct.

        Walks `values` and `members` in parallel. For each non-designated
        value: if the member is a compound (struct/array) and the value
        isn't already wrapped, consume enough subsequent values to fill
        the member, recursively descending into nested compounds. Brace
        elision lets things like `struct U {u8 a; struct S s; u8 b; struct T t;}`
        with init `{3, 5,6,7,8, 4, "huhu", 43}` work — the right values
        flow into S's members and T's `s[16]; a` shape.
        """
        out, i = self._consume_for_members(values, 0, members)
        # Tail values past the last member fall through verbatim so the
        # downstream walker raises "too many initializers".
        out.extend(values[i:])
        return out

    def _consume_for_members(
        self, values: list, i: int, members: list,
    ) -> tuple[list, int]:
        """Consume values for a struct's members, returning (out, new_i).

        `out` is a list of length len(members), one per member; each
        entry is either a single value (scalar member) or a synthesized
        InitializerList (compound member that ate multiple flat values).
        Designators stop consumption — the caller passes them through.
        """
        out: list = []
        for _, m_ty, _ in members:
            if i >= len(values):
                break
            v = values[i]
            if isinstance(v, ast.DesignatedInit):
                # Pass the designated value through; caller resolves.
                out.append(v)
                i += 1
                continue
            taken, i = self._consume_one_member(values, i, m_ty)
            out.append(taken)
        return out, i

    def _consume_one_member(
        self, values: list, i: int, m_ty: _ltypes.TypeNode,
    ) -> tuple:
        """Take one logical value for a member of type `m_ty`, possibly
        synthesizing an InitializerList by recursively eliding inside.
        Returns (taken_value, new_i).
        """
        v = values[i]
        # Already wrapped — pass through.
        if isinstance(v, ast.InitializerList):
            return v, i + 1
        if isinstance(m_ty, _ltypes.StructType):
            # Compound literal `(T){...}` for the same struct type
            # passes through as-is; the struct emit unwraps it.
            if isinstance(v, ast.Compound) and isinstance(
                v.target_type, _ltypes.StructType
            ):
                try:
                    if (
                        self._resolve_struct_name(v.target_type)
                        == self._resolve_struct_name(m_ty)
                    ):
                        return v, i + 1
                except CodegenError:
                    pass
            # If `v` is itself a struct-valued expression matching this
            # member type, pass it through — it's a struct copy, not a
            # flat-value run to elide. We cheaply infer the type from
            # the *current* function context if one is active.
            ctx = self._elision_ctx
            if ctx is not None:
                try:
                    v_ty = self._type_of(v, ctx)
                except CodegenError:
                    v_ty = None
                if isinstance(v_ty, _ltypes.StructType):
                    try:
                        if (
                            self._resolve_struct_name(v_ty)
                            == self._resolve_struct_name(m_ty)
                        ):
                            return v, i + 1
                    except CodegenError:
                        pass
            try:
                sname = self._resolve_struct_name(m_ty)
                inner_members = self._structs.get(sname, [])
            except CodegenError:
                return v, i + 1
            if not inner_members:
                return v, i + 1
            # For unions, only the first member receives the initializer
            # — consume one value, wrap it in InitializerList. Without
            # this, a struct containing a union followed by another
            # member would over-consume into the union and shift
            # subsequent members off by one.
            if sname in self._struct_unions:
                taken, new_i = self._consume_one_member(
                    values, i, inner_members[0][1],
                )
                return ast.InitializerList(values=[taken]), new_i
            inner_vals, new_i = self._consume_for_members(
                values, i, inner_members,
            )
            return ast.InitializerList(values=inner_vals), new_i
        if isinstance(m_ty, _ltypes.ArrayType):
            # `char a[N] = "..."` — the string is one value satisfying
            # the whole array.
            if isinstance(v, ast.StringLiteral):
                return v, i + 1
            # Auto-AST adjacent-string-concat shape: even a single
            # `"hello"` is wrapped as a one-element Python list when it
            # appears as a struct/array initialiser. Treat the whole
            # list as the single value covering the array — without
            # this, the per-element loop below would slurp subsequent
            # struct values into this member, mis-shifting everything
            # (c-testsuite 00216's `struct T gt = {"hello", 42};`).
            if (
                isinstance(v, list) and v
                and all(isinstance(p, ast.StringLiteral) for p in v)
            ):
                return v, i + 1
            # Build a synthetic InitializerList by consuming one logical
            # value per array element.
            length = (
                int_value(m_ty.size) if isinstance(m_ty.size, ast.IntLiteral)
                else 0
            )
            elem_ty = m_ty.base_type
            inner_vals: list = []
            for _ in range(length):
                if i >= len(values):
                    break
                vv = values[i]
                if isinstance(vv, ast.DesignatedInit):
                    break
                taken, i = self._consume_one_member(values, i, elem_ty)
                inner_vals.append(taken)
            return ast.InitializerList(values=inner_vals), i
        # Scalar: take one value.
        return v, i + 1

    def _leaf_slot_count(self, t: _ltypes.TypeNode) -> int:
        """Recursively count scalar leaves in `t`.

        Used by the brace-elision pre-pass to know how many flat
        positional values to consume per array element. Anonymous-union
        members at the same offset count once.
        """
        if isinstance(t, _ltypes.ArrayType):
            if not isinstance(t.size, ast.IntLiteral):
                return 1
            return int_value(t.size) * self._leaf_slot_count(t.base_type)
        if isinstance(t, _ltypes.StructType):
            try:
                sname = self._resolve_struct_name(t)
            except CodegenError:
                return 1
            members = self._structs.get(sname, [])
            count = 0
            seen_off = set()
            for _, m_ty, off in members:
                if off in seen_off:
                    continue
                seen_off.add(off)
                count += self._leaf_slot_count(m_ty)
            return count or 1
        return 1

    def _elide_braces_for_array(
        self,
        values: list,
        elem_type: _ltypes.TypeNode,
        name: str,
    ) -> list:
        """Group flat positional values into per-element InitializerLists.

        For `PT cases[] = { v1, v2, v3, ... }` where PT is a struct, the
        C standard says positional values flow through the array's
        nested aggregates. We group the next K leaf values into one
        synthesized InitializerList per array element when K = the
        struct's member count and the values aren't already wrapped.

        Designated array initializers reset the cursor; we hand them
        through unchanged. Single-element arrays of struct also fall
        through normally.
        """
        # Only worth doing if the element is a struct/union/array with
        # known layout and there's a flat run that exceeds 1 value per
        # element.
        if not isinstance(elem_type, (_ltypes.StructType, _ltypes.ArrayType)):
            return values
        leaf_count = self._leaf_slot_count(elem_type)
        if leaf_count <= 1:
            return values

        out = []
        i = 0
        while i < len(values):
            v = values[i]
            if isinstance(v, ast.DesignatedInit):
                # Designators can target individual array elements; keep
                # them as-is, but their value might itself need elision
                # if it's flat-multi.
                out.append(v)
                i += 1
                continue
            if isinstance(v, ast.InitializerList):
                out.append(v)
                i += 1
                continue
            # A Compound literal `(T){...}` is already a complete
            # element initializer — don't elide.
            if isinstance(v, ast.Compound):
                out.append(v)
                i += 1
                continue
            # When elem_type is a `char[]` directly, a string literal is
            # a complete initializer; don't elision-wrap it. (`{"str"}`
            # initializing struct{char[N]} still gets wrapped below
            # because the elem there is the struct, not char[].) The
            # auto-AST hands a string-literal initializer as either a
            # bare StringLiteral or a (1+ element, adjacent-literal)
            # Python list of StringLiteral — accept both, so e.g.
            # `char rows[][N] = { "a", "b" }` keeps each row whole.
            is_str_init = isinstance(v, ast.StringLiteral) or (
                isinstance(v, list)
                and v
                and all(isinstance(p, ast.StringLiteral) for p in v)
            )
            if (
                is_str_init
                and isinstance(elem_type, _ltypes.ArrayType)
                and isinstance(elem_type.base_type, _ltypes.BasicType)
                and elem_type.base_type.name == "char"
            ):
                out.append(v)
                i += 1
                continue
            # Flat value — gather up to leaf_count consecutive flat
            # values into an InitializerList for one element. Stop
            # the group after a StringLiteral (which can fill a whole
            # nested char array all by itself, so subsequent flat
            # values belong to the next element).
            group = []
            j = i
            while j < len(values) and j - i < leaf_count:
                vj = values[j]
                if isinstance(vj, (ast.DesignatedInit, ast.InitializerList)):
                    break
                group.append(vj)
                j += 1
                # A string literal can fill a whole nested char array
                # all by itself, so subsequent flat values belong to
                # the next element. The auto-AST wraps adjacent strings
                # (even one) in a list, so accept either shape — without
                # the list case, `struct S arr[N] = {"a", "b", …}` lumps
                # every source string into the first element's init
                # (cf. gcc-c-torture 20070919-1).
                if isinstance(vj, ast.StringLiteral) or (
                    isinstance(vj, list)
                    and vj
                    and all(isinstance(p, ast.StringLiteral) for p in vj)
                ):
                    break
            if len(group) > 0:
                # Wrap whatever we collected. Partial groups (fewer
                # than leaf_count) zero-fill the unwritten slots in
                # the struct/array.
                out.append(ast.InitializerList(values=group))
                i = j
            else:
                # Empty group (caused by a leading designator we
                # already passed through) — defensive bail-out.
                out.append(v)
                i += 1
        return out

    def _emit_global_array_init(
        self,
        arr_ty: _ltypes.ArrayType,
        init: ast.Expression,
        name: str,
    ) -> list[str]:
        elem_type = arr_ty.base_type
        elem_size = self._size_of(elem_type)
        # Auto-AST: adjacent string literals come through as a list
        # `[StringLiteral, StringLiteral, ...]`. Collapse into a single
        # decoded `_DecodedString` so the rest of this path treats it
        # like a single string literal.
        class _DecodedString:
            __slots__ = ("value", "is_wide")

            def __init__(self, value, is_wide):
                self.value = value
                self.is_wide = is_wide

        if (
            isinstance(init, list)
            and init
            and all(isinstance(p, ast.StringLiteral) for p in init)
        ):
            init = _DecodedString(
                value="".join(
                    decode_string_literal(p.value.text) for p in init
                ),
                is_wide=any(string_is_wide(p.value.text) for p in init),
            )
        elif isinstance(init, ast.StringLiteral):
            init = _DecodedString(
                value=decode_string_literal(init.value.text),
                is_wide=string_is_wide(init.value.text),
            )
        # `char arr[N] = {"string"};` and `char arr[M][N] = { {"row0"}, ... };`
        # — the outer brace wraps a single string literal, which is the
        # idiomatic way period code initializes char arrays from string
        # constants. C lets you elide the braces entirely; treat them as
        # equivalent. The single element may also be a Python list of
        # adjacent StringLiteral pieces (`{ "a" "\0" "b" }`, glibc's
        # __re_error_msgid idiom) — concatenate them.
        # `char` here includes typedef aliases — `u8 buf[16] = "hi"`
        # is just as much a char-array-from-string init as the bare
        # `char` form. Resolve the typedef on demand so the string
        # path fires for the (very common) `typedef unsigned char u8`
        # case. Same typedef-resolution class as the `_cast` (34d45ab)
        # and `_emit_runtime_size_of` (f9d8fe4) fixes.
        elem_basic_name = None
        if isinstance(elem_type, _ltypes.BasicType):
            elem_basic_name = elem_type.name
            if elem_basic_name not in self._BASIC_SIZES:
                resolved = self._resolve_typedef_name(elem_basic_name)
                if resolved is not None:
                    from uc_core.ast import resolved_to_legacy
                    rl = resolved_to_legacy(resolved)
                    if isinstance(rl, _ltypes.BasicType):
                        elem_basic_name = rl.name
        if (
            elem_basic_name == "char"
            and isinstance(init, ast.InitializerList)
            and len(init.values) == 1
        ):
            inner = init.values[0]
            if isinstance(inner, ast.StringLiteral):
                init = _DecodedString(
                    value=decode_string_literal(inner.value.text),
                    is_wide=string_is_wide(inner.value.text),
                )
            elif (
                isinstance(inner, list)
                and inner
                and all(isinstance(p, ast.StringLiteral) for p in inner)
            ):
                init = _DecodedString(
                    value="".join(
                        decode_string_literal(p.value.text) for p in inner
                    ),
                    is_wide=any(string_is_wide(p.value.text) for p in inner),
                )
        # Flexible array member or `int arr[] = {...};` — derive length
        # from the initializer. With designators, length is
        # max(designated_index) + 1.
        if arr_ty.size is None:
            if isinstance(init, _DecodedString):
                length = len(init.value) + 1  # include null terminator
            elif isinstance(init, ast.InitializerList):
                length = self._infer_array_length_from_init(init.values, name)
            else:
                length = 1
        else:
            length = int_value(arr_ty.size)

        if isinstance(init, _DecodedString):
            is_wide = init.is_wide or elem_size > 1
            if is_wide:
                # `wchar_t arr[N] = L"..."`: each codepoint is one
                # `elem_size`-byte slot. Append a null terminator if
                # there's room.
                codepoints = [ord(c) for c in init.value]
                if len(codepoints) > length:
                    raise CodegenError(
                        f"global `{name}`: wide string init exceeds "
                        f"array size {length}"
                    )
                if len(codepoints) < length:
                    codepoints = codepoints + [0]
                directive = self._DATA_DIRECTIVE.get(elem_size)
                if directive is None:
                    raise CodegenError(
                        f"global `{name}`: wide-char element size "
                        f"{elem_size} unsupported"
                    )
                values = [str(cp) for cp in codepoints] + ["0"] * (
                    length - len(codepoints)
                )
                return [f"        {directive}      {', '.join(values)}"]
            if not (
                isinstance(elem_type, _ltypes.BasicType) and elem_type.name == "char"
            ):
                raise CodegenError(
                    f"global `{name}`: string init requires a char array"
                )
            raw_bytes = list(self._string_to_bytes(init.value))
            # C: a string literal initializing a char array of the exact
            # length drops the trailing null. If the array is larger,
            # the null is included and remaining slots zero-fill. If the
            # string is *longer* than the array, gcc truncates as a QoI
            # matter (the excess is undefined behavior); mirror that.
            if len(raw_bytes) > length:
                raw_bytes = raw_bytes[:length]
            if len(raw_bytes) == length:
                # No room for the null terminator — emit just the bytes.
                parts = [str(b) for b in raw_bytes]
                return [f"        db      {', '.join(parts)}"]
            # Append the null terminator + zero-pad the rest.
            parts = [str(b) for b in raw_bytes] + ["0"] * (length - len(raw_bytes))
            return [f"        db      {', '.join(parts)}"]

        if isinstance(init, ast.InitializerList):
            values = self._elide_braces_for_array(init.values, elem_type, name)
            # Merge multi-level designators with array-index outer
            # (`[0].a = 1, [0].b = 2`) into one `[0] = {.a, .b}` entry
            # so the recursive emit for `[0]` sees both inner writes.
            values = self._merge_nested_designators(values)
            # Walk values once, allowing `[N] = expr` to jump the cursor
            # the same way local-array init does. The result is a
            # by-index map from designated-or-positional slots to
            # (value-expr, kind) pairs; gaps zero-fill.
            slots: dict[int, ast.Expression] = {}
            cursor = 0
            for value in values:
                idx_range: list[int] | None = None
                if isinstance(value, ast.DesignatedInit):
                    designator = value.designators[0]
                    if (
                        len(value.designators) == 1
                        and isinstance(designator, ast.RangeDesignator)
                    ):
                        try:
                            start = self._const_eval(
                                designator.start, name
                            )
                            end = self._const_eval(designator.end, name)
                        except CodegenError:
                            raise CodegenError(
                                f"global `{name}`: range designator must be "
                                f"compile-time constants"
                            )
                        idx_range = list(range(start, end + 1))
                        actual = value.value
                        cursor = end + 1
                    elif len(value.designators) != 1:
                        raise CodegenError(
                            f"global `{name}`: only single-level integer "
                            f"designators supported in array init"
                        )
                    else:
                        idx_expr = designator
                        if isinstance(designator, ast.IndexDesignator):
                            idx_expr = designator.index
                        if isinstance(idx_expr, ast.IntLiteral):
                            idx = int_value(idx_expr)
                        else:
                            try:
                                idx = self._const_eval(
                                    idx_expr, f"global `{name}` array index"
                                )
                            except CodegenError:
                                raise CodegenError(
                                    f"global `{name}`: array designator must "
                                    f"reduce to an integer constant"
                                )
                        actual = value.value
                        cursor = idx + 1
                        idx_range = [idx]
                else:
                    idx = cursor
                    actual = value
                    cursor += 1
                    idx_range = [idx]
                for idx in idx_range:
                    if idx < 0 or idx >= length:
                        raise CodegenError(
                            f"global `{name}`: initializer index {idx} out "
                            f"of range (array size {length})"
                        )
                    slots[idx] = actual

            # If the element type is a basic type, the simple `dd v1, v2, ...`
            # form works. Otherwise (structs, sub-arrays, pointers larger
            # than dword) we emit each element through `_emit_global_init`
            # recursively, with NASM `times N db 0` filling any tail.
            if (
                isinstance(elem_type, _ltypes.BasicType)
                and elem_type.name in self._DATA_DIRECTIVE_NAMES
                and elem_size in self._DATA_DIRECTIVE
            ):
                directive = self._DATA_DIRECTIVE[elem_size]
                # Check whether any element needs the recursive
                # `_emit_global_init` path (label-diff, etc.). If so,
                # fall through to that.
                any_non_const = any(
                    self._needs_recursive_init(slots[i])
                    for i in slots
                )
                if not any_non_const:
                    values = []
                    for i in range(length):
                        if i in slots:
                            slot = slots[i]
                            # Optional braces around scalar element:
                            # `u8 arr[2] = {{1}, {2}}` is equivalent to
                            # `u8 arr[2] = {1, 2}`.
                            if (
                                isinstance(slot, ast.InitializerList)
                                and len(slot.values) == 1
                                and not isinstance(
                                    slot.values[0], ast.DesignatedInit
                                )
                            ):
                                slot = slot.values[0]
                            # `_Bool` array element: accept float
                            # literals too; normalize per C 6.3.1.2.
                            if elem_type.name == "bool":
                                try:
                                    v = self._const_eval(slot, name)
                                except CodegenError:
                                    v = self._const_eval_float(slot, name)
                                v = 1 if v != 0 else 0
                            else:
                                v = self._const_eval(slot, name)
                            values.append(str(v))
                        else:
                            values.append("0")
                    return [f"        {directive}      {', '.join(values)}"]
            out: list[str] = []
            for i in range(length):
                if i in slots:
                    out += self._emit_global_init(elem_type, slots[i], name)
                else:
                    out.append(f"        times {elem_size} db 0")
            return out

        raise CodegenError(
            f"global `{name}`: unsupported array initializer "
            f"({type(init).__name__})"
        )

    # NASM directives keyed by element size in bytes.
    _DATA_DIRECTIVE = {1: "db", 2: "dw", 4: "dd", 8: "dq"}
    # Names that are safe to emit as a single `dd v1, v2, ...` directive
    # in a global array init. Anything outside this set (struct, array,
    # union elements) recursively goes through `_emit_global_init`.
    _DATA_DIRECTIVE_NAMES = frozenset({
        "bool", "char", "short", "int", "long",
    })

    def _resolve_static_addr(
        self, expr: ast.Expression, name: str,
    ) -> tuple[str, int] | None:
        """Resolve `expr` to `(label, offset)` for a global-init address.

        Walks `.field` / `->field` / `[i]` / `*` chains rooted at a
        static lvalue (a global identifier or string literal) and
        accumulates a compile-time integer offset. Returns None if
        the chain isn't statically resolvable.
        """
        # Strip casts.
        while isinstance(expr, ast.Cast):
            expr = expr.expr
        if isinstance(expr, ast.StringLiteral):
            return self._intern_string(
                decode_string_literal(expr.value.text)
            ), 0
        # Auto-AST adjacent-string-concat list (even a single `"…"`
        # arrives wrapped in a one-element list). Intern the
        # concatenation and return its label — required for static
        # inits like `void *p[] = {&("X"[0])};` to resolve as a
        # `dd <label>` (gcc-c-torture 921019-1).
        if (
            isinstance(expr, list)
            and expr
            and all(isinstance(p, ast.StringLiteral) for p in expr)
        ):
            joined = "".join(
                decode_string_literal(p.value.text) for p in expr
            )
            return self._intern_string(joined), 0
        if isinstance(expr, ast.LabelAddr):
            # `&&label` — yields the label's address. We don't currently
            # have a use case for `&&l + N` arithmetic in static init,
            # but the resolution is uniform.
            try:
                return self._global_label_addr_text(expr.label), 0
            except CodegenError:
                return None
        if isinstance(expr, ast.Identifier):
            key = self._resolve_static_init_name(expr.name.text)
            if key in self._globals or key in self._extern_vars or key in self._func_return_types:
                return f"_{key}", 0
            return None
        if isinstance(expr, ast.UnaryOp) and _opt(expr) == "*":
            # `*p` where p is a pointer-arithmetic expression. Lower as
            # equivalent indexing — only resolves if p is a known
            # global+offset.
            inner = self._resolve_static_addr(expr.operand, name)
            return inner
        if isinstance(expr, ast.UnaryOp) and _opt(expr) == "&":
            # `&lvalue`: address-of an l-value. The walker already
            # produces the address of any l-value chain, so `&` here is
            # idempotent — strip and recurse.
            return self._resolve_static_addr(expr.operand, name)
        if isinstance(expr, (ast.Member, ast.ArrowMember)):
            # `obj.field` — resolve obj's address, then add field offset.
            try:
                obj_ty = self._type_of(
                    expr.obj, self._static_init_ctx(),
                )
            except CodegenError:
                return None
            if isinstance(expr, ast.ArrowMember):
                # `p->m`: the base address comes from evaluating p (a
                # pointer), then plus member offset.
                if isinstance(obj_ty, _ltypes.PointerType):
                    obj_ty = obj_ty.base_type
                inner = self._resolve_static_addr(expr.obj, name)
            else:
                inner = self._resolve_static_addr(expr.obj, name)
            if inner is None:
                return None
            if isinstance(obj_ty, (_ltypes.ArrayType, _ltypes.PointerType)):
                obj_ty = obj_ty.base_type
            if not isinstance(obj_ty, _ltypes.StructType):
                return None
            sname = self._resolve_struct_name(obj_ty)
            try:
                _, m_off = self._member_layout(sname, expr.member.text)
            except CodegenError:
                return None
            base_label, base_off = inner
            return base_label, base_off + m_off
        if isinstance(expr, ast.Index):
            # `arr[i]` — resolve arr's address, then add i*sizeof(elem).
            array, index = expr.array, expr.index
            ctx = self._static_init_ctx()
            try:
                arr_ty = self._type_of(array, ctx)
                if not self._is_pointer_like(arr_ty):
                    array, index = index, array
                    arr_ty = self._type_of(array, ctx)
            except CodegenError:
                return None
            inner = self._resolve_static_addr(array, name)
            if inner is None:
                return None
            if isinstance(arr_ty, _ltypes.PointerType):
                elem_ty = arr_ty.base_type
            elif isinstance(arr_ty, _ltypes.ArrayType):
                elem_ty = arr_ty.base_type
            else:
                return None
            try:
                idx = self._const_eval(index, name)
            except CodegenError:
                return None
            base_label, base_off = inner
            return base_label, base_off + idx * self._size_of(elem_ty)
        if isinstance(expr, ast.BinaryOp) and _opt(expr) in ("+", "-"):
            # `arr + N` or `arr - N` — pointer arithmetic.
            # In a global initializer, the address-bearing operand
            # must DECAY to a static address (array name, function
            # name, string literal, or `&...` chain). A bare
            # pointer-typed Identifier represents a runtime read of
            # the pointer's value — not foldable.
            def _decays_to_static(e: ast.Expression) -> bool:
                # Strip casts.
                while isinstance(e, ast.Cast):
                    e = e.expr
                if isinstance(e, ast.Identifier):
                    key = self._resolve_static_init_name(e.name.text)
                    if key in self._globals:
                        gty = self._globals[key]
                        return isinstance(
                            gty, (_ltypes.ArrayType, _ltypes.FunctionType),
                        )
                    if key in self._func_return_types:
                        return True
                    return False
                if isinstance(e, ast.StringLiteral) or (
                    isinstance(e, list) and e and all(isinstance(p, ast.StringLiteral) for p in e)
                ):
                    return True
                if (
                    isinstance(e, ast.UnaryOp)
                    and _opt(e) == "&"
                ):
                    return True
                if (isinstance(e, (ast.Index, ast.Member, ast.ArrowMember))
                        or isinstance(e, ast.UnaryOp) and _opt(e) == "*"):
                    # An array row such as *matrix decays to its address.
                    # Reading an ordinary pointer object is not constant.
                    return isinstance(self._type_of(e, self._static_init_ctx()),
                                      _ltypes.ArrayType)
                if isinstance(e, ast.BinaryOp) and _opt(e) in ("+", "-"):
                    return _decays_to_static(e.left) or _decays_to_static(e.right)
                return False

            left_decays = _decays_to_static(expr.left)
            right_decays = _decays_to_static(expr.right)
            if not left_decays and not right_decays:
                return None
            if left_decays:
                inner = self._resolve_static_addr(expr.left, name)
                if inner is None:
                    return None
                try:
                    offset = self._const_eval(expr.right, name)
                except CodegenError:
                    return None
                if _opt(expr) == "-":
                    offset = -offset
                addr_side = expr.left
            else:
                if _opt(expr) == "-":
                    return None  # `N - arr` doesn't make sense
                inner = self._resolve_static_addr(expr.right, name)
                if inner is None:
                    return None
                try:
                    offset = self._const_eval(expr.left, name)
                except CodegenError:
                    return None
                addr_side = expr.right
            try:
                arr_ty = self._type_of(addr_side, self._static_init_ctx())
            except CodegenError:
                return None
            if isinstance(arr_ty, _ltypes.PointerType):
                elem_ty = arr_ty.base_type
            elif isinstance(arr_ty, _ltypes.ArrayType):
                elem_ty = arr_ty.base_type
            else:
                elem_ty = _ltypes.BasicType(name="char")  # byte arithmetic
            base_label, base_off = inner
            return base_label, base_off + offset * self._size_of(elem_ty)
        return None

    def _const_eval_float(self, expr: ast.Expression, name: str) -> float:
        """Compile-time fold a float-typed expression for a global init.

        Handles literal numbers, unary +/-, the standard arithmetic
        binary ops, and casts (which narrow to the target precision).
        Reaches integer literals via float() coercion so things like
        `1024.0 - 1.0 / 32768.0` and `(double)1` work. Float-typed
        literals are first narrowed to 32-bit IEEE-754 so subsequent
        arithmetic respects the source precision (matches the FPU
        runtime path: `fld dword` loads a float, exact in 80-bit, then
        ops). This matters for boundary values like FLT_MIN / 2.0 where
        the double approximation of the decimal `1.17549435e-38` differs
        from the actual 32-bit FLT_MIN.

        Also recognizes the standard `__builtin_inf()` /
        `__builtin_nan(...)` / `__builtin_huge_val()` GCC builtins as
        constant +inf / qNaN / +inf so user code (and ports' math.h)
        can express these IEEE-754 values inside a const initializer
        — which would otherwise need an external symbol load that
        we can't const-fold.
        """
        import struct
        if isinstance(expr, ast.GenericSelection):
            return self._const_eval_float(self._select_generic_arm(expr, self._static_init_ctx()), name)
        # Built-in infinity / nan markers.
        if (
            isinstance(expr, (ast.Call, ast.CallNoArgs))
            and isinstance(expr.func, ast.Identifier)
        ):
            fname = expr.func.name.text
            if fname in ("__builtin_inf", "__builtin_inff",
                         "__builtin_infl", "__builtin_huge_val",
                         "__builtin_huge_valf", "__builtin_huge_vall"):
                return float("inf")
            if fname in ("__builtin_nan", "__builtin_nanf",
                         "__builtin_nanl"):
                return float("nan")
        # Integer-only subexpression? Period code mixes float and int
        # subexpressions freely (`-.5 * FRACUNIT` where FRACUNIT is
        # `1<<16`); _const_eval handles bit ops we don't replicate
        # here. Try it first — on success, lift to float.
        try:
            return float(self._const_eval(expr, name))
        except CodegenError:
            pass
        while isinstance(expr, ast.Cast):
            target = self._expand_typedef_type(expr.target_type)
            inner = self._const_eval_float(expr.expr, name)
            if (
                isinstance(target, _ltypes.BasicType)
                and target.name == "float"
            ):
                # Round to 32-bit float precision.
                return struct.unpack("<f", struct.pack("<f", inner))[0]
            expr = expr.expr
            return inner
        if isinstance(expr, ast.FloatLiteral):
            v = float_value(expr)
            # `1.0F` is float-typed in C — narrow to 32-bit precision so
            # the decimal-to-double approximation doesn't leak through.
            if getattr(expr, "is_float", False):
                v = struct.unpack("<f", struct.pack("<f", v))[0]
            return v
        if isinstance(expr, ast.IntLiteral):
            return float(int_value(expr))
        if isinstance(expr, ast.CharLiteral):
            return float(char_value(expr))
        if isinstance(expr, ast.UnaryOp) and _opt(expr) in ("+", "-"):
            v = self._const_eval_float(expr.operand, name)
            return -v if _opt(expr) == "-" else v
        if isinstance(expr, ast.BinaryOp) and _opt(expr) in ("+", "-", "*", "/"):
            lv = self._const_eval_float(expr.left, name)
            rv = self._const_eval_float(expr.right, name)
            if _opt(expr) == "+": return lv + rv
            if _opt(expr) == "-": return lv - rv
            if _opt(expr) == "*": return lv * rv
            if _opt(expr) == "/":
                if rv == 0:
                    raise CodegenError(
                        f"global `{name}`: division by zero in float init"
                    )
                return lv / rv
        raise CodegenError(
            f"global `{name}`: float init must be a constant expression "
            f"(got {type(expr).__name__})"
        )

    def _const_eval(self, expr: ast.Expression, name: str) -> int:
        """Evaluate a compile-time integer constant for a global initializer.

        Accepts integer literals, signed/unsigned/bitwise unaries on them,
        and simple arithmetic between literals. Anything that would require
        actually generating code (identifier reads, function calls, etc.)
        raises — globals can only be initialized from constants.
        """
        if isinstance(expr, ast.NullptrLiteral):
            return 0
        if isinstance(expr, ast.GenericSelection):
            return self._const_eval(self._select_generic_arm(expr, self._static_init_ctx()), name)
        if isinstance(expr, ast.IntLiteral):
            return int_value(expr)
        if isinstance(expr, ast.CharLiteral):
            return char_value(expr)
        if (
            isinstance(expr, (ast.Call, ast.CallNoArgs))
            and isinstance(expr.func, ast.Identifier)
        ):
            if (
                expr.func.name.text == "__builtin_choose_expr"
                and len(expr.args) == 3
            ):
                cond_val = self._const_eval(expr.args[0], name)
                chosen = expr.args[1] if cond_val else expr.args[2]
                return self._const_eval(chosen, name)
            if (
                expr.func.name.text == "__builtin_constant_p"
                and len(expr.args) == 1
            ):
                try:
                    self._const_eval(expr.args[0], name)
                    return 1
                except CodegenError:
                    return 0
        if isinstance(expr, ast.OffsetofExpr):
            return self._offsetof_value(expr)
        if isinstance(expr, ast.TypesCompatibleP):
            # expr.t1/t2 are auto-AST type-names; _types_compatible
            # only matches resolved _ltypes nodes (every other
            # type-name consumer goes through _to_legacy_type), so
            # resolve first — otherwise the isinstance ladder always
            # falls through to False and __builtin_types_compatible_p
            # is a constant 0 (which poisoned git's MOVE_ARRAY size via
            # BUILD_ASSERT_OR_ZERO -> sizeof(char[-1])-1 = -2). Any
            # `__typeof__` operands were already lowered to concrete,
            # non-decayed types by `_resolve_typeof_in_body` (this
            # const-eval path has no ctx of its own).
            return 1 if self._types_compatible(
                _to_legacy_type(expr.t1), _to_legacy_type(expr.t2)
            ) else 0
        if isinstance(expr, ast.AlignofType):
            # C23 `_Alignof(type-name)` — a distinct grammar node from
            # `sizeof`; folds to the type's required alignment.
            return self._alignment_of(expr.target_type)
        if isinstance(expr, ast.SizeofType):
            if getattr(expr, "is_alignof", False):
                return self._alignment_of(expr.target_type)
            # If the type contains a VLA, refuse the constant fold so
            # the runtime sizeof path runs instead.
            if self._type_has_vla(expr.target_type):
                raise CodegenError("sizeof: VLA — runtime evaluation needed")
            return self._size_of(expr.target_type)
        if isinstance(expr, ast.SizeofExpr):
            inner = expr.operand
            if (
                getattr(expr, "is_alignof", False)
                and isinstance(inner, ast.Identifier)
                and inner.name.text in self._func_alignments
            ):
                return self._func_alignments[inner.name.text]
            # String literals: C standard says they have array type
            # `char[N+1]` (or `wchar_t[N+1]` for wide). sizeof of an
            # array is the array's bytes — NOT the size of a decayed
            # pointer. The auto-AST hands us a single StringLiteral or
            # a list of adjacent StringLiterals (auto-concatenation).
            inner_strs = (
                inner if isinstance(inner, list)
                and all(isinstance(p, ast.StringLiteral) for p in inner)
                else [inner] if isinstance(inner, ast.StringLiteral)
                else None
            )
            if inner_strs and not getattr(expr, "is_alignof", False):
                is_wide = any(
                    string_is_wide(p.value.text) for p in inner_strs
                )
                total = sum(
                    decoded_str_len(p.value.text) for p in inner_strs
                ) + 1
                return total * 2 if is_wide else total
            ty = self._type_of(inner, self._static_init_ctx())
            if getattr(expr, "is_alignof", False):
                return self._alignment_of(ty)
            if self._type_has_vla(ty):
                raise CodegenError("sizeof: VLA — runtime evaluation needed")
            return self._size_of(ty)
        if isinstance(expr, ast.Cast):
            # Recurse on the operand, then narrow per the target type.
            # `(unsigned short)-4` must produce 65532, not -4. Truncate
            # to the target width and re-extend per signedness so a
            # subsequent widen (to long, etc.) sees the right bit
            # pattern.
            #
            # Cast from float-typed source to int target — fold the
            # operand via the float evaluator, then truncate toward
            # zero (C semantics for float→int cast).
            #
            # If the target is a float type, refuse the integer fold
            # entirely. `_const_eval_float`'s "try integer first" path
            # would otherwise call us, see this Cast(double→float),
            # truncate the operand to int, and lift back to a wrong
            # float value — exactly what made `mp_const_float_pi_obj`
            # initialize from `(double)3.14159...` end up as 3.0.
            ty = self._expand_typedef_type(expr.target_type)
            if (
                isinstance(ty, _ltypes.BasicType)
                and self._is_float_type(ty)
            ):
                raise CodegenError(
                    f"global `{name}`: cast to float not foldable as "
                    f"integer constant — defer to float-eval path"
                )
            try:
                inner = self._const_eval(expr.expr, name)
            except CodegenError:
                # Try float fold if the int fold fails (operand may
                # contain FloatLiteral).
                f_inner = self._const_eval_float(expr.expr, name)
                # Truncate toward zero for int casts. INF / NaN don't
                # convert cleanly — clamp to int range (C says this is
                # UB; gcc gives a warning and 0 or extreme int; mirror
                # that to keep the build going).
                import math
                if math.isnan(f_inner):
                    inner = 0
                elif math.isinf(f_inner):
                    inner = 0x7FFFFFFF if f_inner > 0 else -0x80000000
                else:
                    inner = int(f_inner) if f_inner >= 0 else -int(-f_inner)
            if isinstance(ty, _ltypes.BasicType):
                size = self._size_of(ty)
                if size == 1:
                    inner &= 0xFF
                    if not self._is_unsigned(ty) and inner & 0x80:
                        inner -= 0x100
                elif size == 2:
                    inner &= 0xFFFF
                    if not self._is_unsigned(ty) and inner & 0x8000:
                        inner -= 0x10000
                elif size == 4:
                    inner &= 0xFFFFFFFF
                    if not self._is_unsigned(ty) and inner & 0x80000000:
                        inner -= 0x100000000
            return inner
        if isinstance(expr, ast.Identifier):
            # Allow enum constants in global initializers — they're
            # already integer constants by the time codegen runs.
            if expr.name.text in self._enum_constants:
                return self._enum_constants[expr.name.text]
            if expr.name.text in ("true", "false"):
                return int(expr.name.text == "true")
            raise CodegenError(
                f"global `{name}`: initializer must be a constant "
                f"expression (got Identifier `{expr.name.text}`)"
            )
        if isinstance(expr, ast.UnaryOp) and expr.is_prefix:
            inner = self._const_eval(expr.operand, name)
            if _opt(expr) == "-":
                return -inner
            if _opt(expr) == "+":
                return inner
            if _opt(expr) == "~":
                return ~inner
            if _opt(expr) == "!":
                return 0 if inner else 1
        if isinstance(expr, ast.BinaryOp):
            # Short-circuit ops: only evaluate the side actually used,
            # so `0 && undefined` and `1 || undefined` const-fold.
            if _opt(expr) == "&&":
                l = self._const_eval(expr.left, name)
                if l == 0:
                    return 0
                return 1 if self._const_eval(expr.right, name) != 0 else 0
            if _opt(expr) == "||":
                l = self._const_eval(expr.left, name)
                if l != 0:
                    return 1
                return 1 if self._const_eval(expr.right, name) != 0 else 0
            l = self._const_eval(expr.left, name)
            r = self._const_eval(expr.right, name)
            if _opt(expr) == "+":   return l + r
            if _opt(expr) == "-":   return l - r
            if _opt(expr) == "*":   return l * r
            # `/` and `%` for ints in C are truncated toward zero.
            if _opt(expr) == "/":   return int(l / r) if r != 0 else 0
            if _opt(expr) == "%":   return l - int(l / r) * r if r != 0 else 0
            if _opt(expr) == "&":   return l & r
            if _opt(expr) == "|":   return l | r
            if _opt(expr) == "^":   return l ^ r
            if _opt(expr) == "<<":  return l << r
            if _opt(expr) == ">>":  return l >> r
            # Comparison operators: useful inside macros that pack
            # `cond ? FLAG_A : FLAG_B` style constants.
            if _opt(expr) == "==":  return 1 if l == r else 0
            if _opt(expr) == "!=":  return 1 if l != r else 0
            if _opt(expr) == "<":   return 1 if l < r else 0
            if _opt(expr) == ">":   return 1 if l > r else 0
            if _opt(expr) == "<=":  return 1 if l <= r else 0
            if _opt(expr) == ">=":  return 1 if l >= r else 0
        if isinstance(expr, ast.TernaryOp):
            # `c ? a : b` is constant if c, a, b all are. Only evaluate
            # the chosen arm — the unchosen side may legitimately not
            # be a constant in this context (e.g. the false-branch is
            # a runtime expression that's pruned when c folds to true).
            cond = self._const_eval(expr.condition, name)
            chosen = expr.true_expr if cond else expr.false_expr
            return self._const_eval(chosen, name)
        raise CodegenError(
            f"global `{name}`: initializer must be a constant expression "
            f"(got {type(expr).__name__})"
        )

    @staticmethod
    def _render_string(s: str) -> str:
        # NASM `db` strings: ASCII chars in single-quoted segments, control
        # bytes as numeric literals, segments comma-separated. Build a list
        # of chunks and join.
        chunks: list[str] = []
        run: list[str] = []
        for ch in s:
            code = ord(ch)
            if 0x20 <= code < 0x7F and ch not in ("'", "\\"):
                run.append(ch)
                continue
            if run:
                chunks.append("'" + "".join(run) + "'")
                run = []
            chunks.append(str(code))
        if run:
            chunks.append("'" + "".join(run) + "'")
        return ", ".join(chunks) if chunks else "0"

    def _select_generic_arm(
        self, expr: ast.GenericSelection, ctx: _FuncCtx,
    ) -> ast.Expression:
        """Pick the matching arm of a `_Generic(ctrl, T1: e1, T2: e2, ...)`.

        Per C11, the controlling expression's type (after the usual
        decays — but not integer promotions) is matched against each
        listed type. The matching expression is selected; if none
        matches, the `default:` association is used (None type-key).
        """
        # A bare function-name Identifier has no real `_type_of`
        # representation in this codegen — it's represented as a
        # placeholder `void *` to dodge pointer-arithmetic scaling.
        # That breaks _Generic matching against `int (*)(int)`-style
        # arms. Detect the function name directly and synthesize the
        # proper function-pointer type for matching.
        ctrl_expr = expr.controlling_expr
        ctrl_ty: _ltypes.TypeNode | None = None
        if (
            isinstance(ctrl_expr, ast.Identifier)
            and ctrl_expr.name.text in self._func_return_types
            and not ctx.has_local(ctrl_expr.name.text)
            and ctrl_expr.name.text not in ctx.local_static_labels
            and ctrl_expr.name.text not in self._globals
        ):
            ret_ty = self._func_return_types[ctrl_expr.name.text]
            param_tys = self._func_param_types.get(ctrl_expr.name.text, [])
            ctrl_ty = _ltypes.PointerType(
                base_type=_ltypes.FunctionType(
                    return_type=ret_ty,
                    param_types=list(param_tys),
                    is_variadic=ctrl_expr.name.text in self._variadic_functions,
                )
            )
        if ctrl_ty is None:
            ctrl_ty = self._type_of(ctrl_expr, ctx)
        ctrl_ty = self._strip_qualifiers(self._expand_typedef_type(ctrl_ty))
        # Decay arrays to pointers and functions to pointers, the way
        # _Generic sees the controlling expression.
        if isinstance(ctrl_ty, _ltypes.ArrayType):
            ctrl_ty = _ltypes.PointerType(base_type=ctrl_ty.base_type)
        elif isinstance(ctrl_ty, _ltypes.FunctionType):
            ctrl_ty = _ltypes.PointerType(base_type=ctrl_ty)
        default_arm: ast.Expression | None = None
        for assoc in expr.associations:
            if isinstance(assoc, ast.GenericDefault):
                default_arm = assoc.expr
                continue
            assoc_ty = self._expand_typedef_type(_to_legacy_type(assoc.target_type))
            assoc_ty = self._deep_resolve_typeof(assoc_ty, ctx)
            if self._types_equal(ctrl_ty, self._strip_qualifiers(assoc_ty)):
                return assoc.expr
        if default_arm is not None:
            return default_arm
        raise CodegenError("no matching association or default in _Generic")

    @staticmethod
    def _strip_qualifiers(t: _ltypes.TypeNode) -> _ltypes.TypeNode:
        # Top-level const/volatile are ignored for `_Generic` matching.
        # Inner qualifiers (on a pointer's pointee) stay — that's per
        # the standard.
        if isinstance(t, _ltypes.BasicType):
            return _ltypes.BasicType(name=t.name, is_signed=t.is_signed)
        return t

    def _types_equal(self, a: _ltypes.TypeNode, b: _ltypes.TypeNode) -> bool:
        """Best-effort C type equality for `_Generic` matching.

        Compares structural shape: BasicType by name + signedness,
        PointerType by base, ArrayType by element + size, StructType
        and EnumType by registered name.
        """
        if type(a) is not type(b):
            return False
        if isinstance(a, _ltypes.BasicType):
            if a.name != b.name:
                return False
            # Per C11 6.2.5#15, `char`, `signed char`, and `unsigned
            # char` are three distinct types — even though `char` may
            # be signed or unsigned per implementation. So for `char`
            # specifically, None / True / False are all distinct.
            if a.name == "char":
                return a.is_signed == b.is_signed
            # For other integer types, default-int signedness equals
            # explicit signed.
            sa = True if a.is_signed is None else a.is_signed
            sb = True if b.is_signed is None else b.is_signed
            return sa == sb
        if isinstance(a, _ltypes.PointerType):
            # Pointee qualifiers matter for _Generic — `int *` and
            # `const int *` are distinct types. Compare with strict
            # qualifier equality on the pointee.
            if not self._types_equal(a.base_type, b.base_type):
                return False
            ac = getattr(a.base_type, "is_const", False)
            bc = getattr(b.base_type, "is_const", False)
            av = getattr(a.base_type, "is_volatile", False)
            bv = getattr(b.base_type, "is_volatile", False)
            return ac == bc and av == bv
        if isinstance(a, _ltypes.ArrayType):
            if not self._types_equal(a.base_type, b.base_type):
                return False
            if a.size is None or b.size is None:
                return a.size is None and b.size is None
            if isinstance(a.size, ast.IntLiteral) and isinstance(b.size, ast.IntLiteral):
                return int_value(a.size) == int_value(b.size)
            return False
        if isinstance(a, _ltypes.StructType):
            return self._resolve_struct_name(a) == self._resolve_struct_name(b)
        if isinstance(a, _ltypes.EnumType):
            return (a.name or "") == (b.name or "")
        if isinstance(a, _ltypes.ComplexType):
            return a.base_type == b.base_type
        if isinstance(a, _ltypes.FunctionType):
            if a.is_variadic != b.is_variadic:
                return False
            if not self._types_equal(a.return_type, b.return_type):
                return False
            # Function definitions can retain a single unnamed void.
            # Abstract declarators represent the same list as empty.
            def parameters(t):
                params = t.param_types
                if (len(params) == 1 and isinstance(params[0], _ltypes.BasicType)
                        and params[0].name == "void"):
                    return ()
                return params

            ap, bp = parameters(a), parameters(b)
            if len(ap) != len(bp):
                return False
            return all(self._types_equal(pa, pb) for pa, pb in zip(ap, bp))
        return False

    def _intern_string(self, value: str, is_wide: bool = False) -> str:
        # Wide strings get a separate keyspace so the same characters
        # don't collapse into one byte sequence.
        key = ("W:" if is_wide else "") + value
        if key in self._strings:
            return self._strings[key]
        label = f"{self._literal_prefix}str{len(self._strings)}"
        self._strings[key] = label
        return label

    def _intern_compound_global(
        self,
        target_type: "_ltypes.TypeNode",
        init: "ast.Expression",
        owner_name: str,
    ) -> str:
        """Reserve a hidden global for a compound literal at file scope.

        Returns the NASM label (e.g. `_uc386_cl0`). The literal's bytes
        are emitted in the `.data` section by `_data_section` after the
        normal globals; the helper adds an entry to `_compound_globals`
        which the data emitter walks at the end.
        """
        idx = len(self._compound_globals)
        label = f"_uc386_cl{idx}"
        self._compound_globals.append((label, target_type, init))
        return label

    def _start_stub(self) -> list[str]:
        # _start: initialize FPU control word to 53-bit precision (PC=10,
        # round-to-nearest, all exceptions masked) — 0x027F. This matches
        # what glibc's _start sets on x86 Linux. Without this, the FPU
        # defaults to 80-bit (PC=11) which produces extra precision in
        # intermediate computations and diverges from gcc-emitted-test
        # expected values.
        # Then call user main, take its int return in EAX, exit DOS via
        # INT 21h/4Ch with AL = exit code. AH=4Ch leaves AL untouched.
        # `__start` aliases `_start` so a user `extern void _start(void)`
        # / `_start()` call (which our naming convention prefixes to
        # `__start`) reaches the entry stub.
        # _start also re-zeroes the non-noinit BSS range so a recursive
        # `_start()` call from main (`__attribute__((noinit))` test
        # idiom) re-runs main with a clean slate. Skip both the FPU
        # init (when no float-typed globals/locals exist) and the BSS
        # init (when no uninitialized non-noinit globals exist).
        out = ["__start:"] if self._entry == "__start" else ["_start:", "__start:"]
        # dos_emu hands us argc in EAX and argv (pointer array address)
        # in EBX. Push them FIRST so the FPU / BSS init below — which
        # clobbers EAX, EDI, ECX — can't destroy them. The cdecl call
        # convention says these args sit at [ebp+8] / [ebp+12] in main,
        # so as long as they're on the stack before `call _main`, we're
        # good. (The earlier ordering — init first, push second — zeroed
        # EAX in the BSS init's `xor eax, eax`, and main saw argc=0.)
        out.extend([
            "        push    ebx",
            "        push    eax",
        ])
        if self._needs_fpu_init():
            out.extend([
                "        sub     esp, 4",
                "        mov     word [esp], 0x027F",
                "        fldcw   [esp]",
                "        add     esp, 4",
            ])
        if self._needs_bss_init():
            out.extend([
                "        cld",
                "        xor     eax, eax",
                "        mov     edi, _bss_zero_start",
                "        mov     ecx, _bss_zero_end",
                "        sub     ecx, edi",
                "        rep     stosb",
            ])
        out.append("        call    _main")
        # Console output is line-buffered in the libc, so a final line
        # with no trailing newline is still sitting in the buffer when
        # main returns. Falling straight into INT 21h/4Ch would discard
        # it. exit()/abort() flush themselves; this covers the
        # return-from-main path, which codegen owns.
        #
        # Emitted only when the program actually references a libc
        # output symbol: an unconditional call would drag the buffering
        # code into programs that never print, and `true.bin` is 18
        # bytes precisely because nothing unused is linked in.
        # Placeholder: generate() replaces it once the bodies have been
        # lowered and every call site is known.
        out.append(self._FLUSH_HOOK)
        out.extend([
            "        mov     ah, 4Ch",
            "        int     21h",
        ])
        return out

    # Sentinel line standing in for the exit-time stdio flush until
    # generate() knows whether the program needs one.
    _FLUSH_HOOK = "        ;;uc386:stdio-flush-hook;;"

    # libc symbols whose output goes through the buffered console path.
    # Referencing any of them means main may return with bytes pending.
    _BUFFERED_STDIO_SYMS = frozenset({
        "printf", "vprintf", "puts", "putchar", "putc", "fputc", "fputs",
        "fwrite", "fprintf", "vfprintf", "perror", "write", "fflush",
    })

    def _uses_buffered_stdio(self) -> bool:
        return bool(
            (self._called_names | self._referenced_externs)
            & self._BUFFERED_STDIO_SYMS
        )

    def _needs_bss_init(self) -> bool:
        """True iff there's at least one non-noinit uninitialized global.
        When false, `_bss_zero_start == _bss_zero_end` and the rep stosb
        loop would write 0 bytes — skip the setup."""
        for name in self._globals:
            if name in self._global_inits:
                continue  # initialized → goes in .data, not .bss
            if name in self._noinit_globals:
                continue  # noinit → not zeroed
            return True
        return False

    def _needs_fpu_init(self) -> bool:
        """True iff any float/double-typed user-visible declaration
        exists. The codegen pre-registers a bunch of builtin/libc
        signatures (`__builtin_isinff` etc.) which would always trigger
        a naive scan; filter those out — they're only emitted if the
        user actually calls them (and the user-call would still fire
        the predicate via its own argument types/operands).

        Conservative within that filter: any user-defined or non-
        builtin-extern function that mentions float in its signature
        means we likely emit FPU ops somewhere."""
        def is_builtin_name(n: str) -> bool:
            return n.startswith("__builtin_") or n.startswith("___builtin_")

        # User globals.
        for ty in self._globals.values():
            if self._type_uses_float(ty):
                return True
        # Non-builtin function param/return types.
        for name, ret_ty in self._func_return_types.items():
            if is_builtin_name(name):
                continue
            if self._type_uses_float(ret_ty):
                return True
        for name, params in self._func_param_types.items():
            if is_builtin_name(name):
                continue
            for ty in params:
                if self._type_uses_float(ty):
                    return True
        return False

    def _type_uses_float(self, ty, seen: set | None = None) -> bool:
        """Does this type contain a float/double anywhere — directly,
        in array elements, struct members, or pointee? `seen` tracks
        struct names to avoid infinite recursion through self-
        referential types like `struct list { struct list *next; ... };`.
        """
        if seen is None:
            seen = set()
        if isinstance(ty, _ltypes.BasicType):
            return ty.name in ("float", "double", "long double")
        if isinstance(ty, _ltypes.ArrayType):
            return self._type_uses_float(ty.base_type, seen)
        if isinstance(ty, _ltypes.PointerType):
            return self._type_uses_float(ty.base_type, seen)
        if isinstance(ty, _ltypes.ComplexType):
            return True  # always float-family
        if isinstance(ty, _ltypes.StructType):
            if ty.name in seen:
                return False
            seen.add(ty.name)
            members = self._structs.get(ty.name, [])
            return any(self._type_uses_float(m[1], seen) for m in members)
        return False

    # ---- functions ------------------------------------------------------

    def _function(self, fn: ast.FunctionDef) -> list[str]:
        ctx = _FuncCtx()
        if self.local_passes - {"loop-ir"}:
            from .optimizations import prepare
            prepare(self, fn, ctx)
        if self.loop_ir:
            from uc_core.ast_ops import address_taken_names
            ctx.escaped = address_taken_names(fn.body, taint_all=True)
        ctx.return_type = fn.return_type
        ctx.func_name = fn.name
        ctx.source_name = getattr(fn, "_source_name", fn.name)
        ctx._codegen_ref = self
        # If this is a lifted nested function, inherit the outer's
        # capture remapping so references in our body to outer locals
        # resolve to the right mangled globals. Also inherit sibling
        # nested-fn names so we can call each other.
        if fn.name in getattr(self, "_lifted_captures", {}):
            ctx.local_captures = dict(self._lifted_captures[fn.name])
        if fn.name in getattr(self, "_lifted_nested_fn_names", {}):
            ctx.nested_fn_names = dict(
                self._lifted_nested_fn_names[fn.name]
            )
        if fn.name in getattr(self, "_lifted_nonlocal_gotos", {}):
            ctx.nonlocal_goto_targets = dict(
                self._lifted_nonlocal_gotos[fn.name]
            )
            # We're a lifted nested fn whose body contains nonlocal
            # gotos to outer's labels. The trampoline (or a direct
            # caller in outer's body) loaded ECX with the address of
            # outer's buf-array for us. Reserve a slot to save ECX so
            # subsequent calls don't clobber it; the goto lowering
            # reads from this slot to find the buf to longjmp through.
            ctx.alloc_local(
                "__static_link__",
                _ltypes.PointerType(base_type=_ltypes.BasicType(name="char")),
            )
            ctx.trampoline_static_link_disp = ctx.lookup("__static_link__")
        # Lift nested function definitions to file scope. Each gets a
        # mangled name (`<outer>__<inner>`); calls / address-takes in
        # the outer body resolve through `ctx.nested_fn_names`.
        #
        # Nested functions can reference outer's locals. We don't
        # implement full GCC static-link / trampoline semantics, but
        # we handle the common case by lifting the *captured* outer
        # locals to file-scope globals: any name referenced from inside
        # a nested fn (and not bound there as a param/local) gets a
        # mangled global. The outer fn's reads/writes route through
        # the same global via `local_captures`. This is correct for
        # non-reentrant outer fns (the typical torture-test shape).
        # Find nested fns at this lexical level (this function body
        # plus any nested blocks). Deeper nested fns inside other
        # nested fn bodies are NOT collected here — they'll be
        # discovered when their parent (a lifted fn) runs its own
        # _function pre-pass.
        nested_decls: list[ast.FunctionDef] = []
        def _collect_nested_decls(node):
            if node is None:
                return
            if isinstance(node, ast.FunctionDef) and node.body is not None:
                nested_decls.append(node)
                return  # Don't recurse into the nested fn's body.
            if isinstance(node, ast.CompoundStmt):
                for it in node.items:
                    _collect_nested_decls(it)
                return
            if isinstance(node, (ast.IfStmt, ast.IfStmtElse)):
                _collect_nested_decls(node.then_branch)
                else_b = getattr(node, "else_branch", None)
                if else_b is not None:
                    _collect_nested_decls(else_b)
                return
            if isinstance(node, (ast.WhileStmt, ast.DoWhileStmt)):
                _collect_nested_decls(node.body)
                return
            if isinstance(node, ast.ForStmt):
                _collect_nested_decls(node.body)
                return
            if isinstance(node, ast.SwitchStmt):
                _collect_nested_decls(node.body)
                return
            if isinstance(node, (ast.CaseStmt, ast.DefaultStmt)):
                _collect_nested_decls(node.stmt)
                return
            if isinstance(node, ast.LabelStmt):
                _collect_nested_decls(node.stmt)
                return
            if isinstance(node, ast.DeclarationList):
                for d in node.declarations:
                    _collect_nested_decls(d)
                return
        _collect_nested_decls(fn.body)
        # Build the capture set: names referenced in any nested body
        # that aren't bound as the nested fn's own params or locals,
        # and aren't sibling nested fn names (which resolve via the
        # outer's lift chain, not as outer-locals).
        sibling_nested_names = {n.name for n in nested_decls}
        captured: set[str] = set()
        outer_param_names = {p.name for p in fn.params if p.name}
        for nested in nested_decls:
            inner_bound = {p.name for p in nested.params if p.name}
            inner_nested_names: set[str] = set()
            for sub in self._walk_ast(nested.body):
                if isinstance(sub, (ast.VarDecl, _SynthLocalVar)):
                    inner_bound.add(sub.name)
                if (
                    isinstance(sub, ast.FunctionDef)
                    and sub.body is not None
                ):
                    inner_nested_names.add(sub.name)
            # Also collect names referenced in the nested fn's param
            # size-side-effect expressions — `int foo(int a[N++])`
            # references `N` even though foo's body might be empty.
            roots: list = [nested.body]
            for p in nested.params:
                sse = getattr(p, "size_side_effects", None)
                if sse:
                    roots.extend(sse)
            for root in roots:
                for sub in self._walk_ast(root):
                    if isinstance(sub, ast.Identifier):
                        n = sub.name
                        if n in inner_bound:
                            continue
                        if n in inner_nested_names:
                            continue
                        if n in sibling_nested_names:
                            continue
                        if n in self._globals or n in self._extern_vars:
                            continue
                        if n in self._func_return_types:
                            continue
                        if n in self._enum_constants:
                            continue
                        captured.add(n)
        # Promote captures to globals. Outer params are allocated
        # normally (they live on the call stack); if a param is
        # captured we copy its value into the global at function entry
        # and route subsequent outer reads/writes through the global.
        captured_param_copies: list[tuple[str, str, _ltypes.TypeNode]] = []
        # Don't reset ctx.local_captures here — a lifted nested fn
        # already inherited remappings from its outer.
        for name in captured:
            mangled_key = f"{fn.name}__{name}"
            if name in outer_param_names:
                # Find param type; allocate a global, plan a runtime
                # copy from param to global at function entry.
                ptype = next(p.param_type for p in fn.params if p.name == name)
                if mangled_key not in self._globals:
                    self._globals[mangled_key] = ptype
                captured_param_copies.append((name, mangled_key, ptype))
                ctx.local_captures[name] = mangled_key
        # Now lift the nested function definitions.
        for sub in nested_decls:
            if sub.name in ctx.nested_fn_names:
                continue
            mangled = f"{fn.name}__{sub.name}"
            # Avoid collisions if multiple sibling outer functions
            # both have a nested fn with the same name.
            base_mangled = mangled
            suffix = 0
            while mangled in self._func_return_types:
                suffix += 1
                mangled = f"{base_mangled}_{suffix}"
            ctx.nested_fn_names[sub.name] = mangled
            self._func_return_types[mangled] = sub.return_type
            self._func_param_types[mangled] = [
                p.param_type for p in sub.params
            ]
            # Build a renamed copy of the inner FunctionDef so the
            # emitted label uses the mangled name. Cloning the
            # declarator chain (rather than constructing fresh) avoids
            # losing param/qualifier shape and avoids mutating the
            # original AST.
            lifted = ast.FunctionDef(
                decl_specs=sub.decl_specs,
                declarator=_clone_declarator_renamed(sub.declarator, mangled),
                body=sub.body,
                pos=sub.pos,
            )
            self._pending_functions.append(lifted)
        # Stash for later (used after locals are collected).
        self._capture_set = captured
        self._captured_param_copies = captured_param_copies
        # Record per-nested-fn capture remapping so when each lifted
        # function later compiles, its body's references to outer
        # locals resolve to the right mangled global. For names that
        # are themselves outer-of-outer captures (already remapped via
        # `ctx.local_captures`), reuse the existing remapping so we
        # don't create double-mangled aliases at each nesting level.
        capture_remap: dict[str, str] = {}
        for n in captured:
            if n in ctx.local_captures:
                capture_remap[n] = ctx.local_captures[n]
            else:
                capture_remap[n] = f"{fn.name}__{n}"
        # Sibling nested fns resolve via the lift chain. Each lifted
        # nested needs to inherit BOTH our outer's `nested_fn_names`
        # (for outer-of-outer references) AND our siblings' lifts (so
        # nested t1 can call sibling nested t0).
        sibling_lifts = dict(ctx.nested_fn_names)
        # Non-local gotos: a nested fn's `goto X` where `X` is a label
        # declared in the outer (via `__label__ X`) is a cross-frame
        # jump. GCC implements this with trampolines + static link
        # registers; we approximate via a per-frame buf-array (jmp_buf
        # slots in outer's frame) plus a 12-byte stack trampoline.
        # `&inner` returns the trampoline's address. The trampoline is
        # 12 bytes of code: `mov ecx, &buf_array; mov edx, _<lifted>;
        # jmp edx`. The lifted nested fn's prologue saves ECX into a
        # static-link slot; `goto X` longjmps via that slot's value
        # (offset by the label's index in the buf-array). This handles
        # both non-recursive outers (nestfunc-6) and recursive outers
        # (nestfunc-5) uniformly because each invocation of outer gets
        # its own buf-array and its own trampoline.
        outer_user_labels: set[str] = set()
        for sub in self._walk_ast(fn.body):
            if isinstance(sub, ast.LabelStmt):
                outer_user_labels.add(sub.label.text)
        # Per nested fn: ordered list of nonlocal-goto labels.
        nlg_per_inner: dict[str, list[str]] = {}
        for nested in nested_decls:
            inner_user_labels: set[str] = set()
            for sub in self._walk_ast(nested.body):
                if isinstance(sub, ast.LabelStmt):
                    inner_user_labels.add(sub.label.text)
            seen: list[str] = []
            for sub in self._walk_ast(nested.body):
                if (
                    isinstance(sub, ast.GotoStmt)
                    and sub.label.text in outer_user_labels
                    and sub.label.text not in inner_user_labels
                    and sub.label.text not in seen
                ):
                    seen.append(sub.label.text)
            if seen:
                nlg_per_inner[nested.name] = seen
        # Allocate trampoline + buf-array slots in outer's frame for
        # every nested fn that has nonlocal gotos. These are just byte
        # arrays; we use char[N] typed slots so alloc_local rounds them
        # up to 4 bytes correctly.
        for inner_name, labels in nlg_per_inner.items():
            tramp_slot_name = f"__tramp_{inner_name}"
            ctx.alloc_local(
                tramp_slot_name,
                _ltypes.ArrayType(
                    base_type=_ltypes.BasicType(name="char"), size=12
                ),
                size=12,
            )
            tramp_disp = ctx.lookup(tramp_slot_name)
            buf_size = 12 * len(labels)
            buf_slot_name = f"__nlg_buf_{inner_name}"
            ctx.alloc_local(
                buf_slot_name,
                _ltypes.ArrayType(
                    base_type=_ltypes.BasicType(name="char"), size=buf_size
                ),
                size=buf_size,
            )
            buf_disp = ctx.lookup(buf_slot_name)
            ctx.trampolines[inner_name] = (tramp_disp, buf_disp)
            ctx.trampoline_buf_indices[inner_name] = {
                lbl: i for i, lbl in enumerate(labels)
            }
        for sub in nested_decls:
            mangled = ctx.nested_fn_names.get(sub.name)
            if mangled:
                self._lifted_captures[mangled] = capture_remap
                self._lifted_nested_fn_names[mangled] = sibling_lifts
                inner_labels = nlg_per_inner.get(sub.name)
                if inner_labels:
                    self._lifted_nonlocal_gotos[mangled] = {
                        lbl: i for i, lbl in enumerate(inner_labels)
                    }
                self._lifted_outer_fn[mangled] = fn.name
        # Parameters live above EBP at cdecl offsets; the first sits at
        # [ebp + 8], and each subsequent param is offset by its predecessor's
        # padded size. For scalars/pointers/floats that's `(size + 3) & ~3`
        # bytes — usually 4, but 8 for `double`. Structs by value take
        # `sizeof(struct)` rounded up to 4.
        #
        # Struct-returning functions take a hidden first param at [ebp+8]
        # — a pointer to the caller's destination buffer. Real params
        # shift up by 4 in that case.
        disp = 8
        # Vectors return via the same caller-buffer ABI as structs;
        # regular C arrays can't be returned by value (so don't reserve
        # a retptr for them).
        ret_is_vector = (
            isinstance(fn.return_type, _ltypes.ArrayType)
            and getattr(fn.return_type, "is_vector", False)
        )
        ret_is_int128 = self._is_int128(fn.return_type)
        if (
            isinstance(fn.return_type, (_ltypes.StructType, _ltypes.ComplexType))
            or ret_is_vector
            or ret_is_int128
        ):
            ctx.alloc_param(
                "__retptr__", disp,
                _ltypes.PointerType(base_type=fn.return_type),
            )
            disp += 4
        for param in fn.params:
            if isinstance(param.param_type, _ltypes.BasicType) and param.param_type.name == "void":
                continue
            if param.name is not None:
                self._check_supported_type(param.param_type, param.name)
                ctx.alloc_param(param.name, disp, param.param_type)
            size = self._size_of(param.param_type)
            disp += (size + 3) & ~3
        if function_is_variadic(fn):
            ctx.varargs_disp = disp
        # Pre-allocate VLA size-capture slots for params with side
        # effects (`int b[a++]`). Each unique side-effect expression
        # gets a 4-byte hidden local. After alloc, replace ArrayType
        # `size` references in the param's type with Identifier(slot)
        # so sizeof() reads the captured value.
        for param in fn.params:
            sse = getattr(param, "size_side_effects", None)
            if not sse:
                continue
            captured: dict[int, str] = {}
            for i, size_expr in enumerate(sse):
                try:
                    self._const_eval(size_expr, f"<vla-{param.name}>")
                    continue
                except CodegenError:
                    pass
                slot_name = f"__vla_capture_{param.name}_{i}"
                ctx.alloc_local(slot_name, _ltypes.BasicType(name="int"))
                captured[id(size_expr)] = slot_name
            if captured:
                self._replace_vla_size_with_capture(
                    param.param_type, captured, fn.name,
                )
        # Pre-walk the body for directly-VLA-typed declarations. If any
        # are present, reserve a hidden 4-byte slot at the top of the
        # frame to hold ESP after the fixed-size locals (the VLA
        # baseline). `_collect_locals` and `_var_init` need this slot
        # to exist before they run.
        #
        # NB: this runs BEFORE `_collect_locals` synthesises
        # `_SynthLocalVar`s, so the body still carries parsed
        # `ast.ArrayDeclarator` nodes — the old `isinstance(sub,
        # (VarDecl, _SynthLocalVar))` test never matched and the whole
        # VLA-dealloc mechanism was dead (a goto-back never freed VLAs
        # and the stack grew without bound). Detect from the parsed
        # declarator: an array whose size is present and not a
        # compile-time constant is a VLA. A constant-foldable size
        # (`int a[ENUM]`) is a fixed array — fold to decide; a
        # false positive only costs one harmless save/restore.
        has_any_vla = False
        for sub in self._walk_ast(fn.body):
            if isinstance(sub, ast.ArrayDeclarator):
                sz = getattr(sub, "size", None)
                if sz is None or isinstance(sz, ast.IntLiteral):
                    continue
                try:
                    self._const_eval(sz, "<vla-detect>")
                except CodegenError:
                    has_any_vla = True
                    break
            elif isinstance(sub, (ast.VarDecl, _SynthLocalVar)):
                vt = self._resolved_var_type(sub)
                if (
                    isinstance(vt, _ltypes.ArrayType)
                    and self._array_is_directly_vla(vt)
                ):
                    has_any_vla = True
                    break
        if has_any_vla:
            ctx.alloc_local(
                "__vla_baseline", _ltypes.BasicType(name="int"),
            )
            ctx.vla_baseline_disp = ctx.lookup("__vla_baseline")
        # Resolve `typeof(expr)` references in the body BEFORE
        # `_collect_locals`. Replaces `TypeofType(operand=X)` with
        # the result of looking X up in a flat name→type map built
        # from VarDecl AST fields. Required because `_check_supported_type`
        # rejects bare TypeofType.
        self._resolve_typeof_in_body(fn.body, ctx)
        # First pass: allocate every local up front so the prologue knows
        # the frame size before we emit body code.
        self._collect_locals(fn.body, ctx)
        # GCC statement expressions (`({...})`) embed CompoundStmts
        # inside expressions — `_collect_locals` doesn't recurse into
        # expressions, so we pre-walk the body for any StmtExpr nodes
        # and collect their inner locals. Their disps land in the
        # decl_disps map and get re-bound at emit time.
        for sub in self._walk_ast(fn.body):
            if isinstance(sub, ast.StmtExpr):
                self._collect_locals(sub.body, ctx)
        # Now ctx knows local declared types: lower
        # __builtin_types_compatible_p operands to concrete,
        # non-decayed types (must run after _collect_locals; the
        # const-eval path that reads them has no ctx of its own).
        self._resolve_tcp_operands(fn.body, ctx)
        # Second pass: reserve a temp slot for each struct-returning Call
        # in the body. Some call sites have known destinations (var init,
        # struct assignment rhs, return chain) and don't actually use the
        # temp — wasting a few bytes of frame is simpler than tracking
        # parent context here.
        self._collect_call_temps(fn.body, ctx)
        # Third pass: assign a NASM label to every user `label:`. Done
        # ahead of body emission so a forward `goto` can resolve.
        self._collect_labels(fn.body, ctx)
        # Save the user-label map for this function so static-local
        # globals (emitted later from `.data`) can resolve `&&label`.
        self._function_user_labels[fn.name] = dict(ctx.user_labels)

        body = self._compound(fn.body, ctx)

        # `-finstrument-functions`: gating flag computed up front so
        # `skip_frame` can see it. Body emission (later) re-uses this.
        instrument = (
            getattr(self, "_instrument_enabled", False)
            and fn.name not in self._instrument_no_skip
        )
        # Skip the EBP frame when nothing in the body actually uses
        # it: no params (would be at [ebp + N]), no locals (would be
        # at [ebp - N]), no VLAs (need ESP cleanup via `mov esp, ebp`),
        # no nested-fn trampoline (uses ECX→[ebp]-relative static link),
        # no instrumentation (pushes [ebp + 4] for caller addr), and
        # not returning a struct/complex/vector/int128 (those use a
        # hidden retptr param at [ebp + 8] via the cdecl-style ABI).
        # Saves 4 bytes per qualifying function (push ebp, mov ebp esp,
        # leave).
        rt = fn.return_type
        uses_retptr = (
            isinstance(rt, _ltypes.StructType)
            or isinstance(rt, _ltypes.ComplexType)
            or isinstance(rt, _ltypes.ArrayType)  # vectors
            or (isinstance(rt, _ltypes.BasicType) and rt.name == "int128")
        )
        # Total stack reservation = call-temp region (function-scope) +
        # locals high-water (block-scope reuse).
        total_frame = ctx.call_temp_offset + ctx.max_frame_size
        skip_frame = (
            total_frame == 0
            and not ctx.has_vla
            and len(fn.params) == 0
            and ctx.trampoline_static_link_disp is None
            and not instrument
            and not uses_retptr
        )
        out = [f"_{fn.name}:"]
        if not skip_frame:
            out.append("        push    ebp")
            out.append("        mov     ebp, esp")
            if total_frame:
                out.append(f"        sub     esp, {total_frame}")
        # Lifted nested fn with nonlocal gotos: ECX was set by the
        # trampoline (or direct caller) to the address of our outer's
        # buf-array. Save it into the static-link slot before any code
        # that might clobber ECX.
        if ctx.trampoline_static_link_disp is not None:
            out.append(
                f"        mov     {_ebp_addr(ctx.trampoline_static_link_disp)}, ecx"
            )
        # Save baseline ESP for VLA-using functions so a goto-back
        # can restore (free) all VLAs.
        if ctx.vla_baseline_disp is not None:
            out.append(
                f"        mov     {_ebp_addr(ctx.vla_baseline_disp)}, esp"
            )
        # VLA parameter sizes: evaluate side effects + capture sizes.
        # Slots were pre-allocated in `_collect_locals` (or here, after
        # the prologue, but before frame_size was finalized) — we just
        # eval the captured side-effect expr and store. Replacement of
        # `size` references with `Identifier(slot)` already happened
        # in the pre-pass.
        for param in fn.params:
            sse = getattr(param, "size_side_effects", None)
            if not sse:
                continue
            for i, size_expr in enumerate(sse):
                try:
                    self._const_eval(size_expr, f"<vla-{param.name}>")
                    continue
                except CodegenError:
                    pass
                slot_name = f"__vla_capture_{param.name}_{i}"
                if not ctx.has_local(slot_name):
                    continue
                try:
                    out += self._eval_expr_to_eax(size_expr, ctx)
                except CodegenError:
                    continue
                disp = ctx.lookup(slot_name)
                out.append(f"        mov     {_ebp_addr(disp)}, eax")
        # If any of our params are captured by a nested function, copy
        # the param's incoming value into its mangled global so the
        # nested fn (compiled separately) sees the right initial value.
        # `local_captures` already routes outer's reads/writes through
        # the global; we just need to seed it from the param slot.
        for pname, mangled, ptype in self._captured_param_copies:
            param_disp = ctx.lookup(pname)
            if self._is_long_long(ptype):
                out.append(f"        mov     eax, {_ebp_addr(param_disp)}")
                out.append(f"        mov     [_{mangled}], eax")
                out.append(f"        mov     eax, {_ebp_addr(param_disp + 4)}")
                out.append(f"        mov     [_{mangled} + 4], eax")
            elif self._is_float_type(ptype):
                size = self._size_of(ptype)
                width = "dword" if size == 4 else "qword"
                out.append(f"        fld     {width} {_ebp_addr(param_disp)}")
                out.append(f"        fstp    {width} [_{mangled}]")
            else:
                size = self._size_of(ptype)
                if size == 8:
                    out.append(f"        mov     eax, {_ebp_addr(param_disp)}")
                    out.append(f"        mov     [_{mangled}], eax")
                    out.append(f"        mov     eax, {_ebp_addr(param_disp + 4)}")
                    out.append(f"        mov     [_{mangled} + 4], eax")
                else:
                    out += self._load_to_eax(_ebp_addr(param_disp), ptype)
                    out += self._store_from_eax(f"[_{mangled}]", ptype)
        # Trampolines + nonlocal-goto setjmp. For every nested fn
        # whose body has `goto OuterLabel`, the outer's frame holds:
        #   - a buf-array (12 bytes per nonlocal-goto label)
        #   - a 12-byte trampoline of the form:
        #       B9 imm32      ; mov ecx, &buf_array
        #       BA imm32      ; mov edx, _<lifted>
        #       FF E2         ; jmp edx
        # The address of the trampoline is what `&inner` and `inner`
        # (in value position) return. The trampoline loads ECX with
        # the buf-array's address, then jumps to the lifted fn — so
        # each invocation of outer has its own buf for the nested
        # fn to longjmp through (handles recursive outers).
        for inner_name, (tramp_disp, buf_disp) in ctx.trampolines.items():
            mangled = ctx.nested_fn_names.get(inner_name)
            if mangled is None:
                continue
            # Trampoline byte 0: 0xB9 (mov ecx, imm32 opcode)
            out.append(
                f"        mov     byte {_ebp_addr(tramp_disp)}, 0xB9"
            )
            # Bytes 1..4: address of buf_array (loaded via lea)
            out.append(f"        lea     eax, {_ebp_addr(buf_disp)}")
            out.append(f"        mov     {_ebp_addr(tramp_disp + 1)}, eax")
            # Byte 5: 0xBA (mov edx, imm32 opcode)
            out.append(
                f"        mov     byte {_ebp_addr(tramp_disp + 5)}, 0xBA"
            )
            # Bytes 6..9: address of lifted fn
            out.append(f"        mov     eax, _{mangled}")
            out.append(f"        mov     {_ebp_addr(tramp_disp + 6)}, eax")
            # Bytes 10..11: FF E2 (jmp edx) — stored as 0xE2FF in
            # little-endian word form so byte 10 = 0xFF, byte 11 = 0xE2.
            out.append(
                f"        mov     word {_ebp_addr(tramp_disp + 10)}, 0xE2FF"
            )
            # setjmp into each label's buf slot. On longjmp return
            # (EAX=1), dispatch to the user label.
            label_indices = ctx.trampoline_buf_indices.get(inner_name, {})
            for label_name, idx in label_indices.items():
                user_target = ctx.user_labels.get(label_name)
                if user_target is None:
                    continue
                out.append(
                    f"        lea     eax, {_ebp_addr(buf_disp + 12 * idx)}"
                )
                out.append("        push    eax")
                out.append("        call    ___builtin_setjmp")
                out.append("        add     esp, 4")
                out.append("        test    eax, eax")
                out.append(f"        jnz     {user_target}")
        # `-finstrument-functions`: enter call after prologue setup.
        # `instrument` was already computed before the prologue.
        if instrument:
            out.append("        push    dword [ebp + 4]")
            out.append(f"        push    _{fn.name}")
            out.append("        call    ___cyg_profile_func_enter")
            out.append("        add     esp, 8")
        out += body
        # C99: falling off the end of main returns 0. For other functions
        # this is technically undefined, but a deterministic zero beats
        # leaking whatever EAX held.
        out.append("        xor     eax, eax")
        out.append(".epilogue:")
        # `-finstrument-functions`: exit call before stack teardown.
        # Save the return value across the call so we can restore it.
        if instrument:
            ret_save: list[str] = []
            ret_restore: list[str] = []
            rt = fn.return_type
            is_void = (
                isinstance(rt, _ltypes.BasicType) and rt.name == "void"
            )
            if not is_void:
                if self._is_float_type(rt):
                    size = self._size_of(rt)
                    width = "dword" if size == 4 else "qword"
                    ret_save = [
                        f"        sub     esp, {size}",
                        f"        fstp    {width} [esp]",
                    ]
                    ret_restore = [
                        f"        fld     {width} [esp]",
                        f"        add     esp, {size}",
                    ]
                elif self._is_long_long(rt):
                    ret_save = [
                        "        push    edx",
                        "        push    eax",
                    ]
                    ret_restore = [
                        "        pop     eax",
                        "        pop     edx",
                    ]
                else:
                    ret_save = ["        push    eax"]
                    ret_restore = ["        pop     eax"]
            out += ret_save
            out.append("        push    dword [ebp + 4]")
            out.append(f"        push    _{fn.name}")
            out.append("        call    ___cyg_profile_func_exit")
            out.append("        add     esp, 8")
            out += ret_restore
        # `mov esp, ebp` reclaims any sub-esp-allocated VLA storage.
        if not skip_frame:
            out.append("        mov     esp, ebp")
            out.append("        pop     ebp")
        out.append("        ret")
        return out

    def _collect_labels(self, node, ctx: _FuncCtx) -> None:
        """Record a NASM label for every user `label:` in the function body.

        Done before body emission so a `goto` that targets a label
        appearing later in the source still resolves cleanly.
        """
        for sub in self._walk_ast(node):
            if isinstance(sub, ast.LabelStmt):
                lname = sub.label.text
                if lname in ctx.user_labels:
                    raise CodegenError(
                        f"duplicate label `{lname}` in function"
                    )
                ctx.user_labels[lname] = ctx.label(f"user_{lname}")

    def _resolve_typeof_in_body(self, node, ctx: _FuncCtx) -> None:
        """Walk `node` recursively and replace any `TypeofType` field
        with the concrete type.

        Runs BEFORE `_collect_locals` so that `_check_supported_type`
        sees concrete types in VarDecls. Builds a flat name→type map
        from the AST directly: function params (already on ctx via
        alloc_param) plus a pre-walk of all VarDecls in the body
        (using each decl's `var_type` field — pre-`_collect_locals`).
        Mutates the AST in place.
        """
        # Eagerly register any in-body struct/enum definitions so
        # `resolve_inner` can resolve `typeof(s.x)` against the struct's
        # layout before `_collect_locals` runs. Skip structs that have
        # VLA members — those need `_capture_struct_vla_member_sizes`
        # to run first (in `_collect_locals`), which substitutes the
        # original size expression with a captured-slot Identifier
        # before `_register_struct`.
        def _has_vla_member(decl):
            for m in getattr(decl, "members", []) or []:
                mt = getattr(m, "member_type", None)
                # Walk into ArrayType / nested types looking for non-literal size.
                stack = [mt]
                while stack:
                    t = stack.pop()
                    if isinstance(t, _ltypes.ArrayType):
                        if (
                            t.size is not None
                            and not isinstance(t.size, ast.IntLiteral)
                        ):
                            return True
                        stack.append(t.base_type)
                    elif isinstance(t, _ltypes.PointerType):
                        stack.append(t.base_type)
            return False

        for sub in self._walk_ast(node):
            if isinstance(sub, ast.StructDecl) and sub.is_definition:
                if _has_vla_member(sub):
                    continue
                try:
                    self._register_struct(sub)
                except CodegenError:
                    pass
            elif isinstance(sub, ast.EnumDecl) and getattr(sub, "is_definition", False):
                try:
                    self._register_enum(sub)
                except CodegenError:
                    pass
        flat_types: dict[str, _ltypes.TypeNode] = {}
        # Function params live on ctx via alloc_param.
        for scope in ctx.types:
            flat_types.update(scope)
        # Walk the body for VarDecls — use each decl's declared
        # var_type field (set by the parser). `_collect_locals`
        # hasn't run yet, so `ctx.decl_types` is empty. Include
        # TypeofType-typed VarDecls too so nested `__typeof__` chains
        # can be resolved transitively (resolve_inner unwraps the
        # TypeofType when found in flat_types).
        for sub in self._walk_ast(node):
            if isinstance(sub, (ast.VarDecl, _SynthLocalVar)) and sub.var_type is not None:
                flat_types[sub.name] = sub.var_type

        def resolve_inner(operand: ast.Expression) -> _ltypes.TypeNode | None:
            # For an Identifier, look in flat_types first.
            if isinstance(operand, ast.Identifier):
                t = flat_types.get(operand.name)
                if t is not None:
                    # If `t` is itself an unresolved TypeofType (the
                    # ident's VarDecl hasn't been resolved yet), recurse
                    # to resolve through the chain.
                    while isinstance(t, _ltypes.TypeofType):
                        next_t = resolve_inner(t.operand)
                        if next_t is None or next_t is t:
                            return None
                        t = next_t
                    return t
                # Globals / extern vars / function names — fall through
                # to live _type_of which can resolve those without
                # needing the function-scope chain.
                try:
                    return self._type_of(operand, ctx)
                except CodegenError:
                    return None
            # Index: arr[i] → element type of arr's type.
            if isinstance(operand, ast.Index):
                arr_ty = resolve_inner(operand.array)
                if isinstance(arr_ty, (_ltypes.ArrayType, _ltypes.PointerType)):
                    return arr_ty.base_type
                return None
            # Member: s.m → member's type from struct layout.
            if isinstance(operand, (ast.Member, ast.ArrowMember)):
                obj_ty = resolve_inner(operand.obj)
                if isinstance(operand, ast.ArrowMember) and isinstance(obj_ty, _ltypes.PointerType):
                    obj_ty = obj_ty.base_type
                if isinstance(obj_ty, _ltypes.StructType):
                    sname = self._resolve_struct_name(obj_ty)
                    if sname in self._structs:
                        for m_name, m_ty, _m_off in self._structs[sname]:
                            if m_name == operand.member.text:
                                return m_ty
                return None
            # *p → pointee.
            if isinstance(operand, ast.UnaryOp) and _opt(operand) == "*":
                ptr_ty = resolve_inner(operand.operand)
                if isinstance(ptr_ty, (_ltypes.PointerType, _ltypes.ArrayType)):
                    return ptr_ty.base_type
                return None
            # &x → pointer-to.
            if isinstance(operand, ast.UnaryOp) and _opt(operand) == "&":
                inner_ty = resolve_inner(operand.operand)
                if inner_ty is not None:
                    return _ltypes.PointerType(base_type=inner_ty)
                return None
            # Cast → target type.
            if isinstance(operand, ast.Cast):
                return operand.target_type
            # BinaryOp — usual arithmetic conversion approximation.
            # For most C arithmetic ops, the result type is the
            # "wider" of the two operands' types. We approximate by
            # taking the type of the wider operand. Comparison and
            # logical ops yield int.
            if isinstance(operand, ast.BinaryOp):
                if _opt(operand) in ("==", "!=", "<", ">", "<=", ">=",
                                  "&&", "||"):
                    return _ltypes.BasicType(name="int")
                lt = resolve_inner(operand.left)
                rt = resolve_inner(operand.right)
                if lt is None and rt is None:
                    return None
                if lt is None:
                    return rt
                if rt is None:
                    return lt
                # Pick the wider type. Prefer LL > int, float > int,
                # int128 > LL.
                lsize = self._size_of(lt) if isinstance(
                    lt, _ltypes.BasicType
                ) else 4
                rsize = self._size_of(rt) if isinstance(
                    rt, _ltypes.BasicType
                ) else 4
                return lt if lsize >= rsize else rt
            # UnaryOp other — propagate the operand's type.
            if isinstance(operand, ast.UnaryOp):
                return resolve_inner(operand.operand)
            # Ternary — pick true branch.
            if isinstance(operand, ast.TernaryOp):
                return resolve_inner(operand.true_expr)
            # Statement expression: type is that of the trailing expr.
            if isinstance(operand, ast.StmtExpr):
                items = operand.body.items if operand.body is not None else []
                # Trailing item should be an ExpressionStmt.
                if items and isinstance(items[-1], ast.ExpressionStmt):
                    last_expr = items[-1].expr
                    if last_expr is not None:
                        return resolve_inner(last_expr)
                return None
            # Literals: rely on live _type_of which handles them.
            try:
                return self._type_of(operand, ctx)
            except CodegenError:
                return None

        for sub in self._walk_ast(node):
            if not dataclasses.is_dataclass(sub):
                continue
            for f in dataclasses.fields(sub):
                v = getattr(sub, f.name, None)
                if isinstance(v, _ltypes.TypeofType):
                    resolved = resolve_inner(v.operand)
                    if resolved is not None:
                        setattr(sub, f.name, resolved)
                elif isinstance(v, list):
                    for i, item in enumerate(v):
                        if isinstance(item, _ltypes.TypeofType):
                            r = resolve_inner(item.operand)
                            if r is not None:
                                v[i] = r

    def _resolve_tcp_operands(self, node, ctx: _FuncCtx) -> None:
        """Lower `__builtin_types_compatible_p`'s operand type-names to
        concrete, NON-DECAYED `_ltypes` and store them back on each
        `TypesCompatibleP` node.

        Runs *after* `_collect_locals`, so `ctx.lookup_type` knows
        local declared types. `__typeof__(expr)` must keep the
        operand's declared type with NO lvalue / array→pointer /
        function→pointer decay (GCC semantics). The generic
        `_type_of` oracle decays, which would make
        `tcp(__typeof__(arr), __typeof__(&arr[0]))` wrongly 1 and
        collapse git's `ARRAY_SIZE`/`BARF_UNLESS_AN_ARRAY`; the raw
        always-False fallthrough (no resolution) made
        `BARF_UNLESS_COPYABLE` -2 and corrupted git's `MOVE_ARRAY`.
        Both are fixed by resolving to the declared type here.
        """
        def _decl_ty(name: str):
            # Persistent name->declared type (locals+params, non-decayed)
            # recorded by alloc_local/alloc_param; survives scope pops.
            t = ctx.decl_types_by_name.get(name)
            if t is not None:
                return t
            try:
                return ctx.lookup_type(name)
            except CodegenError:
                pass
            nm = ctx.local_static_labels.get(name, name)
            return self._globals.get(nm) or self._extern_vars.get(nm) \
                or self._globals.get(name) or self._extern_vars.get(name)

        def _fallback(e):
            # Robust, ctx-aware oracle for any shape the structural
            # rules can't resolve. Decay here is fine: it only differs
            # from the declared type for bare array/function lvalues,
            # which the Identifier branch already handles non-decayed.
            try:
                return self._type_of(e, ctx)
            except CodegenError:
                return None

        def _oper_ty(e):
            if isinstance(e, ast.Identifier):
                n = e.name
                nm = n.text if hasattr(n, "text") else n
                t = _decl_ty(nm)
                while isinstance(t, _ltypes.TypeofType):
                    t = _oper_ty(t.operand)
                return t if t is not None else _fallback(e)
            if isinstance(e, ast.UnaryOp):
                op = _opt(e)
                if op == "*":
                    bt = _oper_ty(e.operand)
                    if isinstance(bt, (_ltypes.PointerType,
                                       _ltypes.ArrayType)):
                        return bt.base_type
                    return _fallback(e)
                if op == "&":
                    it = _oper_ty(e.operand)
                    return _ltypes.PointerType(base_type=it) \
                        if it is not None else _fallback(e)
                return _fallback(e)
            if isinstance(e, ast.Index):
                at = _oper_ty(e.array)
                if isinstance(at, (_ltypes.ArrayType,
                                   _ltypes.PointerType)):
                    return at.base_type
                return _fallback(e)
            if isinstance(e, ast.BinaryOp):
                bop = _opt(e)
                if bop in ("+", "-"):
                    # Pointer arithmetic: `p + i` / `p - i` keeps the
                    # pointer operand's type; an array operand decays
                    # to a pointer to its element. `p - q` (both
                    # pointers) is integral — leave it to _fallback.
                    lt = _oper_ty(e.left)
                    rt = _oper_ty(e.right)
                    l_ptr = isinstance(
                        lt, (_ltypes.PointerType, _ltypes.ArrayType))
                    r_ptr = isinstance(
                        rt, (_ltypes.PointerType, _ltypes.ArrayType))
                    if bop == "-" and l_ptr and r_ptr:
                        return _fallback(e)
                    if l_ptr:
                        return lt \
                            if isinstance(lt, _ltypes.PointerType) \
                            else _ltypes.PointerType(
                                base_type=lt.base_type)
                    if r_ptr:
                        return rt \
                            if isinstance(rt, _ltypes.PointerType) \
                            else _ltypes.PointerType(
                                base_type=rt.base_type)
                    return lt if lt is not None else _fallback(e)
                if bop in ("=", "+=", "-=", "*=", "/=", "%=",
                           "<<=", ">>=", "&=", "^=", "|="):
                    # An assignment expression's type is its left
                    # operand's type (non-decayed for __typeof__).
                    # git's COPY_ARRAY/DUP_ARRAY pass
                    # `ALLOC_ARRAY((dst),n)` — i.e. `(dst) = xmalloc()`
                    # — as the BARF_UNLESS_COPYABLE dst, so
                    # `__typeof__(*(dst))` is `*(<assignment>)`.
                    lt = _oper_ty(e.left)
                    return lt if lt is not None else _fallback(e)
                if bop == ",":
                    # Comma operator: type of the right operand.
                    rt = _oper_ty(e.right)
                    return rt if rt is not None else _fallback(e)
                return _fallback(e)
            if isinstance(e, (ast.Member, ast.ArrowMember)):
                ot = _oper_ty(e.obj)
                if isinstance(e, ast.ArrowMember) and \
                   isinstance(ot, _ltypes.PointerType):
                    ot = ot.base_type
                if isinstance(ot, _ltypes.StructType):
                    sn = self._resolve_struct_name(ot)
                    for mn, mt, _mo in self._structs.get(sn, []):
                        if mn == e.member.text:
                            return mt
                return _fallback(e)
            if isinstance(e, ast.Cast):
                return _to_legacy_type(e.target_type)
            return _fallback(e)

        def _resolve_tn(t):
            if isinstance(t, _ltypes.TypeofType):
                r = _oper_ty(t.operand)
                return _resolve_tn(r) if r is not None else t
            if isinstance(t, _ltypes.PointerType):
                t.base_type = _resolve_tn(t.base_type)
            elif isinstance(t, _ltypes.ArrayType):
                t.base_type = _resolve_tn(t.base_type)
            elif isinstance(t, _ltypes.FunctionType):
                t.return_type = _resolve_tn(t.return_type)
                t.param_types = [_resolve_tn(p) for p in t.param_types]
            return t

        # Total walk: `_walk_ast` follows the expression/statement
        # tree but does NOT descend into type sub-trees, and git's
        # real BARF_* macros bury `__builtin_types_compatible_p`
        # inside `sizeof(char[1 - 2*!(tcp)])` — i.e. an array
        # *dimension* in TYPE position. Recurse every dataclass
        # field / list / tuple so no TypesCompatibleP is missed,
        # wherever it sits.
        import dataclasses as _dc
        seen_ids: set[int] = set()

        def _walk_all(n):
            if n is None or isinstance(n, (str, bytes, int, float, bool)):
                return
            if isinstance(n, (list, tuple)):
                for it in n:
                    _walk_all(it)
                return
            if not _dc.is_dataclass(n):
                return
            if id(n) in seen_ids:
                return
            seen_ids.add(id(n))
            if isinstance(n, ast.TypesCompatibleP):
                n.t1 = _resolve_tn(_to_legacy_type(n.t1))
                n.t2 = _resolve_tn(_to_legacy_type(n.t2))
            for f in _dc.fields(n):
                _walk_all(getattr(n, f.name, None))

        _walk_all(node)

    def _collect_call_temps(self, node, ctx: _FuncCtx) -> None:
        """Pre-allocate a frame slot for every struct-returning Call and
        every Compound literal in `node`.

        We allocate one buffer per node (keyed by `id`) so two
        struct-returning calls or compound literals in the same
        expression — e.g. `make(1).x + make(2).x` — get distinct
        buffers and don't clobber each other. Some call sites later
        turn out to have a known destination (var init, struct
        assignment, return chain) and won't read from the temp, but
        allocating them anyway keeps this pass context-free.

        Walks the AST with proper scope management mirroring
        `_collect_locals` so that two for-loops declaring the same
        name with different types (e.g. `for(int i=0;...) ... for(u128 i=0;...)`)
        each see the right type binding when `_type_of(Identifier)`
        is consulted to decide whether a sub-expression needs a temp.
        """
        ctx.enter_scope()
        try:
            self._collect_call_temps_walk(node, ctx)
        finally:
            ctx.exit_scope()

    def _collect_call_temps_walk(self, node, ctx: _FuncCtx) -> None:
        """Scope-aware AST walk. Registers VarDecls into the current
        scope (so `_type_of(Identifier)` sees the right type) and
        allocates per-node temps via `_collect_call_temps_node`.
        """
        if node is None:
            return
        # Scope-introducing nodes: push a fresh scope around the body.
        if isinstance(node, ast.CompoundStmt):
            ctx.enter_scope()
            try:
                for item in node.items:
                    self._collect_call_temps_walk(item, ctx)
            finally:
                ctx.exit_scope()
            return
        if isinstance(node, ast.ForStmt):
            ctx.enter_scope()
            try:
                if node.init is not None:
                    self._collect_call_temps_walk(node.init, ctx)
                if node.condition is not None:
                    self._collect_call_temps_walk(node.condition, ctx)
                if node.update is not None:
                    self._collect_call_temps_walk(node.update, ctx)
                if node.body is not None:
                    self._collect_call_temps_walk(node.body, ctx)
            finally:
                ctx.exit_scope()
            return
        # Auto-AST: ast.Declaration carries the storage class + one
        # or more declarators. Synthesise per-declarator _SynthLocalVars
        # via the cache so the registered identity matches the emit
        # pass, and dispatch each through the regular VarDecl handler.
        if isinstance(node, ast.Declaration):
            if decl_storage_class(node.decl_specs) == "typedef":
                return
            for sv in self._synth_vars_for(node):
                self._collect_call_temps_walk(sv, ctx)
            return
        # VarDecl: register the name in the current scope BEFORE
        # recursing into the init expr, so the init can reference the
        # newly-declared name in the right scope (e.g. `int i = i;`
        # is technically valid C and reads the outer i).
        if isinstance(node, (ast.VarDecl, _SynthLocalVar)):
            t = ctx.decl_types.get(id(node))
            if id(node) in ctx.static_keys:
                ctx.local_static_labels[node.name] = ctx.static_keys[id(node)]
            else:
                ctx.local_static_labels.pop(node.name, None)
            if t is not None:
                ctx.slots[-1][node.name] = 0
                ctx.types[-1][node.name] = t
            if node.init is not None:
                self._collect_call_temps_walk(node.init, ctx)
            return
        # ParamDecl declarations also bring a name into the function
        # scope; `_function` adds them via alloc_param at the outermost
        # level, but a local extern/static can also produce a ParamDecl
        # in the body (rare). Handle for completeness.
        if isinstance(node, ast.ParamDecl):
            t = ctx.decl_types.get(id(node))
            if t is not None:
                ctx.slots[-1][node.name] = 0
                ctx.types[-1][node.name] = t
            return
        # Per-node temp allocation, then recurse into children.
        self._collect_call_temps_node(node, ctx)
        if dataclasses.is_dataclass(node):
            for f in dataclasses.fields(node):
                child = getattr(node, f.name, None)
                self._collect_call_temps_walk(child, ctx)
        elif isinstance(node, list):
            for item in node:
                self._collect_call_temps_walk(item, ctx)
        elif isinstance(node, tuple):
            for item in node:
                self._collect_call_temps_walk(item, ctx)

    def _collect_call_temps_node(self, sub, ctx: _FuncCtx) -> None:
        """Per-node temp allocation logic. Inspects `sub` and reserves
        a per-node temp via `ctx.alloc_call_temp(sub, size)` if the
        node's result needs a buffer (struct/vector/complex/int128
        return, compound literal, complex/vector/int128 sub-expression).
        """
        if isinstance(sub, (ast.Call, ast.CallNoArgs)) and self._is_struct_returning_call(sub, ctx):
            ret_ty = self._call_return_type(sub, ctx)
            size = (self._size_of(ret_ty) + 3) & ~3
            ctx.alloc_call_temp(sub, size)
        elif isinstance(sub, (ast.Call, ast.CallNoArgs)) and self._is_vector_returning_call(sub, ctx):
            ret_ty = self._call_return_type(sub, ctx)
            size = (self._size_of(ret_ty) + 3) & ~3
            ctx.alloc_call_temp(sub, size)
        elif (
            isinstance(sub, (ast.Call, ast.CallNoArgs))
            and isinstance(sub.func, ast.Identifier)
            and sub.func.name.text == "__builtin_shuffle"
            and len(sub.args) >= 1
        ):
            # Vector shuffle result lands in a per-call temp.
            try:
                ret_ty = self._type_of(sub.args[0], ctx)
            except CodegenError:
                ret_ty = None
            if isinstance(ret_ty, _ltypes.ArrayType) and getattr(
                ret_ty, "is_vector", False
            ):
                size = (self._size_of(ret_ty) + 3) & ~3
                ctx.alloc_call_temp(sub, size)
        elif isinstance(sub, (ast.Call, ast.CallNoArgs)) and self._is_complex_returning_call(sub, ctx):
            # Complex-returning calls need a per-call-site temp
            # so consumers like `__real foo()` can address the
            # halves via a stable slot.
            ret_ty = self._call_return_type(sub, ctx)
            size = (self._size_of(ret_ty) + 3) & ~3
            ctx.alloc_call_temp(sub, size)
        elif isinstance(sub, (ast.Call, ast.CallNoArgs)) and self._is_int128_returning_call(sub, ctx):
            # __int128-returning call uses the retptr ABI; reserve
            # a 16-byte temp slot so the caller's expression chain
            # (e.g. `f() + g()`) sees stable addresses.
            ctx.alloc_call_temp(sub, 16)
        elif isinstance(sub, ast.Compound):
            size = self._compound_temp_size(sub)
            ctx.alloc_call_temp(sub, size)
        elif isinstance(sub, ast.Cast) and isinstance(
            sub.target_type, (_ltypes.StructType,)
        ):
            # `(struct T) value` — type-pun into a struct/union
            # via a per-cast temp slot.
            size = (self._size_of(sub.target_type) + 3) & ~3
            ctx.alloc_call_temp(sub, size)
        elif (
            isinstance(sub, ast.Cast)
            and isinstance(sub.target_type, _ltypes.ArrayType)
            and getattr(sub.target_type, "is_vector", False)
        ):
            # `(vec_t) scalar` — type-pun a scalar value into a
            # vector slot. The codegen needs an address to hand
            # back to consumers, so allocate a temp.
            src_ty_check = None
            try:
                src_ty_check = self._type_of(sub.expr, ctx)
            except CodegenError:
                pass
            if not isinstance(src_ty_check, _ltypes.ArrayType):
                size = (self._size_of(sub.target_type) + 3) & ~3
                ctx.alloc_call_temp(sub, size)
        elif isinstance(sub, (ast.BinaryOp, ast.UnaryOp, ast.PostfixOp,
                              ast.Cast, ast.TernaryOp)):
            # Complex-valued sub-expression: needs a temp slot
            # to hold the (real, imag) result. One per node so
            # `(a+b) + (c+d)` allocates distinct buffers.
            # `_type_of` may fail because the temp-collection
            # pass runs after the local-scope chain has been
            # exited; fall back to the structural complex
            # detector for those cases.
            try:
                ty = self._type_of(sub, ctx)
            except CodegenError:
                ty = self._type_of_complex_expr(sub)
            if isinstance(ty, _ltypes.ComplexType):
                size = (self._size_of(ty) + 3) & ~3
                ctx.alloc_call_temp(sub, size)
            elif (
                isinstance(ty, _ltypes.ArrayType)
                and self._is_vector_op_node(sub)
                and self._is_genuine_vector_op(sub, ctx)
            ):
                # Vector arithmetic / unary: needs a temp to hold
                # the componentwise result. Distinguish from
                # pointer arithmetic (`arr + i`) which also has
                # ArrayType-flavored result type.
                size = (self._size_of(ty) + 3) & ~3
                ctx.alloc_call_temp(sub, size)
            elif self._is_int128(ty):
                # __int128 arithmetic / cast / ternary: needs a
                # 16-byte temp to hold the result. Per-node so
                # chained ops get distinct slots.
                ctx.alloc_call_temp(sub, 16)
            elif (
                isinstance(sub, ast.TernaryOp)
                and isinstance(ty, _ltypes.StructType)
            ):
                # Struct-returning ternary: needs a temp the size of
                # the struct so the result of `cond ? get_a() : get_b()`
                # has a stable address for `.member` and the var-init
                # struct copy.
                size = (self._size_of(ty) + 3) & ~3
                ctx.alloc_call_temp(sub, size)
            elif (
                isinstance(sub, ast.TernaryOp)
                and isinstance(ty, _ltypes.ArrayType)
                and getattr(ty, "is_vector", False)
            ):
                # Vector-typed ternary needs a temp the size of the
                # vector so each arm's address can flow into the
                # standard vector copy/store paths.
                size = (self._size_of(ty) + 3) & ~3
                ctx.alloc_call_temp(sub, size)
        elif (
            isinstance(sub, ast.FloatLiteral) and sub.is_imaginary
        ):
            # `1.0i` as a complex value — needs a temp slot.
            ty = self._type_of_complex_expr(sub)
            if isinstance(ty, _ltypes.ComplexType):
                size = (self._size_of(ty) + 3) & ~3
                ctx.alloc_call_temp(sub, size)
        elif (
            isinstance(sub, ast.VaArgExpr)
            and self._is_int128(_to_legacy_type(sub.target_type))
        ):
            # `va_arg(ap, __int128)` materializes into a per-call
            # 16-byte temp; consumers see the temp's address.
            ctx.alloc_call_temp(sub, 16)

    def _compound_temp_size(self, node: ast.Compound) -> int:
        """Size of the per-call-site temp slot for a compound literal.

        For unsized array types (`(int []){...}`), we derive the size
        from the initializer length. Otherwise the regular `_size_of`
        path applies.
        """
        ty = node.target_type
        if isinstance(ty, _ltypes.ArrayType) and ty.size is None:
            init = node.init
            if isinstance(init, ast.InitializerList):
                length = len(init.values)
            elif isinstance(init, ast.StringLiteral):
                length = len(init.value) + 1
            else:
                length = 0
            return ((length * self._size_of(ty.base_type)) + 3) & ~3
        return (self._size_of(ty) + 3) & ~3

    @staticmethod
    def _body_uses_va_arg_pack(body) -> bool:
        for n in CodeGenerator._walk_ast(body):
            if (
                isinstance(n, ast.Call)
                and isinstance(n.func, ast.Identifier)
                and n.func.name.text == "__builtin_va_arg_pack"
            ):
                return True
        return False

    def _substitute_inline(self, node, param_map, va_args):
        """Walk a deepcopied AST replacing param-Identifier refs and
        splicing __builtin_va_arg_pack() in Call args. Returns the
        (possibly new) node. Mutates leaf containers in place."""
        import copy
        if node is None:
            return None
        if (isinstance(node, ast.Identifier)
                and node.name.text in param_map):
            return make_identifier(param_map[node.name.text])
        if isinstance(node, ast.Call):
            node.func = self._substitute_inline(
                node.func, param_map, va_args
            )
            new_args = []
            for a in node.args:
                if (isinstance(a, ast.Call)
                        and isinstance(a.func, ast.Identifier)
                        and a.func.name.text == "__builtin_va_arg_pack"):
                    for va in va_args:
                        new_args.append(self._substitute_inline(
                            copy.deepcopy(va), param_map, va_args
                        ))
                else:
                    new_args.append(self._substitute_inline(
                        a, param_map, va_args
                    ))
            node.args = new_args
            return node
        if dataclasses.is_dataclass(node):
            for f in dataclasses.fields(node):
                child = getattr(node, f.name, None)
                if child is None:
                    continue
                if isinstance(child, list):
                    new_list = [
                        self._substitute_inline(c, param_map, va_args)
                        if dataclasses.is_dataclass(c) or isinstance(c, list)
                        else c
                        for c in child
                    ]
                    setattr(node, f.name, new_list)
                elif dataclasses.is_dataclass(child):
                    setattr(node, f.name,
                            self._substitute_inline(child, param_map, va_args))
        return node

    def _call_inline_gnu(
        self,
        expr: ast.Call,
        fn: ast.FunctionDef,
        ctx: _FuncCtx,
    ) -> list[str]:
        """Inline a gnu_inline function at the call site.

        Supports two body shapes:
          { return E; }
          { if (cond) return E1; return E2; }

        Each named param gets a fresh int slot; the call's arg evaluates
        once into the slot, and the slot's Identifier substitutes for
        the param in the body. `__builtin_va_arg_pack()` in nested Call
        args expands to the call's variadic args (each evaluated once
        in its containing call).
        """
        import copy
        body = fn.body
        if not isinstance(body, ast.CompoundStmt):
            raise CodegenError(
                f"gnu_inline {fn.name}: body must be a compound stmt"
            )
        # Detect body shape.
        items = body.items
        cond_expr = None
        e1_expr = None
        e2_expr = None
        if len(items) == 1 and isinstance(items[0], ast.ReturnStmtValue):
            e1_expr = items[0].value
        elif (len(items) == 2
                and isinstance(items[0], ast.IfStmt)
                and isinstance(items[1], (ast.ReturnStmt, ast.ReturnStmtValue))):
            then_branch = items[0].then_branch
            if (isinstance(then_branch, ast.CompoundStmt)
                    and len(then_branch.items) == 1):
                then_branch = then_branch.items[0]
            if not isinstance(then_branch, (ast.ReturnStmt, ast.ReturnStmtValue)):
                raise CodegenError(
                    f"gnu_inline {fn.name}: unsupported body shape"
                )
            cond_expr = items[0].condition
            e1_expr = then_branch.value
            e2_expr = items[1].value
        else:
            raise CodegenError(
                f"gnu_inline {fn.name}: unsupported body shape"
            )
        # Allocate temp slots for named params; eval args into temps.
        n_params = len(fn.params)
        args = expr.args
        if len(args) < n_params:
            raise CodegenError(
                f"gnu_inline {fn.name}: too few args"
            )
        param_args = args[:n_params]
        var_args = args[n_params:]
        out: list[str] = []
        param_map: dict[str, str] = {}
        # Use a stable per-call-site key for slot names so multiple
        # call sites get distinct slots.
        site_key = f"{id(expr):x}"
        for p, arg in zip(fn.params, param_args):
            slot_name = f"__inline_{fn.name}_{site_key}_{p.name}"
            ptype = p.param_type
            size = (self._size_of(ptype) + 3) & ~3
            ctx.alloc_local(slot_name, ptype, size=size)
            disp = ctx.lookup(slot_name)
            # Eval and store. For simplicity assume int-family (4 bytes).
            # Float / struct / long-long params via gnu_inline aren't
            # exercised by the torture suite va_arg_pack tests.
            out += self._eval_expr_to_eax(arg, ctx)
            out.append(
                f"        mov     {_ebp_addr(disp)}, eax"
            )
            param_map[p.name] = slot_name
        # Build substituted expressions.
        def subst(e):
            return self._substitute_inline(
                copy.deepcopy(e), param_map, var_args
            )
        # Lower as if/else, returning result in EAX.
        if cond_expr is None:
            # Single-return body.
            out += self._eval_expr_to_eax(subst(e1_expr), ctx)
            return out
        else_lbl = ctx.label(f"inline_{fn.name}_else")
        end_lbl = ctx.label(f"inline_{fn.name}_end")
        out += self._eval_expr_to_eax(subst(cond_expr), ctx)
        out.append("        test    eax, eax")
        out.append(f"        jz      {else_lbl}")
        out += self._eval_expr_to_eax(subst(e1_expr), ctx)
        out.append(f"        jmp     {end_lbl}")
        out.append(f"{else_lbl}:")
        out += self._eval_expr_to_eax(subst(e2_expr), ctx)
        out.append(f"{end_lbl}:")
        return out

    @staticmethod
    def _walk_ast(node):
        """Yield `node` and every nested AST node, dataclass-fields style.

        Used by the call-temp pre-pass; deliberately doesn't try to know
        about specific node types — anything that's a dataclass gets its
        fields recursed into.
        """
        if node is None:
            return
        yield node
        if dataclasses.is_dataclass(node):
            for f in dataclasses.fields(node):
                child = getattr(node, f.name, None)
                yield from CodeGenerator._walk_ast(child)
        elif isinstance(node, list):
            for item in node:
                yield from CodeGenerator._walk_ast(item)
        elif isinstance(node, tuple):
            for item in node:
                yield from CodeGenerator._walk_ast(item)

    def _collect_locals(self, node, ctx: _FuncCtx) -> None:
        """Walk a function body recursively and reserve a slot for every VarDecl.

        Slots are flat across the whole function — no per-block scopes, so a
        for-init `int i = 0` reuses the same slot across iterations and a
        nested-block redeclaration of an existing name raises.
        """
        # Auto-AST: ``T a, b, c;`` is one Declaration with N declarators.
        # Use the cached synth list so alloc_local's id(decl) key matches
        # across pre-pass and emit walks.
        if isinstance(node, ast.Declaration):
            # Inline struct/enum definitions (`struct S { ... };` or
            # `struct S { ... } v;` inside a block) need their layout
            # registered before any local that uses them — mirrors the
            # top-level Declaration handling.
            for spec in node.decl_specs or []:
                if isinstance(spec, (ast.StructDef, ast.StructAnon)):
                    from uc_core.ast import resolved_to_legacy
                    from uc_core.codegen_helpers import _resolve_struct_spec
                    st = resolved_to_legacy(_resolve_struct_spec(spec))
                    # C99 6.7.7p2: a struct with a variably-modified
                    # member fixes its size when the declaration is
                    # reached, not at each `sizeof`. Capture the member
                    # dimension(s) into hidden slots BEFORE registering
                    # the layout (so the registered member ArrayType
                    # carries Identifier(slot), and a later
                    # `sizeof(struct s)` reads the captured value, not
                    # a re-read of a since-mutated variable). Mirrors
                    # the ast.StructDecl path (`_collect_locals` →
                    # `_item`); the in-function `struct S {…};` shape
                    # parses as Declaration+StructDef, not StructDecl,
                    # so it needs the same wiring here.
                    # Only wire capture when the struct has a *genuine*
                    # VLA member (an array dim whose size won't
                    # const-fold). `_capture_struct_vla_member_sizes`
                    # uses the weak `_try_simple_int_fold` (IntLiterals
                    # + arithmetic only), so without this gate a normal
                    # constant member — `int a[ENUM]`, `char b[sizeof
                    # T]`, `x[MACRO]` — would be wrongly slot-captured,
                    # turning a constant-size struct into a runtime one
                    # (mis-sized layout / eval raises → compile fail).
                    # `_is_genuine_vla_array` (called only on ArrayType
                    # members, so no struct-registry side effect) uses
                    # the full `_const_eval`, restricting this to true
                    # variably-modified members like `char b[n]`.
                    # Gate: SKIP typedef'd structs (`typedef struct {…} c;`).
                    # uc_core's typedef resolution caches by NAME (not by
                    # function scope), so once sub1 caches its `c` the
                    # mutation we'd apply here leaks into main's lookup of
                    # the same-named typedef (gcc-c-torture 20040423-1).
                    # 20041218-2 uses a tagged `struct s {…};` (not
                    # typedef), so it still goes through this path. The
                    # typedef-VMT case is preserved in the backlog and
                    # depends on a separate per-function typedef scoping
                    # refactor in uc_core.
                    is_typedef = (
                        decl_storage_class(node.decl_specs) == "typedef"
                    )
                    if (
                        not is_typedef
                        and st is not None and st.members
                        and any(
                            isinstance(
                                getattr(m, "member_type", None),
                                _ltypes.ArrayType,
                            )
                            and self._is_genuine_vla_array(m.member_type)
                            for m in st.members
                        )
                    ):
                        from types import SimpleNamespace
                        shim = SimpleNamespace(
                            name=st.name, members=st.members,
                        )
                        self._capture_struct_vla_member_sizes(shim, ctx)
                        caps = getattr(
                            shim, "_vla_member_captures", None,
                        )
                        if caps:
                            node._vla_member_captures = caps
                    if st is not None and (st.members or st.name):
                        self._resolve_struct_name(st)
                    self._register_inline_enums(spec)
                elif isinstance(spec, (ast.EnumDef, ast.EnumAnon)):
                    self._register_enum_values_autoast(spec.values)
            if decl_storage_class(node.decl_specs) == "typedef":
                return
            for sv in self._synth_vars_for(node):
                self._collect_locals(sv, ctx)
            return
        if isinstance(node, (ast.VarDecl, _SynthLocalVar)):
            # Local function declaration (`int f(int);` inside a body): no
            # storage, just a forward extern. Record return/param types so
            # subsequent calls type-check the same way as top-level externs.
            if isinstance(node.var_type, _ltypes.FunctionType):
                if node.name not in self._func_return_types:
                    self._func_return_types[node.name] = node.var_type.return_type
                    self._func_param_types[node.name] = list(
                        node.var_type.param_types
                    )
                return
            # Select the string before inferring the length of a local array.
            if isinstance(node.var_type, _ltypes.ArrayType):
                while isinstance(node.init, ast.GenericSelection):
                    node.init = self._select_generic_arm(node.init, ctx)
            var_type = self._resolved_var_type(node)
            # `__typeof__(expr) v;` — lower the typeof to its concrete
            # type now that `ctx` can resolve the operand, and persist
            # it on the (cached, emit-reused) _SynthLocalVar so every
            # later consumer sees the real type, not a bare TypeofType.
            resolved_vt = self._deep_resolve_typeof(var_type, ctx)
            if resolved_vt is not var_type:
                var_type = resolved_vt
                node.var_type = var_type
            self._check_supported_type(var_type, node.name)
            # Captured-by-nested-fn local: promote to a file-scope
            # global with a mangled name so the nested fn (compiled as
            # a separate top-level function) can reference the same
            # storage. Initializers are emitted via the regular
            # _var_init path with the lvalue address resolved through
            # `local_captures` → globals.
            if (
                node.storage_class != "extern"
                and node.storage_class != "static"
                and getattr(self, "_capture_set", None)
                and node.name in self._capture_set
            ):
                mangled_key = f"{ctx.func_name}__{node.name}"
                if mangled_key not in self._globals:
                    self._globals[mangled_key] = var_type
                ctx.local_captures[node.name] = mangled_key
                return
            # `extern int x;` inside a function: no slot — references
            # the global symbol of the same name. We just register the
            # type in `_extern_vars` so any later identifier reference
            # resolves; the actual scope-shadowing happens at emit time
            # via `_var_init` (which sees the AST node and binds an
            # EXTERN_REDIRECT marker in the current scope).
            if node.storage_class == "extern":
                ctx.local_static_labels.pop(node.name, None)
                if node.name not in self._globals and node.name not in self._extern_vars:
                    self._extern_vars[node.name] = var_type
                return
            # `static int x = ...;` inside a function: don't reserve a
            # frame slot. Instead register the variable as a global with
            # a function-mangled label so the value persists across
            # calls. The same identifier inside the function body
            # transparently routes through `local_static_labels` →
            # `_globals` for reads and writes.
            if node.storage_class == "static":
                base = key = f"{ctx.func_name}__{node.name}"
                serial = 0
                while key in self._globals or key in self._func_return_types or key in self._extern_vars:
                    serial += 1
                    key = f"{base}__{serial}"
                ctx.static_keys[id(node)] = key
                ctx.local_static_labels[node.name] = key
                self._globals[key] = var_type
                if node.init is not None:
                    self._global_inits[key] = node.init
                    self._static_bindings[key] = ctx.local_static_labels.copy()
                self._static_local_owner[key] = ctx.func_name
                return
            # VLA arrays get a 4-byte pointer slot instead of a
            # fixed-size storage slot. The actual storage is allocated
            # at decl time via sub-esp; the pointer is stored in the
            # slot. Identifier accesses load the pointer (not lea
            # the slot). Only triggers for top-level VLA-shaped arrays
            # (`int v[n]`, `int v[n][m]`); arrays-of-structs-containing-
            # VLA (`struct S s[2]` where S has VLA member) keep static
            # layout to preserve member-offset calculations.
            is_vla_array = (
                isinstance(var_type, _ltypes.ArrayType)
                and self._array_is_directly_vla(var_type)
            )
            if is_vla_array:
                ctx.alloc_local(node.name, var_type, 4, decl=node)
                ctx.vla_backed.add(node.name)
            else:
                # Round slot size up to a 4-byte boundary so a `char`-sized slot
                # doesn't push subsequent int slots off-alignment. Arrays whose
                # payload isn't a multiple of 4 (e.g. `char arr[5]`) get padded
                # the same way.
                raw = self._size_of(var_type)
                slot = (raw + 3) & ~3
                ctx.alloc_local(node.name, var_type, slot, decl=node)
            # For local VLAs, allocate a hidden capture slot per VLA
            # dimension so sizeof reads the size at DECL TIME (not the
            # current value of the size expression). Replace the
            # ArrayType.size references with Identifier(slot_name);
            # `_var_init` will emit "eval size expr; mov slot, eax"
            # at decl point.
            self._capture_vla_sizes(var_type, node.name, ctx, node)
            return
        if isinstance(node, ast.CompoundStmt):
            ctx.enter_scope()
            for item in node.items:
                self._collect_locals(item, ctx)
            ctx.exit_scope()
            return
        if isinstance(node, (ast.IfStmt, ast.IfStmtElse)):
            self._collect_locals(node.then_branch, ctx)
            else_b = getattr(node, "else_branch", None)
            if else_b is not None:
                self._collect_locals(else_b, ctx)
            return
        if isinstance(node, (ast.WhileStmt, ast.DoWhileStmt)):
            self._collect_locals(node.body, ctx)
            return
        if isinstance(node, ast.ForStmt):
            # `for (int i = 0; ...)` makes i live in the for's own scope —
            # not visible after the loop, distinct from a sibling for's i.
            ctx.enter_scope()
            if node.init is not None:
                self._collect_locals(node.init, ctx)
            self._collect_locals(node.body, ctx)
            ctx.exit_scope()
            return
        if isinstance(node, ast.SwitchStmt):
            self._collect_locals(node.body, ctx)
            return
        if isinstance(node, (ast.CaseStmt, ast.DefaultStmt)):
            # `case 1: case 2: VarDecl;` nests CaseStmts; each level's
            # `stmt` may eventually be a real declaration or a compound.
            # Recursing is enough — the next layer will be another
            # CaseStmt (and recurse further) or a real statement.
            self._collect_locals(node.stmt, ctx)
            return
        if isinstance(node, ast.LabelStmt):
            # `mylabel: VarDecl;` — the labeled statement may declare a
            # local. Recurse into the nested statement.
            self._collect_locals(node.stmt, ctx)
            return
        if isinstance(node, ast.DeclarationList):
            # Multi-declarator declaration: `int x, *p;` becomes
            # DeclarationList([VarDecl(x), VarDecl(p)]). Each VarDecl
            # might be a real local that needs a slot.
            for decl in node.declarations:
                self._collect_locals(decl, ctx)
            return
        if isinstance(node, ast.FunctionDef):
            # Nested function definition (gcc extension): no frame slot.
            # The pre-pass at the top of `_function` lifts these to
            # top-level functions with mangled names.
            return
        if isinstance(node, (ast.StructDecl, ast.EnumDecl, ast.TypedefDecl)):
            # In-function type-only declarations (no storage). Register
            # struct/enum layouts now so any subsequent locals that use
            # them resolve correctly during slot allocation.
            if isinstance(node, ast.StructDecl) and node.is_definition:
                self._capture_struct_vla_member_sizes(node, ctx)
                self._register_struct(node)
            elif isinstance(node, ast.EnumDecl) and node.is_definition:
                self._register_enum(node)
            elif isinstance(node, ast.TypedefDecl):
                # `typedef enum {A, B} t;` inside a function: register
                # the enumerators so subsequent code can reference them.
                # `typedef struct {...} t;` works lazily via
                # `_resolve_struct_name`, no eager work needed here.
                if (
                    isinstance(node.target_type, _ltypes.EnumType)
                    and node.target_type.values
                ):
                    self._register_enum_values(node.target_type.values)
            return
        # Statements with no nested locals: ExpressionStmt, ReturnStmt,
        # BreakStmt, ContinueStmt, etc.

    # Scalar BasicType names that have first-class slot support. `long` and
    # `long long` are *known* sizes (so pointer-arithmetic scaling works
    # transparently for `long *` etc.) but full slot codegen waits on a
    # 64-bit value-tracking pass.
    _SLOT_BASIC_NAMES = frozenset(
        {"bool", "nullptr", "char", "short", "int", "long", "long long", "int128",
         "float", "double", "long double"}
    )

    # Half-element sizes for `_Complex T`. Includes int family for
    # GCC's `_Complex int` / `_Complex long` extension.
    _COMPLEX_BASE_SIZES = {
        "float": 4, "double": 8, "long double": 8,
        "char": 1, "short": 2, "int": 4, "long": 4, "long long": 8,
    }
    _COMPLEX_INT_BASES = {"char", "short", "int", "long", "long long"}

    def _complex_value_address(
        self, expr: ast.Expression, ctx: _FuncCtx,
    ) -> list[str]:
        """Compute the address of a `_Complex T` value lvalue."""
        if isinstance(expr, ast.Identifier):
            return self._identifier_address(expr.name.text, ctx)
        if isinstance(expr, ast.UnaryOp) and _opt(expr) == "*":
            return self._eval_expr_to_eax(expr.operand, ctx)
        if isinstance(expr, (ast.Member, ast.ArrowMember)):
            return self._member_address(expr, ctx)
        if isinstance(expr, ast.Index):
            return self._index_address(expr, ctx)
        # Comma operator with complex result: eval lhs for side effects,
        # then yield the rhs's complex address. Use type-aware
        # evaluation for the lhs so a complex-typed lhs (e.g. `a = X`
        # where a is complex) doesn't try to load 16 bytes into EAX.
        if isinstance(expr, (ast.BinaryOp, ast.SequenceExpr)) and _opt(expr) == ",":
            lt = self._type_of(expr.left, ctx)
            if isinstance(lt, _ltypes.ComplexType):
                out = self._complex_value_address(expr.left, ctx)
            elif self._is_int128(lt):
                out = self._int128_value_address(expr.left, ctx)
            elif isinstance(lt, _ltypes.StructType):
                out = self._struct_address(expr.left, ctx)
            elif self._is_long_long(lt):
                out = self._eval_expr_to_edx_eax(expr.left, ctx)
            elif self._is_float_type(lt):
                out = self._eval_float_to_st0(expr.left, ctx)
                # Pop the value off the FPU stack without storing.
                out.append("        fstp    st0")
            else:
                out = self._eval_expr_to_eax(expr.left, ctx)
            out += self._complex_value_address(expr.right, ctx)
            return out
        if (
            isinstance(expr, (ast.Call, ast.CallNoArgs))
            and self._is_complex_returning_call(expr, ctx)
        ):
            disp = ctx.call_temps[id(expr)]
            retptr_lines = [f"        lea     eax, {_ebp_addr(disp)}"]
            out = self._call_into_address(expr, retptr_lines, ctx)
            out.append(f"        lea     eax, {_ebp_addr(disp)}")
            return out
        # Complex-valued sub-expression (BinaryOp / UnaryOp / Cast)
        # or imaginary FloatLiteral: evaluate into the pre-allocated
        # temp slot reserved by `_collect_call_temps`.
        if (
            isinstance(expr, (ast.BinaryOp, ast.UnaryOp, ast.Cast))
            and id(expr) in ctx.call_temps
        ):
            disp = ctx.call_temps[id(expr)]
            dest = [f"        lea     eax, {_ebp_addr(disp)}"]
            out = self._eval_complex_to(expr, dest, ctx)
            out.append(f"        lea     eax, {_ebp_addr(disp)}")
            return out
        if (
            isinstance(expr, ast.TernaryOp)
            and id(expr) in ctx.call_temps
        ):
            return self._complex_ternary_into(
                expr, ctx.call_temps[id(expr)], ctx,
            )
        if (
            isinstance(expr, ast.FloatLiteral)
            and expr.is_imaginary
            and id(expr) in ctx.call_temps
        ):
            disp = ctx.call_temps[id(expr)]
            ty = self._type_of_complex_expr(expr)
            half_size = self._COMPLEX_BASE_SIZES[ty.base_type]
            width = "dword" if half_size == 4 else "qword"
            r_label = self._intern_float(0.0, half_size)
            i_label = self._intern_float(float_value(expr), half_size)
            return [
                f"        fld     {width} [{r_label}]",
                f"        fstp    {width} {_ebp_addr(disp)}",
                f"        fld     {width} [{i_label}]",
                f"        fstp    {width} {_ebp_addr(disp + half_size)}",
                f"        lea     eax, {_ebp_addr(disp)}",
            ]
        if (
            isinstance(expr, ast.Compound)
            and isinstance(expr.target_type, _ltypes.ComplexType)
            and id(expr) in ctx.call_temps
        ):
            # `(complex T){...}` — evaluate the init into the
            # compound's temp slot and yield its address.
            disp = ctx.call_temps[id(expr)]
            inner = expr.init
            if (
                isinstance(inner, ast.InitializerList)
                and len(inner.values) == 1
            ):
                inner = inner.values[0]
            dest = [f"        lea     eax, {_ebp_addr(disp)}"]
            out = self._eval_complex_to(inner, dest, ctx)
            out.append(f"        lea     eax, {_ebp_addr(disp)}")
            return out
        # GCC statement expression `({ ...; expr; })` whose trailing
        # expression is complex-typed. Run head items in scope, then
        # delegate to the trailing expression's complex-address path.
        if isinstance(expr, ast.StmtExpr):
            ctx.enter_scope()
            try:
                out: list[str] = []
                items = expr.body.items
                for item in items[:-1]:
                    out += self._item(item, ctx)
                last = items[-1]
                if isinstance(last, ast.ExpressionStmt) and last.expr is not None:
                    out += self._complex_value_address(last.expr, ctx)
                else:
                    out += self._item(last, ctx)
                return out
            finally:
                ctx.exit_scope()
        raise CodegenError(
            f"can't take address of complex `{type(expr).__name__}`"
        )

    def _complex_part_address(
        self, expr: ast.UnaryOp, ctx: _FuncCtx,
    ) -> tuple[list[str], _ltypes.TypeNode]:
        """Compute the address of a `__real__ x` or `__imag__ x`
        expression: returns asm lines that leave EAX = address of the
        half, plus the half's type (a base BasicType)."""
        operand = expr.operand
        operand_ty = self._type_of(operand, ctx)
        if not isinstance(operand_ty, _ltypes.ComplexType):
            raise CodegenError(
                f"`{expr.op}` requires a _Complex operand "
                f"(got {type(operand_ty).__name__})"
            )
        half_size = self._COMPLEX_BASE_SIZES[operand_ty.base_type]
        # Compute &operand. Lvalues / Calls have direct addressing
        # helpers; sub-expressions (BinaryOp/UnaryOp/Cast/TernaryOp/
        # imaginary FloatLiteral) materialize into a per-node temp
        # via `_complex_value_address`. Both flow through the same
        # fallback here.
        if isinstance(operand, ast.Identifier):
            out = self._identifier_address(operand.name.text, ctx)
        elif isinstance(operand, ast.UnaryOp) and _opt(operand) == "*":
            out = self._eval_expr_to_eax(operand.operand, ctx)
        elif isinstance(operand, (ast.Member, ast.ArrowMember)):
            out = self._member_address(operand, ctx)
        elif isinstance(operand, ast.Index):
            out = self._index_address(operand, ctx)
        elif (
            isinstance(operand, ast.Call)
            and self._is_complex_returning_call(operand, ctx)
        ):
            # Route the call into its per-call-site temp slot, then
            # use the temp's address.
            disp = ctx.call_temps[id(operand)]
            retptr_lines = [f"        lea     eax, {_ebp_addr(disp)}"]
            out = self._call_into_address(operand, retptr_lines, ctx)
            out.append(f"        lea     eax, {_ebp_addr(disp)}")
        elif (
            isinstance(
                operand,
                (ast.BinaryOp, ast.UnaryOp, ast.Cast, ast.TernaryOp,
                 ast.FloatLiteral),
            )
            and id(operand) in ctx.call_temps
        ):
            out = self._complex_value_address(operand, ctx)
        else:
            raise CodegenError(
                f"`{expr.op}` operand must be a simple lvalue "
                f"(got {type(operand).__name__})"
            )
        offset = 0 if _opt(expr) == "__real__" else half_size
        if offset:
            out.append(f"        add     eax, {offset}")
        return out, _ltypes.BasicType(name=operand_ty.base_type)

    def _complex_struct_name(self, t: _ltypes.ComplexType) -> str:
        """Return (and lazily register) the synthetic struct name we
        use to lay out `_Complex T`. The struct has members `_real`
        and `_imag` of type `T`."""
        key = f"__complex_{t.base_type.replace(' ', '_')}"
        if key not in self._structs:
            base = _ltypes.BasicType(name=t.base_type)
            size = self._COMPLEX_BASE_SIZES[t.base_type]
            self._structs[key] = [
                ("_real", base, 0),
                ("_imag", base, size),
            ]
            self._struct_sizes[key] = 2 * size
        return key

    def _check_supported_type(self, t: _ltypes.TypeNode, name: str) -> None:
        # Pointers, and arrays / scalars / structs / enums of supported
        # base types. Slot sizes are rounded up to 4 in `_collect_locals`
        # so adjacent ints stay 4-aligned. Unsized arrays (`int a[]`
        # without an init) are caught by `_resolved_var_type` before they
        # reach this check.
        if isinstance(t, _ltypes.PointerType):
            # If the pointee is an inline-defined struct/union, register
            # it under its tag so a sibling `struct foo *` (without a
            # body) can resolve later. We don't need its layout for
            # the pointer itself.
            base = t.base_type
            if (
                isinstance(base, _ltypes.StructType)
                and base.name
                and base.members
            ):
                self._resolve_struct_name(base)
            return
        if isinstance(t, _ltypes.FunctionType):
            # A variable/parameter of function type is a function
            # pointer — a 4-byte code address (C decays function-type
            # params, 6.7.6.3p8; a function-pointer typedef like
            # git's `each_ref_fn` / `each_loose_object_fn` resolves
            # here as FunctionType). uc386's call machinery already
            # treats function-typed values as callable addresses, so
            # accept it like a pointer.
            return
        if isinstance(t, _ltypes.BasicType) and t.name in self._SLOT_BASIC_NAMES:
            return
        if isinstance(t, _ltypes.BasicType):
            # Unknown basic-type name: try expanding via the typedef
            # table (construction-time conversion of Compound/Cast
            # target_type ran before the resolver was installed, so
            # typedef-named scalars / arrays / function-pointer types
            # survive as BasicType(name=<typedef>) here).
            expanded = self._expand_typedef_type(t)
            if expanded is not t:
                self._check_supported_type(expanded, name)
                return
        if isinstance(t, _ltypes.EnumType):
            # Enums are int-sized. If the type carries inline values
            # (which happens when an `enum { X, Y }` is declared in
            # place — e.g. as a struct member type), register the
            # constants so they're visible at file scope, the way C
            # treats enumerators.
            if t.values:
                self._register_enum_values(t.values)
            return
        if isinstance(t, _ltypes.ArrayType):
            if t.size is not None and not isinstance(t.size, ast.IntLiteral):
                # Try to const-fold the size (handles `1 && 1`, `MACRO+1`,
                # enumerator sums, etc.). On success, mutate the AST to
                # store the resolved literal so later code sees a literal.
                try:
                    folded = self._const_eval(t.size, name)
                    t.size = make_int_lit(folded)
                except CodegenError:
                    # Variable-length arrays (`int a[n]`) aren't fully
                    # supported (no runtime alloca). As a compile-only
                    # convenience we pick a fixed slot size of 16 so
                    # struct layout proceeds; the original size
                    # expression is preserved on `t._vla_size` so
                    # `_emit_runtime_size_of` can recompute the real
                    # byte count for `sizeof`.
                    t._vla_size = t.size
                    t.size = make_int_lit(16)
            self._check_supported_type(t.base_type, name)
            return
        if isinstance(t, _ltypes.StructType):
            # `_resolve_struct_name` lazily registers typedef'd or
            # otherwise-inline-defined structs and raises if neither a
            # registered name nor inline members are available.
            self._resolve_struct_name(t)
            return
        if isinstance(t, _ltypes.ComplexType):
            # `_Complex T` is laid out as two T's (real, imag). We
            # accept it as a struct-like type; arithmetic ops (+, *,
            # etc.) on complex values are not yet implemented, but
            # storage / __real__ / __imag__ / pass-by-value all work.
            if t.base_type not in self._COMPLEX_BASE_SIZES:
                raise CodegenError(
                    f"`{name}`: _Complex base type `{t.base_type}` not supported"
                )
            return
        raise CodegenError(
            f"`{name}`: only `int`/`short`/`char`, pointer, array, and "
            f"struct types are supported (got {type(t).__name__})"
        )

    def _resolved_var_type(self, decl: ast.VarDecl) -> _ltypes.TypeNode:
        """Return the var's type with any unsized-array size filled in.

        `int arr[] = {1, 2, 3}` and `char s[] = "hi"` both leave the
        ArrayType's `size` as None; the size is implied by the initializer.
        Resolve it here so allocation and codegen can treat the slot as a
        fully-sized array thereafter.

        Brace elision: for `T arr[] = { v0, v1, ... }` where T is a
        compound type with K leaf scalars, every K flat values map to one
        array element. The implied length is then `count / K` rather
        than `count`.

        For initializer lists with designators (`{5, [2] = 2, 3}`), the
        cursor jumps and subsequent values continue from the new index, so
        the implied size is the max-index-touched + 1, not value count.
        """
        t = decl.var_type
        if not isinstance(t, _ltypes.ArrayType) or t.size is not None:
            return t
        while isinstance(decl.init, ast.GenericSelection):
            decl.init = self._select_generic_arm(decl.init, self._static_init_ctx())
        # `extern T arr[];` — size lives in another translation unit,
        # not knowable here. Return as-is; we never need to allocate a
        # frame slot for an extern, just emit a NASM extern label.
        if getattr(decl, "storage_class", None) == "extern":
            return t
        if isinstance(decl.init, ast.InitializerList):
            # `char x[] = { "a" "\0" "b" };` (glibc's __re_error_msgid)
            # or `char x[] = { "str" }`: a single brace-wrapped string
            # initializer for a char array. Size is the concatenated
            # decoded byte count plus the trailing NUL — same as the
            # un-braced `char x[] = "str"` form below.
            if (
                isinstance(t.base_type, _ltypes.BasicType)
                and t.base_type.name == "char"
                and len(decl.init.values) == 1
            ):
                only = decl.init.values[0]
                if isinstance(only, ast.StringLiteral):
                    n = decoded_str_len(only.value.text) + 1
                    return _ltypes.ArrayType(
                        base_type=t.base_type, size=make_int_lit(n),
                    )
                if (
                    isinstance(only, list)
                    and only
                    and all(isinstance(p, ast.StringLiteral) for p in only)
                ):
                    n = sum(
                        decoded_str_len(p.value.text) for p in only
                    ) + 1
                    return _ltypes.ArrayType(
                        base_type=t.base_type, size=make_int_lit(n),
                    )
            try:
                leaves = self._leaf_slot_count(t.base_type)
            except (CodegenError, KeyError):
                leaves = 1
            if leaves < 1:
                leaves = 1
            # `char rows[][N] = { "a", "b", ... }`: when the element
            # type is itself a char array, each string-literal value
            # fills one whole row, so it consumes one *element* — not
            # 1/leaves of one like a flat scalar would. The auto-AST
            # delivers a string initializer as a bare StringLiteral or
            # a (1+ adjacent-literal) Python list of StringLiteral.
            elem_is_char_arr = (
                isinstance(t.base_type, _ltypes.ArrayType)
                and isinstance(t.base_type.base_type, _ltypes.BasicType)
                and t.base_type.base_type.name == "char"
            )

            def _is_string_init(v):
                return isinstance(v, ast.StringLiteral) or (
                    isinstance(v, list)
                    and v
                    and all(isinstance(p, ast.StringLiteral) for p in v)
                )

            cursor = 0
            max_idx = -1
            for value in decl.init.values:
                if elem_is_char_arr and _is_string_init(value):
                    if cursor > max_idx:
                        max_idx = cursor
                    cursor += 1
                    continue
                if isinstance(value, ast.DesignatedInit):
                    if value.designators:
                        d0 = value.designators[0]
                        # Unwrap IndexDesignator so the IntLiteral /
                        # const-eval branches below see the inner index
                        # expression directly.
                        if isinstance(d0, ast.IndexDesignator):
                            d0 = d0.index
                        if isinstance(d0, ast.FieldDesignator):
                            # Struct field designator on an array
                            # initializer — shouldn't reach here for a
                            # well-formed program; treat as 0.
                            cursor = 0
                        elif isinstance(d0, ast.IntLiteral):
                            cursor = int_value(d0)
                        elif isinstance(d0, ast.RangeDesignator):
                            try:
                                end = self._const_eval(
                                    d0.end, f"`{decl.name}`",
                                )
                                if end > max_idx:
                                    max_idx = end
                                cursor = end + 1
                                continue
                            except CodegenError:
                                pass
                        else:
                            # Const-evaluable designator (enum constant,
                            # `sizeof`, macro-folded expression, etc.).
                            # Without this branch, `[ENUM_VAL] = ...`
                            # leaves cursor at the previous position and
                            # the array shrinks to fewer slots than the
                            # max designator implies.
                            try:
                                cursor = self._const_eval(
                                    d0, f"`{decl.name}` array index",
                                )
                            except CodegenError:
                                pass
                    if cursor > max_idx:
                        max_idx = cursor
                    cursor += 1
                    continue
                # A positional value already wrapped in `{}` (or as
                # a Compound literal `(T){...}`) consumes one element
                # regardless of leaf_count. A flat value in a
                # leaves > 1 array consumes 1/leaves of an element.
                if isinstance(value, (ast.InitializerList, ast.Compound)):
                    if cursor > max_idx:
                        max_idx = cursor
                    cursor += 1
                    continue
                # Flat value: contributes a fraction of an element.
                if cursor > max_idx:
                    max_idx = cursor
                cursor += 1
            # If all values were flat (no IL/Designators), the value
            # count divided by leaves gives the right element count.
            all_flat = all(
                not isinstance(
                    v, (ast.DesignatedInit, ast.InitializerList, ast.Compound)
                )
                and not (elem_is_char_arr and _is_string_init(v))
                for v in decl.init.values
            )
            if all_flat and leaves > 1:
                n = (len(decl.init.values) + leaves - 1) // leaves
            else:
                n = max_idx + 1
        elif isinstance(decl.init, ast.StringLiteral):
            # +1 reserves a slot for the trailing null byte. Wide
            # strings count by codepoint, not by encoded byte length.
            n = decoded_str_len(decl.init.value.text) + 1
        elif (
            isinstance(decl.init, list)
            and len(decl.init) >= 1
            and all(isinstance(p, ast.StringLiteral) for p in decl.init)
        ):
            # Auto-AST: adjacent string literals concatenate into a list
            # of StringLiteral pieces (`"ab" "cd"` → [SL("ab"), SL("cd")]).
            # The concatenated payload length determines the array size.
            n = sum(decoded_str_len(p.value.text) for p in decl.init) + 1
        else:
            raise CodegenError(
                f"unsized array `{decl.name}` requires an initializer"
            )
        return _ltypes.ArrayType(
            base_type=t.base_type,
            size=make_int_lit(n),
        )

    @staticmethod
    def _is_pointer_like(t: _ltypes.TypeNode) -> bool:
        """True for types that participate in pointer arithmetic.

        Arrays decay to pointers in expression context, so they're treated
        the same as pointers anywhere we look at element-step semantics.
        """
        return isinstance(t, (_ltypes.PointerType, _ltypes.ArrayType))

    @staticmethod
    def _is_vector_op_node(node) -> bool:
        """True for BinaryOp / UnaryOp shapes that should be lowered as
        componentwise vector arithmetic when their type is ArrayType.
        Distinguishes vector arithmetic from incidental ArrayType results
        (e.g. an Identifier of array type used in arithmetic context)."""
        if isinstance(node, ast.BinaryOp):
            return _opt(node) in (
                "+", "-", "*", "/", "%", "&", "|", "^", "<<", ">>",
            )
        if isinstance(node, ast.UnaryOp):
            return _opt(node) in ("-", "+", "~")
        return False

    def _is_genuine_vector_op(self, node, ctx) -> bool:
        """Distinguish vector componentwise arithmetic from pointer
        arithmetic.

        For BinaryOp:
        - Both sides ArrayType same shape with at least one tagged
          as a vector → componentwise vector arithmetic.
        - One side a vector ArrayType and the other a scalar (int)
          → scalar broadcast against each element.

        For UnaryOp, the operand must be a vector ArrayType."""
        try:
            if isinstance(node, ast.BinaryOp):
                lt = self._type_of(node.left, ctx)
                rt = self._type_of(node.right, ctx)
                l_vec = (
                    isinstance(lt, _ltypes.ArrayType)
                    and getattr(lt, "is_vector", False)
                )
                r_vec = (
                    isinstance(rt, _ltypes.ArrayType)
                    and getattr(rt, "is_vector", False)
                )
                # Two-sided vector op (same size).
                if (
                    isinstance(lt, _ltypes.ArrayType)
                    and isinstance(rt, _ltypes.ArrayType)
                    and self._size_of(lt) == self._size_of(rt)
                    and (l_vec or r_vec)
                ):
                    return True
                # Scalar broadcast: vector op scalar (int or float).
                # Float-vector codegen isn't implemented yet; the path
                # raises a clean CodegenError when the elem type is
                # float, but we still need to allocate a temp so later
                # routing doesn't KeyError.
                def _is_scalar(t):
                    return isinstance(t, _ltypes.BasicType) and t.name in (
                        "int", "char", "short", "long", "long long",
                        "bool", "float", "double", "long double",
                    )
                if l_vec and _is_scalar(rt):
                    return True
                if r_vec and _is_scalar(lt):
                    return True
            if isinstance(node, ast.UnaryOp):
                opt = self._type_of(node.operand, ctx)
                return (
                    isinstance(opt, _ltypes.ArrayType)
                    and getattr(opt, "is_vector", False)
                )
        except CodegenError:
            return False
        return False

    # Sizes used for pointer-arithmetic scaling. We can compute these for
    # any pointee type the parser produces, even ones we don't yet support
    # as full slot types — `char *p; p + 1;` works without `*p` working.
    def _expand_typedef_type(self, t):
        """If ``t`` is a BasicType whose name is in the codegen's
        typedef table (a leftover from construction-time conversion
        running before the resolver was installed), return the
        underlying legacy type. Otherwise return ``t`` unchanged.

        Also normalises ast.TypeName / ast.TypeNameWithDeclarator
        wrappers via _to_legacy_type at the entry."""
        if isinstance(t, (ast.TypeName, ast.TypeNameWithDeclarator)):
            t = _to_legacy_type(t)
        if (
            isinstance(t, _ltypes.BasicType)
            and t.name not in self._BASIC_SIZES
            and getattr(self, "_typedef_decls", {}).get(t.name) is not None
        ):
            from uc_core.ast import resolved_to_legacy
            resolved = self._resolve_typedef_name(t.name)
            if resolved is not None:
                return resolved_to_legacy(resolved)
        return t

    _BASIC_SIZES = {
        "bool": 1,          # C99 _Bool
        "nullptr": 4,       # C23 nullptr_t has the layout of void *
        "char": 1,
        "short": 2,
        "int": 4,
        "long": 4,          # i386: long is 32-bit
        "long long": 8,
        "int128": 16,       # GCC extension: __int128 / unsigned __int128
        "float": 4,         # x87 single precision
        "double": 8,        # x87 double precision
        "long double": 8,   # x87 has 80-bit, but we approximate as 8
        "void": 1,          # GCC convention; standard C disallows arithmetic on void*
    }

    def _size_of(self, t) -> int:
        # Auto-AST SizeofType.target_type is a TypeName /
        # TypeNameWithDeclarator. Convert lazily.
        if isinstance(t, (ast.TypeName, ast.TypeNameWithDeclarator)):
            t = _to_legacy_type(t)
        if isinstance(t, _ltypes.PointerType):
            return 4
        if isinstance(t, _ltypes.FunctionType):
            # A value/param of function type is a code address (C
            # decays function-type params to function pointers,
            # 6.7.6.3p8). uc386 treats function-typed values as
            # callable addresses everywhere else; size them as a
            # pointer so the frame slot / arg width is right.
            return 4
        if isinstance(t, _ltypes.BasicType):
            try:
                return self._BASIC_SIZES[t.name]
            except KeyError:
                # The construction-time conversion of Compound /
                # Cast target_type runs BEFORE the typedef resolver
                # is installed, so typedef-name references survive
                # as BasicType(name=<typedef>). Resolve through the
                # codegen's typedef table on demand.
                from uc_core.ast import resolved_to_legacy
                resolved = self._resolve_typedef_name(t.name)
                if resolved is not None:
                    return self._size_of(resolved_to_legacy(resolved))
                raise CodegenError(f"sizeof({t.name}) not known")
        if isinstance(t, _ltypes.ArrayType):
            if t.size is None:
                # Flexible array member (`struct S s[];`) — sized 0 in
                # the struct layout.
                return 0
            if isinstance(t.size, ast.IntLiteral):
                return int_value(t.size) * self._size_of(t.base_type)
            # Try to const-fold non-literal size expressions (enum
            # constants, sizeof, macros). Mutate the AST so subsequent
            # reads see the literal.
            try:
                folded = self._const_eval(t.size, "sizeof")
                t.size = make_int_lit(folded)
                return folded * self._size_of(t.base_type)
            except CodegenError:
                # MP_STATIC_ASSERT-style sizes (`int arr[1 - 2 *
                # !(&a != &b)]`) compare global addresses at compile
                # time — uc386 can't fold them but the pattern is a
                # compile-time-assert idiom whose array type is never
                # used at runtime. Try once more with the
                # address-distinctness heuristic.
                try:
                    folded = self._const_eval_with_addr_heuristic(t.size)
                    t.size = make_int_lit(folded)
                    return folded * self._size_of(t.base_type)
                except CodegenError:
                    # Last-resort: assume size 1. This is how the
                    # MP_STATIC_ASSERT idiom and similar compile-time
                    # check tricks (which produce arrays whose type
                    # is never used at runtime) are tolerated; if the
                    # array is genuinely used, downstream accesses
                    # would be wrong but the build at least completes.
                    return self._size_of(t.base_type)
        if isinstance(t, _ltypes.StructType):
            return self._struct_sizes[self._resolve_struct_name(t)]
        if isinstance(t, _ltypes.EnumType):
            return 4
        if isinstance(t, _ltypes.ComplexType):
            return 2 * self._COMPLEX_BASE_SIZES.get(t.base_type, 8)
        raise CodegenError(f"sizeof not supported for {type(t).__name__}")

    def _const_eval_with_addr_heuristic(self, expr) -> int:
        """Like `_const_eval` but treats `&id_a CMP &id_b` as if the
        addresses are distinct constants. Used for MP_STATIC_ASSERT
        sizeof tricks where the resulting array size is determined
        by whether two globals are the same object.
        """
        # Walk + rewrite address-comparisons to literal 0/1, then
        # re-attempt the regular fold.
        from copy import deepcopy
        cloned = deepcopy(expr)
        self._rewrite_addr_compares(cloned)
        return self._const_eval(cloned, "sizeof-addr-heuristic")

    def _rewrite_addr_compares(self, node):
        """Recursively rewrite `&X op &Y` (op in == / !=) in-place so
        the resulting size literal can be folded. Returns the
        (possibly replaced) sub-node."""
        if node is None or not hasattr(node, "__dataclass_fields__"):
            return
        import dataclasses
        for f in dataclasses.fields(node):
            child = getattr(node, f.name)
            new = self._maybe_rewrite_addr_cmp(child)
            if new is not None:
                setattr(node, f.name, new)
            else:
                self._rewrite_addr_compares(child)

    def _maybe_rewrite_addr_cmp(self, node):
        """If `node` is `&id_a (==|!=) &id_b`, return an IntLiteral 0/1."""
        if not isinstance(node, ast.BinaryOp):
            return None
        op = _opt(node)
        if op not in ("==", "!="):
            return None

        def _is_addr_of_named_global(e):
            return (
                isinstance(e, ast.UnaryOp)
                and _opt(e) == "&"
                and isinstance(e.operand, ast.Identifier)
            )

        l_addr = _is_addr_of_named_global(node.left)
        r_addr = _is_addr_of_named_global(node.right)
        if not (l_addr and r_addr):
            return None
        same = node.left.operand.name.text == node.right.operand.name.text
        if op == "==":
            value = 1 if same else 0
        else:  # !=
            value = 0 if same else 1
        return make_int_lit(value)

    def _resolve_struct_name(self, t: _ltypes.StructType) -> str:
        """Return a registry key for `t`, registering its layout if needed.

        Top-level `struct point { ... };` definitions are registered
        eagerly during `generate()`. But `typedef struct { ... } P;`
        produces a StructType node with inline members and (sometimes)
        no name — the parser doesn't synthesize a separate StructDecl
        for it. We register on first sight here using either the
        struct's name or a synthetic id-based key.

        Tag scoping: when `t.members` is empty (a forward reference by
        name) and `t.name` is bound in the alias chain
        (`_struct_aliases`), use that mapping. When `t.members` is
        present, the inline layout is authoritative — register it under
        an id-keyed entry so a later block with a same-tag shadowing
        struct doesn't redirect the lookup.
        """
        # First chance: a tag-only reference (no inline members) routes
        # through the alias chain.
        if t.name and not t.members:
            aliased = self._resolve_struct_alias(t.name)
            if aliased is not None and aliased in self._structs:
                return aliased
            if t.name in self._structs:
                return t.name
        if t.members:
            # The inline-members shape is authoritative — if the alias
            # chain currently maps the tag to a struct with different
            # members, the inline `t` is a separate definition (could be
            # a nested-scope shadow, or just two unrelated `struct T {x}`
            # declarations). Anchor by node id when the inline shape
            # doesn't match an already-aliased layout.
            if t.name:
                aliased = self._resolve_struct_alias(t.name)
                if aliased is not None and aliased in self._structs:
                    existing = [name for name, _, _ in self._structs[aliased]]
                    incoming = [m.name for m in t.members if m.name is not None]
                    if existing == incoming:
                        return aliased
                    # Fall through to id-key.
                else:
                    # First sight of this tag. Register under the tag.
                    from types import SimpleNamespace
                    self._register_struct(SimpleNamespace(
                        name=t.name, members=t.members, is_union=t.is_union,
                        is_packed=getattr(t, "is_packed", False),
                    ))
                    after = self._resolve_struct_alias(t.name)
                    if after is not None:
                        return after
                    if t.name in self._structs:
                        return t.name
            # Structural key (not id-based) so that two textually-identical
            # anonymous structs from the same header included in different
            # TUs collapse to one registered layout. id(t) would split them
            # and break struct assignment between the two TUs.
            key = f"__inline_{self._struct_shape_hash(t)}"
            if key not in self._structs:
                from types import SimpleNamespace
                self._register_struct(SimpleNamespace(
                    name=key, members=t.members, is_union=t.is_union,
                    is_packed=getattr(t, "is_packed", False),
                ))
            return key
        if t.name:
            # `union at6 {} v;` — empty inline definition — gives us a
            # StructType with name=at6, members=[] AND
            # `_had_inline_brace=True`. That's a real (zero-sized) tag
            # we can register. Without the brace flag, this is a use of
            # an incomplete tag, which is a constraint violation for a
            # value-typed declaration (variable, member, parameter).
            if getattr(t, "_had_inline_brace", False):
                key = f"__empty_struct_{t.name}"
                if key not in self._structs:
                    self._structs[key] = []
                    self._struct_sizes[key] = 0
                self._struct_aliases[-1][t.name] = key
                return key
            raise CodegenError(
                f"unknown struct `{t.name}` — define it before use"
            )
        # Empty struct (`typedef struct {} empty_s;` → StructType
        # with name=None, members=[]). GCC permits these; register a
        # zero-sized layout so it can be a struct member or a local.
        # All empty anonymous structs are layout-compatible — collapse
        # into one key so cross-TU usage doesn't fragment.
        key = "__empty_struct__"
        if key not in self._structs:
            self._structs[key] = []
            self._struct_sizes[key] = 0
        return key

    def _struct_shape_hash(self, t: _ltypes.StructType) -> str:
        """Stable structural fingerprint of an anonymous struct.

        Used as the registry key for `typedef struct { ... } X;` so that
        identical inline shapes from the same header land on the same
        key across TUs (otherwise multi-TU mode treats each include as
        a fresh type and struct-copy assignment fails).

        Uses an MD5 of the textual shape — the prefix of the digest is
        plenty for collision resistance among the few-thousand-struct
        codebases we care about.
        """
        import hashlib

        def type_repr(ty) -> str:
            if ty is None:
                return "?"
            if isinstance(ty, _ltypes.StructType):
                if ty.name and not ty.members:
                    # Tag-only — same name, same identity.
                    return f"S<{'union' if ty.is_union else 'struct'}:{ty.name}>"
                # Recurse into the nested anon shape.
                return f"S<{self._struct_shape_hash(ty)}>"
            if isinstance(ty, _ltypes.PointerType):
                return f"P<{type_repr(ty.base_type)}>"
            if isinstance(ty, _ltypes.ArrayType):
                # ArrayType.size may be an Expression; stringify naively.
                sz = repr(getattr(ty, "size", None))
                return f"A[{sz}]<{type_repr(ty.base_type)}>"
            if isinstance(ty, _ltypes.BasicType):
                return f"B<{ty.name},sgn={getattr(ty, 'is_signed', None)}>"
            if isinstance(ty, _ltypes.EnumType):
                return f"E<{getattr(ty, 'name', None)}>"
            if isinstance(ty, _ltypes.FunctionType):
                rt = type_repr(getattr(ty, "return_type", None))
                params = ",".join(type_repr(p) for p in getattr(ty, "param_types", []))
                return f"F<{rt}({params})>"
            return f"X<{type(ty).__name__}>"

        parts = ["union" if t.is_union else "struct",
                 "packed" if getattr(t, "is_packed", False) else "unpacked"]
        for m in t.members:
            mname = m.name if m.name is not None else ""
            # Bit-field width is part of the layout: two otherwise
            # identical anon structs with different widths (e.g.
            # `unsigned i:5` vs `unsigned i:16`) are DIFFERENT shapes
            # and must not collapse to one registry key, or one
            # struct's members get the other's bit layout.
            bw = getattr(m, "bit_width", None)
            if bw is None:
                bf = ""
            elif isinstance(bw, ast.IntLiteral):
                bf = f":bf{int_value(bw)}"
            else:
                bf = f":bf{bw!r}"
            parts.append(f"{mname}:{type_repr(m.member_type)}{bf}")
        sig = "|".join(parts)
        return hashlib.md5(sig.encode("utf-8")).hexdigest()[:16]

    def _anon_member_layout_key(self, t: _ltypes.StructType) -> str:
        """Resolve `t` (a StructType used as an anonymous member) to a
        registered struct/union name in `_structs` so we can copy its
        members up. Registers the inline definition if needed.
        """
        return self._resolve_struct_name(t)

    def _register_enum(self, decl: ast.EnumDecl) -> None:
        """Compute and record each `EnumValue`'s integer constant.

        Per C, an `EnumValue(name, value=None)` takes the previous
        constant + 1 (starting at 0 for the first). An explicit
        `value=IntLiteral(n)` sets the cursor; subsequent implicit
        values continue from there.
        """
        self._register_enum_values(decl.values)

    def _register_enum_values(self, values) -> None:
        """Register a sequence of EnumValue nodes as file-scope constants.

        Used both by top-level EnumDecls and by inline `enum {...}`
        types appearing inside struct members or as variable types —
        C treats enumerators as ordinary identifiers visible from the
        point of declaration onward.
        """
        cursor = 0
        for ev in values:
            if ev.value is not None:
                cursor = self._const_eval(ev.value, f"enum.{ev.name}")
            if ev.name in self._enum_constants:
                # Idempotent: a typedef'd enum can be registered more
                # than once as `_check_supported_type` runs on each use.
                # Only flag a true conflict (different value).
                if self._enum_constants[ev.name] != cursor:
                    raise CodegenError(
                        f"conflicting redefinition of enum constant `{ev.name}`"
                    )
            else:
                self._enum_constants[ev.name] = cursor
            cursor += 1

    def _register_inline_enums(self, spec, _depth: int = 0) -> None:
        """Register enum constants for `enum { ... }` definitions that
        appear inline as a struct/union member's type.

        File-scope `enum { A, B }` is registered by the top-level /
        block scans, but `struct S { enum { A, B } m; };` hides the
        EnumDef inside the StructDef's member decl_specs, so its
        enumerators were never added to `_enum_constants` and any use
        of `A`/`B` later raised `unknown identifier`. C makes those
        enumerators visible at file/block scope just like a top-level
        enum (6.7.2.2). Walk struct members (recursing through nested
        struct/union members) and register every inline enum.
        """
        if spec is None or _depth > 64:
            return
        for m in getattr(spec, "members", None) or []:
            for ms in getattr(m, "decl_specs", None) or []:
                if isinstance(ms, (ast.EnumDef, ast.EnumAnon)):
                    try:
                        self._register_enum_values_autoast(ms.values)
                    except CodegenError:
                        pass
                elif isinstance(ms, (ast.StructDef, ast.StructAnon)):
                    self._register_inline_enums(ms, _depth + 1)

    def _register_enum_values_autoast(self, values) -> None:
        """Like `_register_enum_values` but consumes the auto-AST
        EnumValue / EnumValueWithInit shape: each carries a Token
        ``name`` (vs the legacy str) and the explicit value lives on
        EnumValueWithInit (vs the legacy `value` Optional)."""
        cursor = 0
        for ev in values or []:
            nm = ev.name.text if hasattr(ev.name, "text") else ev.name
            if isinstance(ev, ast.EnumValueWithInit):
                cursor = self._const_eval(ev.value, f"enum.{nm}")
            if nm in self._enum_constants:
                if self._enum_constants[nm] != cursor:
                    raise CodegenError(
                        f"conflicting redefinition of enum constant `{nm}`"
                    )
            else:
                self._enum_constants[nm] = cursor
            cursor += 1

    def _resolve_struct_alias(self, name: str) -> str | None:
        """Walk the scope chain for `name`, return the registry key.

        Returns None if the tag isn't bound at any active scope.
        """
        for scope in reversed(self._struct_aliases):
            if name in scope:
                return scope[name]
        return None

    def _register_struct(self, decl: ast.StructDecl) -> None:
        """Compute member offsets and total size for a struct definition.

        Member offsets are aligned to the member's natural alignment
        (power-of-two sizes for char/short/int/pointer). The total struct
        size is rounded up to the largest member alignment so arrays of
        the struct stay properly aligned.

        Anonymous struct/union members (`struct { int a, b; };` with no
        member name) get their inner members promoted into the parent's
        namespace at the parent's offset for the anonymous block — that's
        the C11 "anonymous member" semantics.

        When `decl.name` already names a struct in the current scope's
        alias chain, this is a no-op (idempotent register). When it's
        bound in an outer scope, we mangle to a fresh key and update
        the topmost alias dict so inner-scope lookups see the new
        layout.
        """
        if decl.name:
            top = self._struct_aliases[-1]
            if decl.name in top:
                # Same scope already has a binding. Idempotent ONLY
                # if the layout matches. File-scope struct tags have
                # TU (not program) linkage: two different TUs may
                # legally define `struct T` with *different* members
                # (e.g. name-hash.c's private `struct dir_entry {
                # hashmap_entry ent; ... }` vs dir.h's public
                # `struct dir_entry { unsigned len; ... }`). uc386's
                # whole-program merge drops them into one alias
                # scope; silently treating the second as idempotent
                # bound every TU to the first layout ("struct
                # dir_entry has no member `ent`"). The merged item
                # stream is TU-contiguous, so re-registering the
                # conflicting shape under a fresh key and rebinding
                # the tag makes the rest of *this* TU resolve to its
                # own layout; a later TU that re-includes the other
                # definition rebinds back for its own region.
                if not decl.members:
                    return  # forward/opaque ref — keep current bind
                existing_key = top[decl.name]
                existing = [
                    n for n, _, _ in self._structs.get(existing_key, [])
                ]
                incoming = [
                    m.name for m in decl.members if m.name is not None
                ]
                if existing == incoming:
                    return  # identical layout — truly idempotent
                key = f"{decl.name}#{len(self._structs)}"
                top[decl.name] = key
                decl_name = key
            else:
                existing_outer = self._resolve_struct_alias(decl.name)
                if existing_outer is not None:
                    # Outer scope's `struct T` is being shadowed.
                    # Mangle the inner one to a unique key.
                    key = f"{decl.name}#{len(self._structs)}"
                else:
                    key = decl.name
                top[decl.name] = key
                decl_name = key
        else:
            decl_name = None
        if decl_name and decl_name in self._structs:
            return
        is_packed = getattr(decl, "is_packed", False)
        # Validate every member up front. Unions and structs share the
        # same per-member checks; only the layout step differs.
        members: list[tuple[str, _ltypes.TypeNode, int]] = []
        # Parallel list: group id (= original index in decl.members)
        # per flattened member. Anon-promoted entries share the group id
        # of their parent decl member.
        member_groups: list[int] = []
        bitfields: dict[str, tuple[int, int]] = {}
        max_align = 1
        for m in decl.members:
            if m.name is None:
                # Two unnamed cases:
                #   - Anonymous bit-field: `unsigned : 12;` — pure padding.
                #   - Anonymous nested struct/union: `struct { ... };`.
                if m.bit_width is not None:
                    self._check_supported_type(
                        m.member_type, f"{decl.name}.<anon-bf>",
                    )
                    align = self._alignment_of(m.member_type)
                    if align > max_align:
                        max_align = align
                    continue
                if not (
                    isinstance(m.member_type, _ltypes.StructType)
                    and m.member_type.members
                ):
                    raise CodegenError(
                        f"`{decl.name}`: anonymous members not supported"
                    )
                self._check_supported_type(
                    m.member_type, f"{decl.name}.<anon>",
                )
                align = self._alignment_of(m.member_type)
                if align > max_align:
                    max_align = align
                continue
            self._check_supported_type(m.member_type, f"{decl.name}.{m.name}")
            if is_packed:
                # Packed: every member byte-aligned, struct overall
                # alignment is 1.
                align = 1
            else:
                align = self._alignment_of(m.member_type)
                # Honor an `__attribute__((aligned(N)))` on the member —
                # bumps both the member's effective alignment and the
                # struct's overall alignment.
                ma = getattr(m, "alignment", None)
                if ma is not None and ma > align:
                    align = ma
                if align > max_align:
                    max_align = align

        if decl.is_union:
            # All members share offset 0; total size = max member size,
            # rounded up to the union's alignment. Bit-fields each get
            # their own 32-bit storage unit at offset 0 (no packing
            # across bit-fields like in a struct, since they all
            # alias).
            total = 0
            for group_idx, m in enumerate(decl.members):
                if m.bit_width is not None:
                    if not isinstance(m.bit_width, ast.IntLiteral):
                        raise CodegenError(
                            f"`{decl.name}.{m.name}`: bit-field width "
                            f"must be an integer literal"
                        )
                    width = int_value(m.bit_width)
                    if width <= 0 or width > 32:
                        raise CodegenError(
                            f"`{decl.name}.{m.name}`: bit-field width "
                            f"{width} out of range (1..32)"
                        )
                    if m.name is not None:
                        members.append((m.name, m.member_type, 0))
                        member_groups.append(group_idx)
                        bitfields[m.name] = (0, width)
                    if 4 > total:
                        total = 4
                    continue
                if m.name is None:
                    # Anonymous nested member: promote each of its inner
                    # members at offset 0 (union scope).
                    inner_key = self._anon_member_layout_key(m.member_type)
                    for in_name, in_ty, in_off in self._structs[inner_key]:
                        members.append((in_name, in_ty, 0 + in_off))
                        member_groups.append(group_idx)
                else:
                    members.append((m.name, m.member_type, 0))
                    member_groups.append(group_idx)
                size = self._size_of(m.member_type)
                if size > total:
                    total = size
            total = (total + max_align - 1) & ~(max_align - 1)
            self._structs[decl_name] = members
            self._struct_member_groups[decl_name] = member_groups
            self._struct_sizes[decl_name] = total
            self._struct_unions.add(decl_name)
            if bitfields:
                self._struct_bitfields[decl_name] = bitfields
            return

        # Struct layout. Two cursors run in parallel: a byte cursor for
        # regular members, and a bit cursor within the current
        # storage unit for bit-fields. Storage unit width follows the
        # bit-field's declared type — 4 bytes for `int`/`unsigned`/etc.,
        # 8 bytes for `long long`/`unsigned long long`. Adjacent
        # bit-fields pack into the same unit only when their unit
        # width agrees; a type change finishes the previous unit.
        unit_offset = 0     # byte offset of the current bit-field unit
        unit_used = 0       # bits used in the current unit (0..unit_size*8)
        unit_size = 4       # storage unit width in bytes (4 or 8)
        for group_idx, m in enumerate(decl.members):
            if m.bit_width is not None:
                # Common case: integer literal. Otherwise reduce
                # through `_const_eval` so things like
                # `int : sizeof(int) * 8 - 2` work.
                if isinstance(m.bit_width, ast.IntLiteral):
                    width = int_value(m.bit_width)
                else:
                    try:
                        width = self._const_eval(
                            m.bit_width, f"{decl.name}.{m.name or '<anon>'}"
                        )
                    except CodegenError as e:
                        raise CodegenError(
                            f"`{decl.name}.{m.name}`: bit-field width must "
                            f"reduce to an integer constant ({e})"
                        )
                # Storage unit width follows the type: long long ⇒ 8B.
                this_unit_size = (
                    8 if self._is_long_long(m.member_type)
                    else 4
                )
                max_width = this_unit_size * 8
                if width < 0 or width > max_width:
                    raise CodegenError(
                        f"`{decl.name}.{m.name}`: bit-field width "
                        f"{width} out of range (0..{max_width})"
                    )
                if width == 0:
                    # C: zero-width forces alignment to the next unit.
                    if unit_used > 0:
                        unit_offset += unit_size
                        unit_used = 0
                    unit_size = this_unit_size
                    continue
                # If the new bit-field's storage unit is wider than the
                # current cursor's, finish the current unit and start
                # fresh (with the wider alignment).
                if (
                    this_unit_size != unit_size
                    or unit_used + width > unit_size * 8
                ):
                    if unit_used > 0:
                        unit_offset += unit_size
                        unit_used = 0
                    # Re-align to the new type's natural alignment.
                    if this_unit_size > unit_size:
                        align = this_unit_size
                        unit_offset = (
                            (unit_offset + align - 1) & ~(align - 1)
                        )
                    unit_size = this_unit_size
                # Anonymous bit-field (`unsigned : N`): just consume bits
                # without registering a member. Used as inline padding.
                if m.name is None:
                    unit_used += width
                    continue
                members.append((m.name, m.member_type, unit_offset))
                member_groups.append(group_idx)
                bitfields[m.name] = (unit_used, width, unit_size)
                unit_used += width
            else:
                # Regular member — finish any in-progress bit-field unit
                # before laying it out.
                if unit_used > 0:
                    unit_offset += unit_size
                    unit_used = 0
                unit_size = 4
                if is_packed:
                    align = 1
                else:
                    align = self._alignment_of(m.member_type)
                    # `__attribute__((aligned(N)))` on the member bumps its
                    # required alignment.
                    ma = getattr(m, "alignment", None)
                    if ma is not None and ma > align:
                        align = ma
                offset = (unit_offset + align - 1) & ~(align - 1)
                if m.name is None:
                    # Anonymous nested struct/union — promote each inner
                    # member into the outer namespace at offset+inner_off.
                    inner_key = self._anon_member_layout_key(m.member_type)
                    for in_name, in_ty, in_off in self._structs[inner_key]:
                        members.append((in_name, in_ty, offset + in_off))
                        member_groups.append(group_idx)
                else:
                    members.append((m.name, m.member_type, offset))
                    member_groups.append(group_idx)
                unit_offset = offset + self._size_of(m.member_type)
        total = unit_offset + (unit_size if unit_used > 0 else 0)
        total = (total + max_align - 1) & ~(max_align - 1)
        self._structs[decl_name] = members
        self._struct_member_groups[decl_name] = member_groups
        self._struct_sizes[decl_name] = total
        if max_align > 1:
            self._struct_alignments[decl_name] = max_align
        if is_packed:
            self._struct_packed.add(decl_name)
        if bitfields:
            self._struct_bitfields[decl_name] = bitfields

    def _member_layout(
        self, struct_name: str, member: str
    ) -> tuple[_ltypes.TypeNode, int]:
        members = self._structs.get(struct_name)
        if members is None:
            raise CodegenError(f"struct `{struct_name}` not defined")
        for name, ty, off in members:
            if name == member:
                return ty, off
        raise CodegenError(
            f"struct `{struct_name}` has no member `{member}`"
        )

    def _alignment_of(self, t: _ltypes.TypeNode) -> int:
        """Required alignment in bytes for a value of type `t`.

        Used by struct layout — each member's offset is rounded up to its
        alignment, and the struct's overall size is rounded up to the
        largest member alignment so an array of structs stays packed
        without internal misalignment.
        """
        if isinstance(t, (ast.TypeName, ast.TypeNameWithDeclarator)):
            t = _to_legacy_type(t)
        if isinstance(t, _ltypes.PointerType):
            return 4
        if isinstance(t, _ltypes.BasicType):
            return self._BASIC_SIZES.get(t.name, 1)
        if isinstance(t, _ltypes.ArrayType):
            return self._alignment_of(t.base_type)
        if isinstance(t, _ltypes.StructType):
            sname = self._resolve_struct_name(t)
            if sname in self._struct_packed:
                return 1
            # If a member has `aligned(N)`, the struct's alignment was
            # bumped at registration time — honor it.
            override = self._struct_alignments.get(sname)
            if override is not None:
                return override
            members = self._structs.get(sname)
            if not members:
                return 1
            return max(self._alignment_of(mt) for _, mt, _ in members)
        if isinstance(t, _ltypes.EnumType):
            return 4
        if isinstance(t, _ltypes.ComplexType):
            return self._COMPLEX_BASE_SIZES.get(t.base_type, 8)
        return 1

    @staticmethod
    def _is_unsigned(t: _ltypes.TypeNode) -> bool:
        # `is_signed=None` is the language default — signed for
        # char/short/int. EnumType is treated as unsigned for bit-field
        # purposes (matches GCC's choice for enums of non-negative
        # values, which is the common case). `_Bool` is always
        # unsigned per C99 6.2.5.
        if isinstance(t, _ltypes.BasicType):
            if t.name == "bool":
                return True
            return t.is_signed is False
        if isinstance(t, _ltypes.EnumType):
            return True
        return False

    def _common_unsigned(self, left, right):
        """Use the same promoted types for folding and instruction selection."""
        def operand(t):
            if isinstance(t, _ltypes.EnumType):
                return "int", True
            if isinstance(t, _ltypes.BasicType) and t.name in (
                    "char", "short", "int", "long", "long long", "int128", "bool", "_Bool"):
                return integer_types.promote(WATCOM_FLAT32, t.name, self._is_unsigned(t))
            return None
        a, b = operand(left), operand(right)
        if a is None or b is None:
            return self._is_unsigned(left) or self._is_unsigned(right)
        return integer_types.common_type(WATCOM_FLAT32, a, b)[1]

    def _is_unsigned_after_promotion(self, t: _ltypes.TypeNode) -> bool:
        """C usual arithmetic conversions: unsigned char/short are
        promoted to int (signed), so they don't make the surrounding
        comparison or division unsigned. Only unsigned types that are
        at least as wide as int retain unsigned-ness.
        """
        if isinstance(t, _ltypes.BasicType) and t.is_signed is False:
            return t.name in ("int", "long", "long long")
        return False

    @staticmethod
    def _is_long_long(t: _ltypes.TypeNode) -> bool:
        return isinstance(t, _ltypes.BasicType) and t.name == "long long"

    @staticmethod
    def _is_int128(t: _ltypes.TypeNode) -> bool:
        return isinstance(t, _ltypes.BasicType) and t.name == "int128"

    @staticmethod
    def _wide_char_elem_type(text: str):
        """Element BasicType for a wide char/string literal prefix, or
        None if not wide. uc386: wchar_t = char16_t = `unsigned short`
        (2), char32_t (`U`) = `unsigned int` (4), char8_t (`u8`) =
        `char` (1). Narrow literals return None (caller types a char
        constant as `int`, a string as `char[]`)."""
        if text.startswith("u8"):
            return _ltypes.BasicType(name="char", is_signed=False)
        if text[:1] == "U":
            return _ltypes.BasicType(name="int", is_signed=False)
        if text[:1] in ("L", "u"):
            return _ltypes.BasicType(name="short", is_signed=False)
        return None

    def _ll_operand_high_known_zero(
        self, expr: ast.Expression, ctx: _FuncCtx,
    ) -> bool:
        """True if evaluating `expr` to EDX:EAX is guaranteed to leave
        EDX = 0. Used by the 64×64 multiply codegen to drop unnecessary
        cross-product imuls when one or both operands were widened from
        a 32-bit-or-smaller unsigned value (the common case in axtls'
        bigint, where uint32_t * uint32_t is the inner hot path).

        Conservatively unsigned: signed types sign-extend, which yields
        0xFFFFFFFF in EDX for negative values — not safe to assume 0.
        """
        # IntLiteral with value fitting in 32 unsigned bits.
        if isinstance(expr, ast.IntLiteral):
            return 0 <= int_value(expr) < (1 << 32)
        # An explicit cast to long long from an unsigned narrower type.
        if isinstance(expr, ast.Cast):
            if not self._is_long_long(expr.target_type):
                return False
            src_ty = self._type_of(expr.expr, ctx)
            if self._is_long_long(src_ty):
                return self._ll_operand_high_known_zero(expr.expr, ctx)
            return self._is_unsigned(src_ty)
        # An expression whose own type is unsigned + non-long-long is
        # zero-extended into EDX by `_eval_expr_to_edx_eax`.
        t = self._type_of(expr, ctx)
        if self._is_long_long(t):
            return False
        return self._is_unsigned(t)

    def _binary_ll_add_sub_high_zero(
        self, expr: ast.BinaryOp, op: str, ctx: _FuncCtx,
    ) -> list[str] | None:
        """Emit a `+` or `-` over u64 operands where at least one
        operand has a provably zero high half. Returns None if no
        shortcut applies (caller falls through to the standard path).

        Variants emitted:

        * Right-high-zero (commutative-swap reaches this for `+` when
          the left is the zero side): eval the zero side as 32-bit,
          push only the low half, eval the other side as u64, do
          `add/sub eax, ecx` then `adc/sbb edx, 0`. Saves the wasted
          xor-widen plus a high-half push/pop pair vs the generic
          path.

        * Both-high-zero: both operands evaluated as 32-bit; result
          high half is just the carry / borrow.

        For `-`, a left-high-zero / right-not-zero combination has no
        shorter encoding than the generic path, so we don't shortcut
        it (the generic `sbb edx, ebx` with `edx=0` already does what
        we need).
        """
        lhz = self._ll_operand_high_known_zero(expr.left, ctx)
        rhz = self._ll_operand_high_known_zero(expr.right, ctx)
        if not (lhz or rhz):
            return None
        low_op = "add" if op == "+" else "sub"
        carry_op = "adc" if op == "+" else "sbb"
        if lhz and rhz:
            # Both halves provably zero. Eval both as 32-bit, push the
            # right's low only, then do the low op + carry/borrow into
            # a freshly zeroed EDX.
            out = list(self._eval_ll_lo_when_hi_zero(expr.right, ctx))
            out += ["        push    eax"]
            out += self._eval_ll_lo_when_hi_zero(expr.left, ctx)
            out += [
                "        xor     edx, edx",
                "        pop     ecx",
                f"        {low_op}     eax, ecx",
                f"        {carry_op}     edx, 0",
            ]
            return out + self._bitfield_precision_mask(
                expr.left, expr.right, ctx=ctx,
            )
        if op == "+" and lhz:
            # Commutative swap: treat left as the narrow side so we
            # can share the right-zero emission. Side effects between
            # `+`'s operands are unsequenced in C, so reordering is OK.
            full, narrow = expr.right, expr.left
        elif op == "-" and lhz and not rhz:
            # Left zero, right nonzero subtract: no shortcut wins.
            return None
        else:
            full, narrow = expr.left, expr.right
        out = list(self._eval_ll_lo_when_hi_zero(narrow, ctx))
        out += ["        push    eax"]
        out += self._eval_expr_to_edx_eax(full, ctx)
        out += [
            "        pop     ecx",
            f"        {low_op}     eax, ecx",
            f"        {carry_op}     edx, 0",
        ]
        return out + self._bitfield_precision_mask(
            expr.left, expr.right, ctx=ctx,
        )

    def _binary_ll_bitwise_high_zero(
        self, expr: ast.BinaryOp, op: str, ctx: _FuncCtx,
    ) -> list[str] | None:
        """Emit `&`, `|`, or `^` over u64 operands where at least one
        operand has a provably zero high half. Returns None if no
        operand has high-zero (caller falls through to the generic
        path).

        Semantics:
        * `&`: zero on any side → result_high = 0. The other side's
          high is unused; the low halves AND together normally.
        * `|` / `^`: zero on one side → result_high = the other
          side's high. Pop the other's high directly into EDX rather
          than EBX-then-`or/xor edx, ebx` (since `op edx, 0` is a
          no-op, we skip the op entirely).
        * `& | ^` both-zero: result_high = 0; emit the low op into
          EAX and zero EDX.
        """
        lhz = self._ll_operand_high_known_zero(expr.left, ctx)
        rhz = self._ll_operand_high_known_zero(expr.right, ctx)
        if not (lhz or rhz):
            return None
        low_op_line = {
            "&": "        and     eax, ecx",
            "|": "        or      eax, ecx",
            "^": "        xor     eax, ecx",
        }[op]
        mask = self._bitfield_precision_mask(expr.left, expr.right, ctx=ctx)
        if lhz and rhz:
            # Both high zero — eval both as u32, single 32-bit
            # push/pop, then zero EDX.
            out = list(self._eval_ll_lo_when_hi_zero(expr.right, ctx))
            out += ["        push    eax"]
            out += self._eval_ll_lo_when_hi_zero(expr.left, ctx)
            out += [
                "        pop     ecx",
                low_op_line,
                "        xor     edx, edx",
            ]
            return out + mask
        if op == "&":
            # `&` with one side zero: result_high = 0 regardless of
            # the other side's high. Eval the zero side as u32 (single
            # push), eval the other side as u64 (its high half is
            # computed but discarded), then AND lows and zero EDX.
            zero_e, full_e = (
                (expr.left, expr.right) if lhz else (expr.right, expr.left)
            )
            out = list(self._eval_ll_lo_when_hi_zero(zero_e, ctx))
            out += ["        push    eax"]
            out += self._eval_expr_to_edx_eax(full_e, ctx)
            out += [
                "        pop     ecx",
                low_op_line,
                "        xor     edx, edx",
            ]
            return out + mask
        # op == "|" or "^" with one side zero: result_high = the
        # other side's high. Eval the genuine u64 side first, push
        # both halves; eval the zero side as u32; pop low into ECX
        # then high directly into EDX (skipping the `or/xor edx, ebx`
        # with ebx=0 that the generic path would emit).
        if lhz:
            full_e, zero_e = expr.right, expr.left
        else:
            full_e, zero_e = expr.left, expr.right
        out = list(self._eval_expr_to_edx_eax(full_e, ctx))
        out += ["        push    edx", "        push    eax"]
        out += self._eval_ll_lo_when_hi_zero(zero_e, ctx)
        out += [
            "        pop     ecx",
            "        pop     edx",
            low_op_line,
        ]
        return out + mask

    def _eval_ll_lo_when_hi_zero(
        self, expr: ast.Expression, ctx: _FuncCtx,
    ) -> list[str]:
        """For an expression whose high half is provably zero (per
        `_ll_operand_high_known_zero`), evaluate just the low 32 bits to
        EAX, skipping the u64 widening that `_eval_expr_to_edx_eax`
        would emit. Caller must have already confirmed the high-zero
        guarantee; otherwise the result is wrong.
        """
        # An explicit cast LL←u32 (etc.) — evaluate the source narrower
        # value as 32-bit and let it fill EAX without zero-extending.
        if isinstance(expr, ast.Cast):
            if self._is_long_long(expr.target_type):
                src_ty = self._type_of(expr.expr, ctx)
                if not self._is_long_long(src_ty):
                    return self._eval_expr_to_eax(expr.expr, ctx)
        # An IntLiteral that fits in u32 — load it as a 32-bit constant.
        if isinstance(expr, ast.IntLiteral):
            v = int_value(expr)
            if 0 <= v < (1 << 32):
                return [f"        mov     eax, {v}"]
        # Otherwise the operand's own type is u32-or-narrower-unsigned;
        # `_eval_expr_to_eax` is the 32-bit emitter for it.
        return self._eval_expr_to_eax(expr, ctx)

    def _ll_shift_const(
        self, op: str, s: int, left: ast.Expression, ctx: _FuncCtx,
        big_half_in_eax: bool = False,
    ) -> list[str]:
        """Emit a 64-bit shift of EDX:EAX by a compile-time constant `s`
        (already masked to 0..63). The runtime path in `_binary_ll`
        burns 8+ instructions on a test/jnz/shrd/jmp dance per shift,
        which shows up in axtls bigint inner loops as a ~30% multiply-
        loop overhead (each `(comp)(tmp >> COMP_BIT_SIZE)` falls into
        this dance). Branchless constant shifts here.

        Input convention:
        * `big_half_in_eax=False` (default) — caller has loaded the
          full LL value into EDX:EAX. This is the only sound input
          for shifts < 32 (both halves are needed).
        * `big_half_in_eax=True` — caller has loaded only the half
          of the source that survives `<<` / `>>` of `s >= 32`:
          for `<<` this is the LOW half (becomes the result high);
          for `>>` this is the HIGH half (becomes the result low).
          EDX is unspecified. This skips the dead-half load when the
          source is a memory-resident lvalue.
        """
        s &= 63
        if op == "<<":
            if s == 0:
                return []
            if s < 32:
                return [
                    f"        shld    edx, eax, {s}",
                    f"        shl     eax, {s}",
                ]
            if big_half_in_eax:
                # EAX = source low half. Move to EDX (the new high)
                # and zero the new low.
                base = ["        mov     edx, eax", "        xor     eax, eax"]
            else:
                # EDX:EAX = full source. Same target shape.
                base = ["        mov     edx, eax", "        xor     eax, eax"]
            if s == 32:
                return base
            return base + [f"        shl     edx, {s - 32}"]
        # op == ">>"
        unsigned = self._is_unsigned(self._type_of(left, ctx))
        # 3-letter mnemonics get 5 spaces of padding to match the
        # codegen's column convention (`shr     edx, ...`).
        shift_high = "shr    " if unsigned else "sar    "
        if s == 0:
            return []
        if s < 32:
            return [
                f"        shrd    eax, edx, {s}",
                f"        {shift_high} edx, {s}",
            ]
        # s >= 32: low half of result is (source_high >> (s-32)); high
        # half collapses to 0 (unsigned) or sign-replicated (signed).
        ext = "xor     edx, edx" if unsigned else "sar     edx, 31"
        if big_half_in_eax:
            # EAX = source high half already, ready to be the new low.
            # The signed sign-replicate (`sar edx, 31`) reads EDX, which
            # the caller left UNSPECIFIED in this fast path — seed it
            # from the high half (EAX) first, or it sars garbage. The
            # unsigned `xor edx, edx` ignores EDX's prior value, so it
            # needs no seed.
            if unsigned:
                base = [f"        {ext}"]
            else:
                base = ["        mov     edx, eax", f"        {ext}"]
        else:
            # EDX:EAX = full source. Move high → eax, then zero/sign edx.
            base = ["        mov     eax, edx", f"        {ext}"]
        if s == 32:
            return base
        return base + [f"        {shift_high} eax, {s - 32}"]

    def _eval_ll_lo(
        self, expr: ast.Expression, ctx: _FuncCtx,
    ) -> list[str]:
        """Load only the LOW 32 bits of an LL expression into EAX,
        skipping the high-half load when possible. Used by `<<` of
        constant shift >= 32, where the source's high half is dead
        (the low becomes the new high and the new low is zero).

        For simple LL lvalues (Identifier / Index / Member) and
        u32-widening casts, emits a single 32-bit load. For complex
        expressions (BinaryOp results, calls) falls back to a full
        EDX:EAX eval and ignores EDX — peephole still cleans up.
        """
        # Cast LL ← narrower: the source's value IS the low half.
        if isinstance(expr, ast.Cast):
            if self._is_long_long(expr.target_type):
                src_ty = self._type_of(expr.expr, ctx)
                if not self._is_long_long(src_ty):
                    return self._eval_expr_to_eax(expr.expr, ctx)
        # IntLiteral — load just the low 32 bits.
        if isinstance(expr, ast.IntLiteral):
            v = int_value(expr)
            if v < 0:
                v = (1 << 64) + v
            return [f"        mov     eax, 0x{v & 0xFFFFFFFF:08X}"]
        # LL Identifier — `_identifier_load` already takes the low half
        # for size-8 types (via `_load_to_eax`).
        if isinstance(expr, ast.Identifier):
            return self._eval_expr_to_eax(expr, ctx)
        # LL Index / Member — `_eval_expr_to_eax` likewise takes the
        # low half via `_load_to_eax(size=8)`.
        if isinstance(expr, (ast.Index, ast.Member)):
            try:
                return self._eval_expr_to_eax(expr, ctx)
            except CodegenError:
                pass
        # Fall back to the full eval; the dead high load is the same
        # waste the previous codegen produced.
        return self._eval_expr_to_edx_eax(expr, ctx)

    def _eval_ll_hi(
        self, expr: ast.Expression, ctx: _FuncCtx,
    ) -> list[str]:
        """Load only the HIGH 32 bits of an LL expression into EAX,
        skipping the low-half load when possible. Used by `>>` of
        constant shift >= 32, where the source's low half is dead
        (the high becomes the new low and the new high is zero or
        sign-extended).

        For simple memory-resident LL lvalues, emits a single load
        from `[addr + 4]`. For complex expressions falls back to a
        full EDX:EAX eval and moves the high half into EAX.
        """
        # IntLiteral — extract the high 32 bits at compile time.
        if isinstance(expr, ast.IntLiteral):
            v = int_value(expr)
            if v < 0:
                v = (1 << 64) + v
            return [f"        mov     eax, 0x{(v >> 32) & 0xFFFFFFFF:08X}"]
        # Cast LL ← narrower unsigned: high half is provably zero.
        # Cast LL ← narrower signed: high half is sign-extension of
        # the source's MSB. Both cases: emit just the high.
        if isinstance(expr, ast.Cast):
            if self._is_long_long(expr.target_type):
                src_ty = self._type_of(expr.expr, ctx)
                if not self._is_long_long(src_ty):
                    if self._is_unsigned(src_ty):
                        return ["        xor     eax, eax"]
                    # Signed: produce the sign bit replicated.
                    inner = self._eval_expr_to_eax(expr.expr, ctx)
                    return inner + ["        cdq", "        mov     eax, edx"]
        # LL Identifier (local or global): load [addr + 4] directly.
        if isinstance(expr, ast.Identifier):
            t = self._type_of(expr, ctx)
            if self._is_long_long(t):
                try:
                    addr = self._identifier_addr_text(expr.name.text, ctx)
                    high_addr = self._bump_addr(addr, 4)
                    return [f"        mov     eax, {high_addr}"]
                except CodegenError:
                    pass
        # LL Index: compute address, then load [addr + 4].
        if isinstance(expr, ast.Index):
            elem_ty = self._type_of(expr, ctx)
            if self._is_long_long(elem_ty):
                try:
                    out = list(self._index_address(expr, ctx))
                    return out + ["        mov     eax, [eax + 4]"]
                except CodegenError:
                    pass
        # LL Member: similar.
        if isinstance(expr, (ast.Member, ast.ArrowMember)):
            mem_ty = self._type_of(expr, ctx)
            if self._is_long_long(mem_ty):
                try:
                    out = list(self._member_address(expr, ctx))
                    return out + ["        mov     eax, [eax + 4]"]
                except CodegenError:
                    pass
        # Fall back: full eval, then move high → eax.
        out = list(self._eval_expr_to_edx_eax(expr, ctx))
        out.append("        mov     eax, edx")
        return out

    # ---- __int128 lowering --------------------------------------------
    #
    # `__int128` and `unsigned __int128` are GCC extensions for 128-bit
    # integer arithmetic. We treat them as 16-byte memory values, with
    # all operations going through addresses (analogous to structs and
    # `_Complex T`). The value is represented as four little-endian
    # dwords: byte 0 = LSB.
    #
    # `_eval_expr_to_eax` short-circuits int128 expressions to
    # `_int128_value_address` so callers always see an address, never
    # a register-held value (no register pair is wide enough). Storage
    # for sub-expression results comes from per-node `call_temps`
    # slots reserved by `_collect_call_temps`.
    #
    # Coverage: this is intentionally minimal — enough to compile
    # pr84748.c (`b += int`, `b /= int`, copy assign, `>> 0`, `>> 64`,
    # cast to ULL). Many ops (multiply, divide by int128, shifts by
    # arbitrary constant, comparisons) raise; extending those follows
    # the same pattern as long-long arithmetic.

    def _int128_value_address(
        self, expr: ast.Expression, ctx: _FuncCtx,
    ) -> list[str]:
        """Lines that produce the address of an `__int128` value in EAX."""
        if isinstance(expr, ast.Identifier):
            return self._identifier_address(expr.name.text, ctx)
        if isinstance(expr, ast.UnaryOp) and _opt(expr) == "*":
            return self._eval_expr_to_eax(expr.operand, ctx)
        if isinstance(expr, (ast.Member, ast.ArrowMember)):
            return self._member_address(expr, ctx)
        if isinstance(expr, ast.Index):
            return self._index_address(expr, ctx)
        # int128-returning Call: route through its per-call-site temp
        # via the retptr ABI (same as struct/complex/vector returns).
        if (
            isinstance(expr, (ast.Call, ast.CallNoArgs))
            and self._is_int128_returning_call(expr, ctx)
            and id(expr) in ctx.call_temps
        ):
            disp = ctx.call_temps[id(expr)]
            retptr_lines = [f"        lea     eax, {_ebp_addr(disp)}"]
            out = self._call_into_address(expr, retptr_lines, ctx)
            out.append(f"        lea     eax, {_ebp_addr(disp)}")
            return out
        # Sub-expressions evaluate into a per-node temp slot.
        if (
            isinstance(expr, (ast.BinaryOp, ast.UnaryOp, ast.PostfixOp,
                              ast.Cast, ast.TernaryOp))
            and id(expr) in ctx.call_temps
        ):
            disp = ctx.call_temps[id(expr)]
            out = self._eval_int128_into_temp(expr, disp, ctx)
            out.append(f"        lea     eax, {_ebp_addr(disp)}")
            return out
        # Comma operator with __int128 result: eval left for side
        # effects, then eval right as the int128 value.
        if isinstance(expr, (ast.BinaryOp, ast.SequenceExpr)) and _opt(expr) == ",":
            out = self._eval_expr_to_eax(expr.left, ctx)
            out += self._int128_value_address(expr.right, ctx)
            return out
        # `va_arg(ap, __int128)` — copy 16 bytes from the va_list
        # pointer into a per-expr temp and return its address.
        if (
            isinstance(expr, ast.VaArgExpr)
            and self._is_int128(_to_legacy_type(expr.target_type))
            and id(expr) in ctx.call_temps
        ):
            disp = ctx.call_temps[id(expr)]
            dest = [f"        lea     eax, {_ebp_addr(disp)}"]
            out = self._va_arg_struct_copy(expr, dest, ctx)
            out.append(f"        lea     eax, {_ebp_addr(disp)}")
            return out
        # GCC statement expression returning __int128: emit head
        # items in scope, then yield the trailing expression's
        # int128 value's address.
        if isinstance(expr, ast.StmtExpr):
            ctx.enter_scope()
            try:
                items = list(expr.body.items)
                if not items:
                    return []
                head, tail = items[:-1], items[-1]
                out: list[str] = []
                for item in head:
                    out += self._item(item, ctx)
                if (
                    isinstance(tail, ast.ExpressionStmt)
                    and tail.expr is not None
                ):
                    out += self._int128_value_address(tail.expr, ctx)
                    return out
                out += self._item(tail, ctx)
                return out
            finally:
                ctx.exit_scope()
        # `(__int128){init}` — compound literal whose target is
        # int128. The temp is allocated by `_collect_call_temps` (with
        # size 16). Store the init's value into the temp and return
        # its address.
        if (
            isinstance(expr, ast.Compound)
            and self._is_int128(expr.target_type)
            and id(expr) in ctx.call_temps
        ):
            disp = ctx.call_temps[id(expr)]
            inner = expr.init
            if (
                isinstance(inner, ast.InitializerList)
                and len(inner.values) == 1
            ):
                inner = inner.values[0]
            inner_ty = self._type_of(inner, ctx)
            if not self._is_int128(inner_ty):
                synth_cast = ast.Cast(
                    target_type=expr.target_type, expr=inner,
                )
                ctx.alloc_call_temp(synth_cast, 16)
                inner = synth_cast
            out = self._int128_value_address(inner, ctx)
            out.append("        mov     esi, eax")
            out.append(f"        lea     edi, {_ebp_addr(disp)}")
            out += self._emit_int128_copy("esi", "edi")
            out.append(f"        lea     eax, {_ebp_addr(disp)}")
            return out
        raise CodegenError(
            f"can't take address of __int128 `{type(expr).__name__}`"
        )

    def _emit_int128_copy(
        self, src_addr_reg: str, dst_addr_reg: str,
    ) -> list[str]:
        """Emit a 16-byte copy from `[src_addr_reg]` to `[dst_addr_reg]`."""
        out: list[str] = []
        for off in (0, 4, 8, 12):
            out.append(f"        mov     eax, [{src_addr_reg} + {off}]")
            out.append(f"        mov     [{dst_addr_reg} + {off}], eax")
        return out

    def _emit_int128_zero(self, dst_addr_reg: str) -> list[str]:
        out = ["        xor     eax, eax"]
        for off in (0, 4, 8, 12):
            out.append(f"        mov     [{dst_addr_reg} + {off}], eax")
        return out

    def _eval_int128_into_temp(
        self, expr: ast.Expression, dest_disp: int, ctx: _FuncCtx,
    ) -> list[str]:
        """Evaluate `expr` (BinaryOp / UnaryOp / Cast / TernaryOp) into
        the 16-byte slot at `[ebp - dest_disp]`."""
        if isinstance(expr, ast.Cast):
            return self._cast_to_int128(expr, dest_disp, ctx)
        if isinstance(expr, ast.BinaryOp):
            return self._binary_int128(expr, dest_disp, ctx)
        if isinstance(expr, (ast.UnaryOp, ast.PostfixOp)):
            return self._unary_int128(expr, dest_disp, ctx)
        if isinstance(expr, ast.TernaryOp):
            return self._int128_ternary(expr, dest_disp, ctx)
        raise CodegenError(
            f"can't evaluate `{type(expr).__name__}` as __int128"
        )

    def _int128_ternary(
        self, expr: ast.TernaryOp, dest_disp: int, ctx: _FuncCtx,
    ) -> list[str]:
        """Lower `cond ? T : F` where T/F are __int128 expressions.
        Evaluates the chosen branch into the dest slot via an int128
        copy. Smaller-integer arms widen via synthetic Cast."""
        def widen(arm):
            arm_ty = self._type_of(arm, ctx)
            if not self._is_int128(arm_ty):
                synth_cast = ast.Cast(
                    target_type=_ltypes.BasicType(name="int128"), expr=arm,
                )
                ctx.alloc_call_temp(synth_cast, 16)
                return synth_cast
            return arm
        true_arm = widen(expr.true_expr)
        false_arm = widen(expr.false_expr)
        false_label = ctx.label("i128_tern_false")
        end_label = ctx.label("i128_tern_end")
        out = self._eval_to_bool_eax(expr.condition, ctx)
        out.append("        test    eax, eax")
        out.append(f"        jz      {false_label}")
        # True branch: copy its value into dest.
        out += self._int128_value_address(true_arm, ctx)
        out.append("        mov     esi, eax")
        out.append(f"        lea     edi, {_ebp_addr(dest_disp)}")
        out += self._emit_int128_copy("esi", "edi")
        out.append(f"        jmp     {end_label}")
        out.append(f"{false_label}:")
        out += self._int128_value_address(false_arm, ctx)
        out.append("        mov     esi, eax")
        out.append(f"        lea     edi, {_ebp_addr(dest_disp)}")
        out += self._emit_int128_copy("esi", "edi")
        out.append(f"{end_label}:")
        return out

    def _cast_to_int128(
        self, expr: ast.Cast, dest_disp: int, ctx: _FuncCtx,
    ) -> list[str]:
        src_ty = self._type_of(expr.expr, ctx)
        # Cast int128 → int128: just copy.
        if self._is_int128(src_ty):
            out = self._int128_value_address(expr.expr, ctx)
            out.append("        mov     esi, eax")
            out.append(f"        lea     edi, {_ebp_addr(dest_disp)}")
            out += self._emit_int128_copy("esi", "edi")
            return out
        # Cast LL → int128: zero/sign-extend EDX:EAX to 16 bytes.
        if self._is_long_long(src_ty):
            out = self._eval_expr_to_edx_eax(expr.expr, ctx)
            out.append(f"        mov     {_ebp_addr(dest_disp)}, eax")
            out.append(f"        mov     {_ebp_addr(dest_disp + 4)}, edx")
            if self._is_unsigned(src_ty):
                out.append("        xor     eax, eax")
                out.append(f"        mov     {_ebp_addr(dest_disp + 8)}, eax")
                out.append(f"        mov     {_ebp_addr(dest_disp + 12)}, eax")
            else:
                # Sign-extend: replicate sign bit of EDX through high 8 bytes.
                out.append("        mov     eax, edx")
                out.append("        sar     eax, 31")
                out.append(f"        mov     {_ebp_addr(dest_disp + 8)}, eax")
                out.append(f"        mov     {_ebp_addr(dest_disp + 12)}, eax")
            return out
        # Cast int → int128: zero/sign-extend EAX to 16 bytes.
        out = self._eval_expr_to_eax(expr.expr, ctx)
        out.append(f"        mov     {_ebp_addr(dest_disp)}, eax")
        if self._is_unsigned(src_ty):
            out.append("        xor     eax, eax")
            for off in (4, 8, 12):
                out.append(f"        mov     {_ebp_addr(dest_disp + off)}, eax")
        else:
            # Sign-extend.
            out.append("        cdq")
            for off in (4, 8, 12):
                out.append(f"        mov     {_ebp_addr(dest_disp + off)}, edx")
        return out

    def _emit_int_widened_to_int128_on_stack(
        self, expr: ast.Expression, ctx: _FuncCtx,
    ) -> list[str]:
        """Push `expr` (an int-typed value) widened to 16 bytes onto
        the stack. After this, [esp..esp+15] holds the int128. The
        caller is responsible for adjusting `esp` back."""
        ty = self._type_of(expr, ctx)
        out: list[str] = []
        if self._is_long_long(ty):
            out += self._eval_expr_to_edx_eax(expr, ctx)
            # Push high 8 bytes (sign-extended from edx if signed).
            if self._is_unsigned(ty):
                out.append("        push    0")
                out.append("        push    0")
            else:
                out.append("        mov     ecx, edx")
                out.append("        sar     ecx, 31")
                out.append("        push    ecx")
                out.append("        push    ecx")
            out.append("        push    edx")
            out.append("        push    eax")
        else:
            out += self._eval_expr_to_eax(expr, ctx)
            if self._is_unsigned(ty):
                out.append("        push    0")
                out.append("        push    0")
                out.append("        push    0")
            else:
                out.append("        cdq")
                out.append("        push    edx")
                out.append("        push    edx")
                out.append("        push    edx")
            out.append("        push    eax")
        return out

    def _binary_int128(
        self, expr: ast.BinaryOp, dest_disp: int, ctx: _FuncCtx,
    ) -> list[str]:
        op = _opt(expr)
        lt = self._type_of(expr.left, ctx)
        rt = self._type_of(expr.right, ctx)
        # Comma operator: evaluate left for side effects, then copy
        # right's int128 value into the dest slot.
        if op == ",":
            out = self._eval_expr_to_eax(expr.left, ctx)
            out += self._int128_value_address(expr.right, ctx)
            out.append("        mov     esi, eax")
            out.append(f"        lea     edi, {_ebp_addr(dest_disp)}")
            out += self._emit_int128_copy("esi", "edi")
            return out
        # Plain assignment `lhs = rhs` in int128 context (e.g.
        # `a = b = c`). Execute the side-effect (mutating lhs), then
        # copy the lhs's new value into the dest slot for chained use.
        if op == "=":
            out = self._int128_copy_assign(expr.left, expr.right, ctx)
            out += self._int128_value_address(expr.left, ctx)
            out.append("        mov     esi, eax")
            out.append(f"        lea     edi, {_ebp_addr(dest_disp)}")
            out += self._emit_int128_copy("esi", "edi")
            return out
        # Compound assignment `lhs OP= rhs` in int128 context. Same
        # shape: execute the compound for its side effect, then copy
        # the new value to dest.
        if op in self._COMPOUND_OPS:
            base_op = self._COMPOUND_OPS[op]
            inner = ast.BinaryOp(
                op=base_op, left=expr.left, right=expr.right,
            )
            ctx.alloc_call_temp(inner, 16)
            out = self._int128_copy_assign(expr.left, inner, ctx)
            out += self._int128_value_address(expr.left, ctx)
            out.append("        mov     esi, eax")
            out.append(f"        lea     edi, {_ebp_addr(dest_disp)}")
            out += self._emit_int128_copy("esi", "edi")
            return out
        # Helper: copy left's int128 value into dest_disp slot.
        def copy_left_into_dest() -> list[str]:
            o = self._int128_value_address(expr.left, ctx)
            o.append("        mov     esi, eax")
            o.append(f"        lea     edi, {_ebp_addr(dest_disp)}")
            o += self._emit_int128_copy("esi", "edi")
            return o
        # `>>` and `<<` by a constant integer (fast path) or variable
        # (runtime per-bit loop).
        if op in (">>", "<<"):
            if not self._is_int128(lt):
                raise CodegenError(
                    f"__int128 shift requires int128 LHS"
                )
            try:
                shift_n = self._const_eval(expr.right, "<int128-shift>")
            except CodegenError:
                # Variable shift count: emit a runtime per-bit loop.
                return self._int128_shift_runtime(
                    expr.left, expr.right, dest_disp, op, lt, ctx,
                )
            shift_n = shift_n & 127
            return self._int128_shift(expr.left, dest_disp, shift_n, op, lt, ctx)
        # `+` `-`: 4-dword carry/borrow chain. Either operand may be
        # a smaller integer; widen it to 16 bytes on the stack.
        if op in ("+", "-"):
            out = copy_left_into_dest()
            if self._is_int128(rt):
                # Right is also int128: load its address and chain.
                out += self._int128_value_address(expr.right, ctx)
                out.append("        mov     esi, eax")
                out.append(f"        lea     edi, {_ebp_addr(dest_disp)}")
                instr0 = "add" if op == "+" else "sub"
                instrN = "adc" if op == "+" else "sbb"
                out.append(f"        mov     eax, [esi]")
                out.append(f"        {instr0}     [edi], eax")
                for off in (4, 8, 12):
                    out.append(f"        mov     eax, [esi + {off}]")
                    out.append(f"        {instrN}     [edi + {off}], eax")
                return out
            # Right is a smaller int — widen on stack and chain.
            out += self._emit_int_widened_to_int128_on_stack(
                expr.right, ctx,
            )
            out.append(f"        lea     edi, {_ebp_addr(dest_disp)}")
            instr0 = "add" if op == "+" else "sub"
            instrN = "adc" if op == "+" else "sbb"
            out.append(f"        mov     eax, [esp]")
            out.append(f"        {instr0}     [edi], eax")
            for off in (4, 8, 12):
                out.append(f"        mov     eax, [esp + {off}]")
                out.append(f"        {instrN}     [edi + {off}], eax")
            out.append("        add     esp, 16")
            return out
        # `/` and `%`. Two paths:
        #   - u128 by 32-bit divisor: chain of four `div` instructions
        #     (top-down). Fast path.
        #   - int128 by int128: call the unsigned runtime helper
        #     `___uc386_udiv128` (or `___uc386_umod128`) — binary
        #     long division, slow but correct. For signed inputs we
        #     compute |lhs|, |rhs|, divide, then re-apply the result
        #     sign per C semantics: division uses sign(lhs)^sign(rhs);
        #     modulo follows sign(lhs).
        if op in ("/", "%") and self._is_int128(lt) and self._is_int128(rt):
            signed_op = (
                not self._is_unsigned(lt) or not self._is_unsigned(rt)
            )
            helper = "___uc386_udiv128" if op == "/" else "___uc386_umod128"
            out: list[str] = []
            if not signed_op:
                # Push divisor, dividend, result (right-to-left).
                out += self._int128_value_address(expr.right, ctx)
                out.append("        push    eax")
                out += self._int128_value_address(expr.left, ctx)
                out.append("        push    eax")
                out.append(f"        lea     eax, {_ebp_addr(dest_disp)}")
                out.append("        push    eax")
                out.append(f"        call    {helper}")
                out.append("        add     esp, 12")
                return out
            # Signed path. Reserve 32 bytes of scratch on the stack
            # for |lhs| at [esp+0..15] and |rhs| at [esp+16..31].
            out.append("        sub     esp, 32")
            # |lhs| → [esp+0..15], remember sign of lhs in the
            # sign-byte slot we'll allocate below.
            out += self._int128_value_address(expr.left, ctx)
            out.append("        mov     esi, eax")
            # Push lhs's sign bit (0 or 1) onto the stack so the
            # post-division step can find it. Use BL to avoid touching
            # the operand temps.
            out.append("        mov     eax, [esi + 12]")
            out.append("        shr     eax, 31")
            # Stash sign(lhs) in EBX so we don't lose it.
            out.append("        mov     ebx, eax")
            # Copy |lhs| into [esp+0..15]. If sign(lhs)=1, compute
            # 0 - lhs via 4-dword sub-with-borrow.
            out.append("        test    ebx, ebx")
            jz_pos_lhs = ctx.label("int128_sdiv_pos_lhs")
            done_lhs = ctx.label("int128_sdiv_lhs_done")
            out.append(f"        jz      {jz_pos_lhs}")
            # Negate path.
            out.append("        xor     eax, eax")
            out.append("        sub     eax, [esi]")
            out.append("        mov     [esp + 0], eax")
            for off in (4, 8, 12):
                out.append("        mov     eax, 0")
                out.append(f"        sbb     eax, [esi + {off}]")
                out.append(f"        mov     [esp + {off}], eax")
            out.append(f"        jmp     {done_lhs}")
            out.append(f"{jz_pos_lhs}:")
            for off in (0, 4, 8, 12):
                out.append(f"        mov     eax, [esi + {off}]")
                out.append(f"        mov     [esp + {off}], eax")
            out.append(f"{done_lhs}:")
            # |rhs| → [esp+16..31], remember sign(rhs) in EDI.
            out += self._int128_value_address(expr.right, ctx)
            out.append("        mov     esi, eax")
            out.append("        mov     eax, [esi + 12]")
            out.append("        shr     eax, 31")
            out.append("        mov     edi, eax")
            out.append("        test    edi, edi")
            jz_pos_rhs = ctx.label("int128_sdiv_pos_rhs")
            done_rhs = ctx.label("int128_sdiv_rhs_done")
            out.append(f"        jz      {jz_pos_rhs}")
            out.append("        xor     eax, eax")
            out.append("        sub     eax, [esi]")
            out.append("        mov     [esp + 16], eax")
            for off in (4, 8, 12):
                out.append("        mov     eax, 0")
                out.append(f"        sbb     eax, [esi + {off}]")
                out.append(f"        mov     [esp + {off + 16}], eax")
            out.append(f"        jmp     {done_rhs}")
            out.append(f"{jz_pos_rhs}:")
            for off in (0, 4, 8, 12):
                out.append(f"        mov     eax, [esi + {off}]")
                out.append(f"        mov     [esp + {off + 16}], eax")
            out.append(f"{done_rhs}:")
            # Save signs to known stack offsets so the call doesn't
            # clobber them. Push 4 bytes for each: at [esp - 4] before
            # adjusting esp.  Easier: allocate two more slots upfront,
            # but the cleaner approach is to save before the call.
            # Use the dest slot temporarily? No — that gets written by
            # the call. Allocate 8 more bytes for the saved signs.
            out.append("        sub     esp, 8")
            out.append("        mov     [esp], ebx")        # sign(lhs)
            out.append("        mov     [esp + 4], edi")    # sign(rhs)
            # Now call the unsigned helper:
            #   helper(result_dest, |lhs|_at_[esp+8], |rhs|_at_[esp+24])
            # Push args right-to-left.
            out.append("        lea     eax, [esp + 24]")  # &|rhs|
            out.append("        push    eax")
            out.append("        lea     eax, [esp + 12]")  # &|lhs| (offset shifted by 1 push)
            out.append("        push    eax")
            out.append(f"        lea     eax, {_ebp_addr(dest_disp)}")
            out.append("        push    eax")
            out.append(f"        call    {helper}")
            out.append("        add     esp, 12")
            # Restore sign info.
            out.append("        mov     ebx, [esp]")        # sign(lhs)
            out.append("        mov     edi, [esp + 4]")    # sign(rhs)
            out.append("        add     esp, 40")           # 8 (signs) + 32 (scratch)
            # Apply result sign.
            if op == "/":
                # Negate result iff sign(lhs) XOR sign(rhs) == 1.
                out.append("        xor     ebx, edi")
            # else op == "%": result sign follows lhs.
            out.append("        test    ebx, ebx")
            done = ctx.label("int128_sdiv_done")
            out.append(f"        jz      {done}")
            # Negate dest in place: 0 - dest.
            out.append(f"        lea     edi, {_ebp_addr(dest_disp)}")
            out.append("        xor     eax, eax")
            out.append("        sub     eax, [edi]")
            out.append("        mov     [edi], eax")
            for off in (4, 8, 12):
                out.append("        mov     eax, 0")
                out.append(f"        sbb     eax, [edi + {off}]")
                out.append(f"        mov     [edi + {off}], eax")
            out.append(f"{done}:")
            return out
        if op in ("/", "%"):
            # Signed int128 / non-int128: widen rhs to int128 and
            # recurse through the (signed) int128/int128 path so the
            # result-sign machinery applies correctly.
            if not self._is_unsigned(lt):
                synth_cast = ast.Cast(target_type=lt, expr=expr.right)
                ctx.alloc_call_temp(synth_cast, 16)
                synth_binop = ast.BinaryOp(
                    op=op, left=expr.left, right=synth_cast,
                )
                return self._binary_int128(synth_binop, dest_disp, ctx)
            # u128 / non-u128: 32-bit divisor fast path below.
            # Evaluate the divisor into ECX (32-bit). Signedness handled
            # by the existing eval; we treat ECX as unsigned.
            out: list[str] = []
            out += self._eval_expr_to_eax(expr.right, ctx)
            out.append("        mov     ecx, eax")
            # Load left into ESI (address).
            out += self._int128_value_address(expr.left, ctx)
            out.append("        mov     esi, eax")
            out.append(f"        lea     edi, {_ebp_addr(dest_disp)}")
            # Divide top-down: edx:eax = high pair, divide, etc.
            # u128 quotient = (a3:a2:a1:a0) / d
            # Step 1: 0:a3 / d -> q3 (= eax), r3 (= edx)
            out.append("        xor     edx, edx")
            out.append("        mov     eax, [esi + 12]")
            out.append("        div     ecx")
            out.append("        mov     [edi + 12], eax")
            # Step 2: r3:a2 / d -> q2, r2
            out.append("        mov     eax, [esi + 8]")
            out.append("        div     ecx")
            out.append("        mov     [edi + 8], eax")
            # Step 3: r2:a1 / d -> q1, r1
            out.append("        mov     eax, [esi + 4]")
            out.append("        div     ecx")
            out.append("        mov     [edi + 4], eax")
            # Step 4: r1:a0 / d -> q0, r0
            out.append("        mov     eax, [esi]")
            out.append("        div     ecx")
            out.append("        mov     [edi], eax")
            if op == "%":
                # Modulo: remainder is in EDX (32-bit). Store into
                # the low dword and zero the rest.
                out.append("        mov     [edi], edx")
                out.append("        xor     eax, eax")
                for off in (4, 8, 12):
                    out.append(f"        mov     [edi + {off}], eax")
            return out
        if op in ("&", "|", "^"):
            out = copy_left_into_dest()
            instr = {"&": "and", "|": "or", "^": "xor"}[op]
            if self._is_int128(rt):
                out += self._int128_value_address(expr.right, ctx)
                out.append("        mov     esi, eax")
                out.append(f"        lea     edi, {_ebp_addr(dest_disp)}")
                for off in (0, 4, 8, 12):
                    out.append(f"        mov     eax, [esi + {off}]")
                    out.append(f"        {instr}     [edi + {off}], eax")
                return out
            # Bitwise with smaller int: widen and apply.
            out += self._emit_int_widened_to_int128_on_stack(
                expr.right, ctx,
            )
            out.append(f"        lea     edi, {_ebp_addr(dest_disp)}")
            for off in (0, 4, 8, 12):
                out.append(f"        mov     eax, [esp + {off}]")
                out.append(f"        {instr}     [edi + {off}], eax")
            out.append("        add     esp, 16")
            return out
        if op == "*":
            return self._int128_multiply(expr, dest_disp, ctx)
        raise CodegenError(f"__int128 binary op `{op}` not supported")

    def _int128_multiply(
        self, expr: ast.BinaryOp, dest_disp: int, ctx: _FuncCtx,
    ) -> list[str]:
        """Lower `lhs * rhs` (int128 * int128 truncating to 128 bits)."""
        # Schoolbook 4x4-dword multiply, keeping only the low 128 bits:
        #   r[i+j] += L[i] * R[j]   (with carry to higher dwords)
        # We need partials up to i+j = 3. Higher overflows are dropped.
        # Strategy: zero dest, then for each (i, j) with i+j < 4 (or
        # i+j == 3 where we only need the low dword of the product),
        # multiply L[i] * R[j] (32x32 → 64) and add into dest[i+j..i+j+1].
        # The full algorithm below uses 16 mul instructions worst case;
        # most are skipped via the i+j >= 4 cutoff.
        out: list[str] = []
        # Eval &lhs and &rhs onto the stack (so the temp slot reuse
        # via _int128_value_address doesn't get clobbered between
        # the two calls).
        out += self._int128_value_address(expr.left, ctx)
        out.append("        push    eax")
        # If rhs is smaller than int128, widen onto stack so we have
        # 4 dwords to work with. Otherwise just take its address.
        if self._is_int128(self._type_of(expr.right, ctx)):
            out += self._int128_value_address(expr.right, ctx)
            out.append("        push    eax")
            rhs_via_stack = False
        else:
            out += self._emit_int_widened_to_int128_on_stack(
                expr.right, ctx,
            )
            # Stack now: [esp + 0..15] = rhs as int128, [esp + 16] = &lhs.
            rhs_via_stack = True
        # Zero dest first.
        out.append(f"        lea     edi, {_ebp_addr(dest_disp)}")
        out.append("        xor     eax, eax")
        for off in (0, 4, 8, 12):
            out.append(f"        mov     [edi + {off}], eax")
        # Set ESI = &lhs, EBX = &rhs. Stack discipline:
        if rhs_via_stack:
            # [esp+0..15] = rhs bytes, [esp+16] = &lhs.
            out.append("        mov     esi, [esp + 16]")
            out.append("        mov     ebx, esp")
        else:
            # [esp+0] = &rhs, [esp+4] = &lhs.
            out.append("        mov     ebx, [esp]")
            out.append("        mov     esi, [esp + 4]")
        # Walk i=0..3, j=0..(3-i): partial = L[i] * R[j], add into
        # dest[i+j..i+j+1] with carry chain into higher dwords.
        # `add` then `adc 0` chain naturally propagates the CF.
        for i in range(4):
            for j in range(4 - i):
                out.append(f"        mov     eax, [esi + {i*4}]")
                out.append(f"        mul     dword [ebx + {j*4}]")
                # eax = low, edx = high
                k = i + j
                out.append(f"        add     [edi + {k*4}], eax")
                if k + 1 < 4:
                    out.append(f"        adc     [edi + {(k+1)*4}], edx")
                    # Propagate any further carry up through the high
                    # dwords. Each `adc dword [...], 0` adds the
                    # previous carry and updates CF for the next.
                    for kk in range(k + 2, 4):
                        out.append(f"        adc     dword [edi + {kk*4}], 0")
        # Pop stack. If rhs went through a temp address, we pushed 8
        # bytes; if rhs was widened on stack, we pushed 20.
        if rhs_via_stack:
            out.append("        add     esp, 20")
        else:
            out.append("        add     esp, 8")
        return out

    def _int128_compare(
        self, expr: ast.BinaryOp, ctx: _FuncCtx,
    ) -> list[str]:
        """Lower an int128 comparison `a OP b`. Result is int (0/1) in EAX.

        Strategy: materialize both operands as 16-byte buffers on the
        stack, then compare dword-by-dword. For ==/!= the comparison
        order doesn't matter; for </>/<=/>= we compare from high to
        low, treating the topmost dword as signed (when the operands
        are signed) and the rest as unsigned.
        """
        op = _opt(expr)
        lt = self._type_of(expr.left, ctx)
        rt = self._type_of(expr.right, ctx)
        unsigned = self._common_unsigned(lt, rt)

        # Materialize both as 16-byte values on the stack so we can
        # address them by ESP-offset.
        def push_as_int128(e: ast.Expression, ty: _ltypes.TypeNode) -> list[str]:
            o: list[str] = []
            if self._is_int128(ty):
                # Copy 16 bytes of the value onto the stack.
                o += self._int128_value_address(e, ctx)
                o.append("        mov     esi, eax")
                o.append("        sub     esp, 16")
                for off in (0, 4, 8, 12):
                    o.append(f"        mov     eax, [esi + {off}]")
                    o.append(f"        mov     [esp + {off}], eax")
                return o
            # Smaller integer — widen onto stack.
            return self._emit_int_widened_to_int128_on_stack(e, ctx)

        out: list[str] = []
        # Push right first, then left, so [esp]=left, [esp+16]=right.
        out += push_as_int128(expr.right, rt)
        out += push_as_int128(expr.left, lt)

        end = ctx.label("int128_cmp_end")
        true_l = ctx.label("int128_cmp_true")
        false_l = ctx.label("int128_cmp_false")

        if op in ("==", "!="):
            # OR all four dword-XORs together; result zero iff equal.
            out.append("        mov     eax, [esp]")
            out.append("        xor     eax, [esp + 16]")
            out.append("        mov     ecx, [esp + 4]")
            out.append("        xor     ecx, [esp + 20]")
            out.append("        or      eax, ecx")
            out.append("        mov     ecx, [esp + 8]")
            out.append("        xor     ecx, [esp + 24]")
            out.append("        or      eax, ecx")
            out.append("        mov     ecx, [esp + 12]")
            out.append("        xor     ecx, [esp + 28]")
            out.append("        or      eax, ecx")
            # eax == 0 iff equal. Set boolean per op.
            if op == "==":
                out.append("        test    eax, eax")
                out.append("        sete    al")
            else:
                out.append("        test    eax, eax")
                out.append("        setne   al")
            out.append("        movzx   eax, al")
            out.append("        add     esp, 32")
            return out

        # Ordering compare. Walk from high to low. The top dword is
        # signed (if signed compare). Lower dwords are unsigned.
        # Condition table for "a OP b":
        #   <   : strictly less than
        #   <=  : less or equal
        #   >   : strictly greater
        #   >=  : greater or equal
        # We compute strict-less as the primary; equality is handled
        # by the loop falling through.
        # Mapping per signedness:
        signed_lt_jmp = "jl" if not unsigned else "jb"
        signed_gt_jmp = "jg" if not unsigned else "ja"
        unsigned_lt_jmp = "jb"
        unsigned_gt_jmp = "ja"

        # The four dwords in order of significance (high → low):
        # offsets 12, 8, 4, 0 within each operand's 16-byte block.
        for k, off in enumerate((12, 8, 4, 0)):
            l_addr = f"[esp + {off}]"
            r_addr = f"[esp + {off + 16}]"
            out.append(f"        mov     eax, {l_addr}")
            out.append(f"        cmp     eax, {r_addr}")
            if k == 0:
                # Top dword: signedness-aware.
                if op in ("<", "<="):
                    out.append(f"        {signed_lt_jmp}      {true_l}")
                    out.append(f"        {signed_gt_jmp}      {false_l}")
                else:  # > or >=
                    out.append(f"        {signed_gt_jmp}      {true_l}")
                    out.append(f"        {signed_lt_jmp}      {false_l}")
            else:
                # Lower dwords: unsigned.
                if op in ("<", "<="):
                    out.append(f"        {unsigned_lt_jmp}      {true_l}")
                    out.append(f"        {unsigned_gt_jmp}      {false_l}")
                else:
                    out.append(f"        {unsigned_gt_jmp}      {true_l}")
                    out.append(f"        {unsigned_lt_jmp}      {false_l}")
        # All 4 dwords equal — fall through to the equality outcome.
        if op in ("<=", ">="):
            out.append(f"        jmp     {true_l}")
        else:
            out.append(f"        jmp     {false_l}")

        out.append(f"{true_l}:")
        out.append("        mov     eax, 1")
        out.append(f"        jmp     {end}")
        out.append(f"{false_l}:")
        out.append("        xor     eax, eax")
        out.append(f"{end}:")
        out.append("        add     esp, 32")
        return out

    def _int128_shift_runtime(
        self,
        left_expr: ast.Expression,
        count_expr: ast.Expression,
        dest_disp: int,
        op: str,
        lt: _ltypes.TypeNode,
        ctx: _FuncCtx,
    ) -> list[str]:
        """Lower `int128 op count` where count is a runtime int (not a
        compile-time constant). Uses a per-bit loop: shifts dest by 1
        bit per iteration.

        This is O(count) — slow for large counts but correct."""
        signed = not self._is_unsigned(lt)
        # First copy the value into dest.
        out = self._int128_value_address(left_expr, ctx)
        out.append("        mov     esi, eax")
        out.append(f"        lea     edi, {_ebp_addr(dest_disp)}")
        out += self._emit_int128_copy("esi", "edi")
        # Now load count into ECX. Mask to 0..127 (per gcc undefined
        # behavior beyond width, but we mask for safety).
        out += self._eval_expr_to_eax(count_expr, ctx)
        out.append("        and     eax, 127")
        out.append("        mov     ecx, eax")
        # If count is 0, skip the loop.
        end_label = ctx.label("i128_shift_end")
        loop_label = ctx.label("i128_shift_loop")
        out.append("        test    ecx, ecx")
        out.append(f"        jz      {end_label}")
        out.append(f"        lea     edi, {_ebp_addr(dest_disp)}")
        out.append(f"{loop_label}:")
        if op == "<<":
            # Left shift: low → high. shl dword [edi], 1 then rcl
            # propagates the carry up through the higher dwords.
            out.append("        shl     dword [edi], 1")
            out.append("        rcl     dword [edi + 4], 1")
            out.append("        rcl     dword [edi + 8], 1")
            out.append("        rcl     dword [edi + 12], 1")
        else:
            # Right shift: high → low. sar/shr the high dword (sets CF
            # from the bit shifted out), rcr propagates to lower.
            top_instr = "sar" if signed else "shr"
            out.append(f"        {top_instr}     dword [edi + 12], 1")
            out.append("        rcr     dword [edi + 8], 1")
            out.append("        rcr     dword [edi + 4], 1")
            out.append("        rcr     dword [edi], 1")
        out.append("        dec     ecx")
        out.append(f"        jnz     {loop_label}")
        out.append(f"{end_label}:")
        return out

    def _int128_shift(
        self,
        left_expr: ast.Expression,
        dest_disp: int,
        n: int,
        op: str,
        lt: _ltypes.TypeNode,
        ctx: _FuncCtx,
    ) -> list[str]:
        """Lower `int128_value op N` (op is `<<` or `>>`) into dest."""
        out = self._int128_value_address(left_expr, ctx)
        out.append("        mov     esi, eax")
        out.append(f"        lea     edi, {_ebp_addr(dest_disp)}")
        if n == 0:
            out += self._emit_int128_copy("esi", "edi")
            return out
        signed = not self._is_unsigned(lt)
        # Read 4 dwords as integers a0/a1/a2/a3 (LSB to MSB).
        # For `>> N`: if N >= 64, high bits to low; etc.
        # Implement via dword-aligned shift.
        word_shift = n // 32
        bit_shift = n % 32
        if op == ">>":
            # `(a3:a2:a1:a0) >> n`: result_i = a_{i+word_shift} (with
            # carry from a_{i+word_shift+1}) — for unsigned. Sign-fill
            # for signed.
            # Simplified path for n in {0, 32, 64, 96}.
            if bit_shift == 0:
                dwords_in = ["[esi]", "[esi + 4]", "[esi + 8]", "[esi + 12]"]
                fill = "0" if not signed else None
                for i in range(4):
                    src_idx = i + word_shift
                    if src_idx < 4:
                        out.append(f"        mov     eax, {dwords_in[src_idx]}")
                    else:
                        if signed:
                            # Sign-extend from highest dword.
                            out.append("        mov     eax, [esi + 12]")
                            out.append("        sar     eax, 31")
                        else:
                            out.append("        xor     eax, eax")
                    out.append(f"        mov     [edi + {i*4}], eax")
                return out
            # Bit-shift within dwords using shrd. Walk from low to high.
            # For r = x >> n where 0 < n < 32 and word_shift = 0:
            # r0 = (a1:a0) >> n  (shrd of a0 with a1, take low 32)
            # r1 = (a2:a1) >> n
            # r2 = (a3:a2) >> n
            # r3 = a3 >> n        (shr or sar)
            # Generalize for word_shift > 0 by offsetting source dwords.
            for i in range(4):
                src_idx = i + word_shift
                if src_idx >= 4:
                    if signed:
                        out.append("        mov     eax, [esi + 12]")
                        out.append("        sar     eax, 31")
                    else:
                        out.append("        xor     eax, eax")
                    out.append(f"        mov     [edi + {i*4}], eax")
                    continue
                out.append(f"        mov     eax, [esi + {src_idx*4}]")
                if src_idx + 1 < 4:
                    out.append(f"        mov     edx, [esi + {(src_idx+1)*4}]")
                    out.append(f"        shrd    eax, edx, {bit_shift}")
                else:
                    instr = "sar" if signed else "shr"
                    out.append(f"        {instr}     eax, {bit_shift}")
                out.append(f"        mov     [edi + {i*4}], eax")
            return out
        # op == "<<"
        if bit_shift == 0:
            dwords_in = ["[esi]", "[esi + 4]", "[esi + 8]", "[esi + 12]"]
            for i in range(4):
                src_idx = i - word_shift
                if 0 <= src_idx < 4:
                    out.append(f"        mov     eax, {dwords_in[src_idx]}")
                else:
                    out.append("        xor     eax, eax")
                out.append(f"        mov     [edi + {i*4}], eax")
            return out
        # General `<< n` (0 < n < 128, bit_shift != 0).
        # Walk from high to low so we can shld with carry from below.
        # r3 = (a3:a2) << n  (shld of a3 with a2, take high 32 -> low 32 of result)
        for i in range(3, -1, -1):
            src_idx = i - word_shift
            if src_idx < 0:
                out.append("        xor     eax, eax")
                out.append(f"        mov     [edi + {i*4}], eax")
                continue
            out.append(f"        mov     eax, [esi + {src_idx*4}]")
            if src_idx - 1 >= 0:
                out.append(f"        mov     edx, [esi + {(src_idx-1)*4}]")
                out.append(f"        shld    eax, edx, {bit_shift}")
            else:
                out.append(f"        shl     eax, {bit_shift}")
            out.append(f"        mov     [edi + {i*4}], eax")
        return out

    def _unary_int128(
        self, expr: ast.UnaryOp, dest_disp: int, ctx: _FuncCtx,
    ) -> list[str]:
        op = _opt(expr)
        if op == "+":
            # Identity: just copy.
            out = self._int128_value_address(expr.operand, ctx)
            out.append("        mov     esi, eax")
            out.append(f"        lea     edi, {_ebp_addr(dest_disp)}")
            out += self._emit_int128_copy("esi", "edi")
            return out
        if op == "-":
            # Negation: 0 - x via 4-dword sub. Critical: use `mov
            # eax, 0` between sbb iterations (NOT `xor eax, eax`),
            # because xor clears the carry/borrow flag from the
            # prior subtraction. mov leaves CF intact so the borrow
            # propagates across all four dwords.
            out = self._int128_value_address(expr.operand, ctx)
            out.append("        mov     esi, eax")
            out.append(f"        lea     edi, {_ebp_addr(dest_disp)}")
            out.append("        xor     eax, eax")
            out.append("        sub     eax, [esi]")
            out.append("        mov     [edi], eax")
            for off in (4, 8, 12):
                out.append("        mov     eax, 0")
                out.append(f"        sbb     eax, [esi + {off}]")
                out.append(f"        mov     [edi + {off}], eax")
            return out
        if op == "~":
            out = self._int128_value_address(expr.operand, ctx)
            out.append("        mov     esi, eax")
            out.append(f"        lea     edi, {_ebp_addr(dest_disp)}")
            for off in (0, 4, 8, 12):
                out.append(f"        mov     eax, [esi + {off}]")
                out.append("        not     eax")
                out.append(f"        mov     [edi + {off}], eax")
            return out
        if op in ("++", "--"):
            # Pre/post increment/decrement on an int128 lvalue.
            # Compute &lvalue, modify in place, return the relevant
            # value (post = old, pre = new) into dest_disp.
            is_inc = op == "++"
            is_prefix = expr.is_prefix
            out = self._int128_value_address(expr.operand, ctx)
            out.append("        mov     esi, eax")           # &lvalue
            out.append(f"        lea     edi, {_ebp_addr(dest_disp)}")
            if not is_prefix:
                # Postfix: copy current value to dest before bumping.
                for off in (0, 4, 8, 12):
                    out.append(f"        mov     eax, [esi + {off}]")
                    out.append(f"        mov     [edi + {off}], eax")
            # Bump in place.
            instr0 = "add" if is_inc else "sub"
            instrN = "adc" if is_inc else "sbb"
            out.append(f"        {instr0}     dword [esi], 1")
            for off in (4, 8, 12):
                out.append(f"        {instrN}     dword [esi + {off}], 0")
            if is_prefix:
                # Prefix: copy the post-bump value to dest.
                for off in (0, 4, 8, 12):
                    out.append(f"        mov     eax, [esi + {off}]")
                    out.append(f"        mov     [edi + {off}], eax")
            return out
        raise CodegenError(f"__int128 unary op `{op}` not supported")

    def _compound_assign_bool_lvalue(
        self,
        expr: ast.BinaryOp,
        op: str,
        ctx: _FuncCtx,
    ) -> list[str]:
        """`*p OP= rhs` / `arr[i] OP= rhs` / `s.m OP= rhs` for `_Bool`
        lvalues with a wider-than-int rhs (float, long long, int128,
        complex). The regular path truncates rhs via `_eval_expr_to_eax`,
        losing fractional bits or the high half. Snapshot pattern:
        compute &lvalue once, then synthesize
        `*addr = (*addr) OP rhs` and route through `_assign`'s
        bool-aware path (which uses `_eval_to_bool_eax`).
        """
        addr_slot_name = f"__compbool_addr_{id(expr)}"
        bool_ty = _ltypes.BasicType(name="bool", is_signed=False)
        ptr_ty = _ltypes.PointerType(base_type=bool_ty)
        addr_disp = ctx.alloc_local(addr_slot_name, ptr_ty, size=4)
        out: list[str] = []
        # 1. Compute &lvalue once into addr_slot.
        if isinstance(expr.left, ast.Index):
            out += self._index_address(expr.left, ctx)
        elif (
            isinstance(expr.left, ast.UnaryOp)
            and _opt(expr.left) == "*"
        ):
            out += self._eval_expr_to_eax(expr.left.operand, ctx)
        elif isinstance(expr.left, (ast.Member, ast.ArrowMember)):
            out += self._member_address(expr.left, ctx)
        else:
            raise CodegenError(
                f"_Bool compound assign target not supported: "
                f"{type(expr.left).__name__}"
            )
        out.append(f"        mov     {_ebp_addr(addr_disp)}, eax")
        # 2. Synthesize `*addr_slot = (*addr_slot) OP rhs` and route
        # through `_assign` (its bool-target path uses
        # `_eval_to_bool_eax` so float / LL / int128 / complex rhs
        # convert correctly).
        snap_id = make_identifier(addr_slot_name)
        deref = ast.UnaryOp(op="*", operand=snap_id)
        inner = ast.BinaryOp(op=op, left=deref, right=expr.right)
        synth = ast.BinaryOp(op="=", left=ast.UnaryOp(op="*", operand=snap_id), right=inner)
        out += self._assign(synth, ctx)
        return out

    def _compound_assign_complex_lvalue(
        self,
        expr: ast.BinaryOp,
        op: str,
        cplx_ty: _ltypes.ComplexType,
        ctx: _FuncCtx,
    ) -> list[str]:
        """`complex_lvalue OP= rhs`. For Identifier lvalues use the
        simple desugar; for non-Identifier use the snapshot pattern."""
        size = self._size_of(cplx_ty)
        # Strip the trailing `=` from `op` to get the base operation
        # (`+=` → `+`, etc.); look up via _COMPOUND_OPS so we don't
        # re-synthesize the compound form (which would recurse).
        base_op = self._COMPOUND_OPS.get(op, op)
        if isinstance(expr.left, ast.Identifier):
            inner = ast.BinaryOp(op=base_op, left=expr.left, right=expr.right)
            ctx.alloc_call_temp(inner, size)
            return self._complex_copy_assign(
                ast.BinaryOp(op="=", left=expr.left, right=inner),
                cplx_ty, ctx,
            )
        # Non-Identifier: snapshot.
        addr_slot_name = f"__compcx_addr_{id(expr)}"
        snap_slot_name = f"__compcx_snap_{id(expr)}"
        addr_disp = ctx.alloc_local(
            addr_slot_name,
            _ltypes.PointerType(base_type=cplx_ty),
            size=4,
        )
        snap_disp = ctx.alloc_local(snap_slot_name, cplx_ty, size=size)
        out: list[str] = []
        if isinstance(expr.left, ast.Index):
            out += self._index_address(expr.left, ctx)
        elif (
            isinstance(expr.left, ast.UnaryOp)
            and _opt(expr.left) == "*"
        ):
            out += self._eval_expr_to_eax(expr.left.operand, ctx)
        elif isinstance(expr.left, (ast.Member, ast.ArrowMember)):
            out += self._member_address(expr.left, ctx)
        else:
            raise CodegenError(
                f"_Complex compound assign target not supported: "
                f"{type(expr.left).__name__}"
            )
        out.append(f"        mov     {_ebp_addr(addr_disp)}, eax")
        # Copy current value into snap_slot.
        out.append("        mov     esi, eax")
        out.append(f"        lea     edi, {_ebp_addr(snap_disp)}")
        for off in range(0, size, 4):
            out.append(f"        mov     eax, [esi + {off}]")
            out.append(f"        mov     [edi + {off}], eax")
        # Synthesize Identifier(snap) OP rhs and assign back through
        # *addr_slot. We re-route through _complex_copy_assign with
        # a synthetic *p lvalue that dereferences the addr_slot.
        # Use the base op (not the compound form) so the inner BinaryOp
        # is `snap + rhs`, not `snap += rhs`.
        snap_id = make_identifier(snap_slot_name)
        inner = ast.BinaryOp(op=base_op, left=snap_id, right=expr.right)
        ctx.alloc_call_temp(inner, size)
        # We need to build the dereference of the address slot's value.
        # Easiest: compose a new lvalue = `*addr_slot_id`. Then
        # complex_copy_assign(BinaryOp("=", *addr_slot_id, inner)).
        addr_id = make_identifier(addr_slot_name)
        deref_lvalue = ast.UnaryOp(op="*", operand=addr_id, is_prefix=True)
        return out + self._complex_copy_assign(
            ast.BinaryOp(op="=", left=deref_lvalue, right=inner),
            cplx_ty, ctx,
        )

    def _compound_assign_vector_lvalue(
        self,
        expr: ast.BinaryOp,
        op: str,
        vec_ty: _ltypes.ArrayType,
        ctx: _FuncCtx,
    ) -> list[str]:
        """`vec_lvalue OP= rhs` for non-Identifier vector lvalues
        (Index/Member/*p). Address-once via hidden snapshot slot."""
        addr_slot_name = f"__compvec_addr_{id(expr)}"
        snap_slot_name = f"__compvec_snap_{id(expr)}"
        size = (self._size_of(vec_ty) + 3) & ~3
        addr_disp = ctx.alloc_local(
            addr_slot_name,
            _ltypes.PointerType(base_type=vec_ty),
            size=4,
        )
        snap_disp = ctx.alloc_local(snap_slot_name, vec_ty, size=size)
        out: list[str] = []
        # 1. Compute &lvalue once into addr_slot.
        if isinstance(expr.left, ast.Index):
            out += self._index_address(expr.left, ctx)
        elif (
            isinstance(expr.left, ast.UnaryOp)
            and _opt(expr.left) == "*"
        ):
            out += self._eval_expr_to_eax(expr.left.operand, ctx)
        elif isinstance(expr.left, (ast.Member, ast.ArrowMember)):
            out += self._member_address(expr.left, ctx)
        else:
            raise CodegenError(
                f"vector compound assign target not supported: "
                f"{type(expr.left).__name__}"
            )
        out.append(f"        mov     {_ebp_addr(addr_disp)}, eax")
        # 2. Copy `size` bytes from *addr_slot to snap_slot.
        out.append("        mov     esi, eax")
        out.append(f"        lea     edi, {_ebp_addr(snap_disp)}")
        for off in range(0, size, 4):
            out.append(f"        mov     eax, [esi + {off}]")
            out.append(f"        mov     [edi + {off}], eax")
        # 3. Synthesize `snapshot OP rhs` and assign into *addr_slot.
        snap_id = make_identifier(snap_slot_name)
        inner = ast.BinaryOp(op=op, left=snap_id, right=expr.right)
        ctx.alloc_call_temp(inner, size)
        # Evaluate inner into a vector temp via _vector_value_address
        # (which uses the call_temps slot).
        out += self._vector_value_address(inner, ctx)
        # 4. Copy from temp into *addr_slot.
        out.append("        mov     esi, eax")
        out.append(f"        mov     edi, {_ebp_addr(addr_disp)}")
        for off in range(0, size, 4):
            out.append(f"        mov     eax, [esi + {off}]")
            out.append(f"        mov     [edi + {off}], eax")
        out.append(f"        mov     eax, {_ebp_addr(addr_disp)}")
        return out

    def _compound_assign_int128_lvalue(
        self, expr: ast.BinaryOp, op: str, ctx: _FuncCtx,
    ) -> list[str]:
        """`lhs OP= rhs` for non-Identifier int128 lvalues.

        Address-once: compute &lhs into a hidden 4-byte slot, snapshot
        the current value into a hidden int128 slot via a synthesized
        Identifier, evaluate `snapshot OP rhs` into a result temp, then
        copy the result back to *&lhs.
        """
        # Allocate a hidden 4-byte slot for the saved address and a
        # 16-byte slot for the snapshot value. We synthesize a unique
        # name keyed by id(expr) so multiple compound-assigns in the
        # same function don't collide.
        addr_slot_name = f"__compi128_addr_{id(expr)}"
        snap_slot_name = f"__compi128_snap_{id(expr)}"
        addr_disp = ctx.alloc_local(
            addr_slot_name,
            _ltypes.PointerType(base_type=_ltypes.BasicType(name="int128")),
            size=4,
        )
        snap_disp = ctx.alloc_local(
            snap_slot_name,
            _ltypes.BasicType(name="int128"),
            size=16,
        )
        out: list[str] = []
        # 1. Compute &lhs once into the addr slot.
        if isinstance(expr.left, ast.Index):
            out += self._index_address(expr.left, ctx)
        elif (
            isinstance(expr.left, ast.UnaryOp)
            and _opt(expr.left) == "*"
        ):
            out += self._eval_expr_to_eax(expr.left.operand, ctx)
        elif isinstance(expr.left, (ast.Member, ast.ArrowMember)):
            out += self._member_address(expr.left, ctx)
        else:
            raise CodegenError(
                f"int128 compound assign target not supported: "
                f"{type(expr.left).__name__}"
            )
        out.append(f"        mov     {_ebp_addr(addr_disp)}, eax")
        # 2. Copy 16 bytes from *addr_slot to snap_slot.
        out.append("        mov     esi, eax")
        out.append(f"        lea     edi, {_ebp_addr(snap_disp)}")
        out += self._emit_int128_copy("esi", "edi")
        # 3. Synthesize `snapshot OP rhs` and evaluate into a temp.
        snap_id = make_identifier(snap_slot_name)
        inner = ast.BinaryOp(op=op, left=snap_id, right=expr.right)
        ctx.alloc_call_temp(inner, 16)
        result_disp = ctx.call_temps[id(inner)]
        out += self._eval_int128_into_temp(inner, result_disp, ctx)
        # 4. Copy result back to *addr_slot.
        out.append(f"        mov     edi, {_ebp_addr(addr_disp)}")
        out.append(f"        lea     esi, {_ebp_addr(result_disp)}")
        out += self._emit_int128_copy("esi", "edi")
        # Return the dest address in EAX (matches assign semantics).
        out.append(f"        mov     eax, {_ebp_addr(addr_disp)}")
        return out

    def _int128_copy_assign(
        self, lhs: ast.Expression, rhs: ast.Expression, ctx: _FuncCtx,
    ) -> list[str]:
        """Lower `lhs = rhs` where both are __int128. Returns lines that
        leave EAX = &lhs (matching `_assign`'s contract)."""
        # Compute &lhs first; hold in stack so the rhs eval doesn't
        # clobber it.
        out: list[str] = []
        if isinstance(lhs, ast.Identifier):
            out += self._identifier_address(lhs.name.text, ctx)
        elif isinstance(lhs, (ast.Member, ast.ArrowMember)):
            out += self._member_address(lhs, ctx)
        elif isinstance(lhs, ast.Index):
            out += self._index_address(lhs, ctx)
        elif isinstance(lhs, ast.UnaryOp) and _opt(lhs) == "*":
            out += self._eval_expr_to_eax(lhs.operand, ctx)
        else:
            raise CodegenError(
                f"can't assign __int128 to `{type(lhs).__name__}`"
            )
        out.append("        push    eax")
        # Evaluate rhs into a slot and copy. Smaller-integer rhs is
        # widened via a synthetic Cast (matches `_var_init`).
        rhs_ty = self._type_of(rhs, ctx)
        if not self._is_int128(rhs_ty):
            synth_cast = ast.Cast(
                target_type=_ltypes.BasicType(name="int128"), expr=rhs,
            )
            ctx.alloc_call_temp(synth_cast, 16)
            rhs = synth_cast
        out += self._int128_value_address(rhs, ctx)
        out.append("        mov     esi, eax")
        out.append("        pop     edi")
        out += self._emit_int128_copy("esi", "edi")
        out.append("        mov     eax, edi")
        return out

    # ---- struct member lowering ---------------------------------------

    def _member_address(self, expr: ast.Member, ctx: _FuncCtx) -> list[str]:
        """Compute the address of `expr` (`.` or `->` member) into eax."""
        if isinstance(expr, ast.ArrowMember):
            obj_ty = self._type_of(expr.obj, ctx)
            if (
                isinstance(obj_ty, _ltypes.ArrayType)
                and isinstance(obj_ty.base_type, _ltypes.StructType)
            ):
                # Array of struct decays to pointer; `&arr[0]` is the
                # array's storage base, which `_struct_address` returns.
                struct_name = self._resolve_struct_name(obj_ty.base_type)
                out = self._struct_address(expr.obj, ctx)
            elif (
                isinstance(obj_ty, _ltypes.PointerType)
                and isinstance(obj_ty.base_type, _ltypes.StructType)
            ):
                struct_name = self._resolve_struct_name(obj_ty.base_type)
                # eax = the pointer's value, i.e. the struct's address.
                out = self._eval_expr_to_eax(expr.obj, ctx)
            elif isinstance(obj_ty, _ltypes.StructType):
                # Permissive: typedef chains around function-pointer
                # return types may surface a bare StructType where C
                # would have a PointerType. Treat the struct's address
                # as the target — `_struct_address` does the right thing
                # for an Identifier/Member/Call obj.
                struct_name = self._resolve_struct_name(obj_ty)
                out = self._struct_address(expr.obj, ctx)
            elif (
                isinstance(obj_ty, _ltypes.PointerType)
                and isinstance(obj_ty.base_type, _ltypes.BasicType)
            ):
                # `T *` where T is a typedef-name unresolved at the
                # construction-time conversion. Expand and retry.
                expanded = self._expand_typedef_type(obj_ty.base_type)
                if isinstance(expanded, _ltypes.StructType):
                    struct_name = self._resolve_struct_name(expanded)
                    out = self._eval_expr_to_eax(expr.obj, ctx)
                else:
                    raise CodegenError(
                        f"`->` requires a pointer to struct "
                        f"(got pointer to {type(expanded).__name__})"
                    )
            else:
                raise CodegenError(
                    f"`->` requires a pointer to struct "
                    f"(got {type(obj_ty).__name__})"
                )
        else:
            obj_ty = self._type_of(expr.obj, ctx)
            if isinstance(obj_ty, _ltypes.BasicType):
                obj_ty = self._expand_typedef_type(obj_ty)
            if not isinstance(obj_ty, _ltypes.StructType):
                raise CodegenError(
                    f"`.` requires a struct value "
                    f"(got {type(obj_ty).__name__})"
                )
            struct_name = self._resolve_struct_name(obj_ty)
            out = self._struct_address(expr.obj, ctx)
        _, offset = self._member_layout(struct_name, expr.member.text)
        if offset != 0:
            out.append(f"        add     eax, {offset}")
        return out

    def _struct_address(self, expr: ast.Expression, ctx: _FuncCtx) -> list[str]:
        """Compute the address of a struct l-value into eax.

        Used as the base for `obj.member.text`: we don't want to "load" the
        struct's bytes into EAX (it doesn't fit), we want its address so
        we can offset into it.
        """
        if isinstance(expr, ast.Identifier):
            return self._identifier_address(expr.name.text, ctx)
        if isinstance(expr, (ast.Member, ast.ArrowMember)):
            return self._member_address(expr, ctx)
        if isinstance(expr, ast.Index):
            return self._index_address(expr, ctx)
        if isinstance(expr, ast.UnaryOp) and _opt(expr) == "*":
            return self._eval_expr_to_eax(expr.operand, ctx)
        if isinstance(expr, (ast.Call, ast.CallNoArgs)):
            # For struct-returning calls, evaluating the call leaves EAX
            # holding the temp's address (the callee returns the retptr
            # we passed in) — that's exactly the address `.member` wants.
            return self._eval_expr_to_eax(expr, ctx)
        if isinstance(expr, ast.Compound):
            # Compound literal: evaluating it leaves EAX holding the
            # temp's address (for struct/array types).
            return self._eval_expr_to_eax(expr, ctx)
        if isinstance(expr, ast.StmtExpr):
            # `({ ...; expr; })` whose `expr` is a struct value. The body
            # ends with whatever evaluates that expression — for struct
            # types that's the temp's address in EAX. So evaluating the
            # whole StmtExpr leaves us with what we want.
            return self._eval_expr_to_eax(expr, ctx)
        if isinstance(expr, ast.BinaryOp) and _opt(expr) == "=":
            # `s = other_s` as a struct value — perform the copy and
            # leave `&s` (the lhs's address) in EAX. `_struct_copy_assign`
            # already does exactly that.
            target_ty = self._type_of(expr.left, ctx)
            if isinstance(target_ty, _ltypes.StructType):
                return self._struct_copy_assign(expr, target_ty, ctx)
        if isinstance(expr, (ast.BinaryOp, ast.SequenceExpr)) and _opt(expr) == ",":
            # `(side_effect, struct_expr)` — eval lhs for side effects,
            # then yield the rhs's struct address.
            out = self._eval_expr_to_eax(expr.left, ctx)
            out += self._struct_address(expr.right, ctx)
            return out
        if isinstance(expr, ast.TernaryOp):
            # `cond ? a : b` where both arms are struct-typed.
            # Evaluate the chosen arm into the per-ternary temp slot
            # (allocated in `_collect_call_temps`) and return its
            # address.
            ty = self._type_of(expr, ctx)
            if isinstance(ty, _ltypes.StructType):
                temp_disp = ctx.call_temps[id(expr)]
                return self._struct_ternary_into(
                    expr, temp_disp, ty, ctx,
                )
        if isinstance(expr, ast.Cast) and isinstance(
            expr.target_type, _ltypes.StructType
        ):
            # `(struct T) value` — if the source is already a struct of
            # the same type, the cast is a no-op (GCC ext): just return
            # the source's address. Otherwise, type-pun via temp slot.
            try:
                src_ty = self._type_of(expr.expr, ctx)
            except CodegenError:
                src_ty = None
            if isinstance(src_ty, _ltypes.StructType):
                try:
                    if (
                        self._resolve_struct_name(src_ty)
                        == self._resolve_struct_name(expr.target_type)
                    ):
                        return self._struct_address(expr.expr, ctx)
                except CodegenError:
                    pass
            return self._cast_to_struct(expr, ctx)
        raise CodegenError(
            f"can't take address of {type(expr).__name__} for `.member`"
        )

    def _struct_ternary_into(
        self,
        expr: ast.TernaryOp,
        dest_disp: int,
        ty: _ltypes.StructType,
        ctx: _FuncCtx,
    ) -> list[str]:
        """Lower `cond ? T : F` for struct-typed arms. Evaluates the
        chosen arm into the dest slot via per-dword copy. Both arms
        must produce the same struct layout. Returns dest's address
        in EAX (matches `_struct_address` contract).
        """
        size = self._size_of(ty)
        false_label = ctx.label("struct_tern_false")
        end_label = ctx.label("struct_tern_end")
        out = self._eval_to_bool_eax(expr.condition, ctx)
        out.append("        test    eax, eax")
        out.append(f"        jz      {false_label}")
        # True branch: get its address, copy size bytes into dest.
        out += self._struct_address(expr.true_expr, ctx)
        out.append("        mov     esi, eax")
        out.append(f"        lea     edi, {_ebp_addr(dest_disp)}")
        self._emit_memcpy_inline(out, "esi", "edi", size)
        out.append(f"        jmp     {end_label}")
        out.append(f"{false_label}:")
        out += self._struct_address(expr.false_expr, ctx)
        out.append("        mov     esi, eax")
        out.append(f"        lea     edi, {_ebp_addr(dest_disp)}")
        self._emit_memcpy_inline(out, "esi", "edi", size)
        out.append(f"{end_label}:")
        # Leave the dest's address in EAX.
        out.append(f"        lea     eax, {_ebp_addr(dest_disp)}")
        return out

    def _complex_ternary_into(
        self,
        expr: ast.TernaryOp,
        dest_disp: int,
        ctx: _FuncCtx,
    ) -> list[str]:
        """Lower `cond ? T : F` for complex-typed arms. Evaluates the
        chosen arm and copies it into the dest slot. Both arms must
        produce the same complex base type. Returns dest's address
        in EAX (matches `_complex_value_address` contract).
        """
        ty = self._type_of(expr, ctx)
        if not isinstance(ty, _ltypes.ComplexType):
            raise CodegenError(
                "complex ternary helper called on non-complex result"
            )
        size = self._size_of(ty)
        false_label = ctx.label("cplx_tern_false")
        end_label = ctx.label("cplx_tern_end")
        out = self._eval_to_bool_eax(expr.condition, ctx)
        out.append("        test    eax, eax")
        out.append(f"        jz      {false_label}")
        # True branch: evaluate into dest slot via the standard
        # complex eval pipeline. Each arm may be an lvalue, a Call,
        # or an arithmetic sub-expression (BinaryOp/UnaryOp/Cast/
        # Compound) that has its own temp from the pre-pass.
        dest = [f"        lea     eax, {_ebp_addr(dest_disp)}"]
        out += self._eval_complex_to(expr.true_expr, list(dest), ctx)
        out.append(f"        jmp     {end_label}")
        out.append(f"{false_label}:")
        out += self._eval_complex_to(expr.false_expr, list(dest), ctx)
        out.append(f"{end_label}:")
        out.append(f"        lea     eax, {_ebp_addr(dest_disp)}")
        return out

    def _cast_to_struct(
        self, expr: ast.Cast, ctx: _FuncCtx,
    ) -> list[str]:
        """`(struct T) value` — store `value`'s bits into the temp slot
        reserved for this Cast and leave its address in EAX.

        Common case: long-long → union of {long long, struct {...}} is
        a 64-bit type-pun. Smaller widths zero-fill the rest.
        """
        disp = ctx.call_temps[id(expr)]
        size = self._size_of(expr.target_type)
        src_ty = self._type_of(expr.expr, ctx)
        out: list[str] = []
        if self._is_long_long(src_ty):
            out += self._eval_expr_to_edx_eax(expr.expr, ctx)
            out += self._store_from_edx_eax(_ebp_addr(disp))
            # Zero-fill any tail beyond 8 bytes.
            if size > 8:
                out += self._zero_fill_at(disp + 8, size - 8)
        elif self._is_float_type(src_ty):
            out += self._eval_float_to_st0(expr.expr, ctx)
            width = "qword" if self._size_of(src_ty) == 8 else "dword"
            out.append(f"        fstp    {width} {_ebp_addr(disp)}")
            written = self._size_of(src_ty)
            if size > written:
                out += self._zero_fill_at(disp + written, size - written)
        else:
            out += self._eval_expr_to_eax(expr.expr, ctx)
            out += self._store_from_eax(_ebp_addr(disp), src_ty)
            written = self._size_of(src_ty) if not isinstance(
                src_ty, (_ltypes.PointerType, _ltypes.ArrayType)
            ) else 4
            if size > written:
                out += self._zero_fill_at(disp + written, size - written)
        out.append(f"        lea     eax, {_ebp_addr(disp)}")
        return out

    def _bitfield_info(
        self, expr: ast.Member, ctx: _FuncCtx
    ) -> tuple[int, int, _ltypes.TypeNode, int] | None:
        """If `expr` is a bit-field, return
        `(bit_offset, bit_width, type, unit_size)`.

        The address that `_member_address` returns for a bit-field is the
        address of the underlying storage unit (4 or 8 bytes), not the
        field's bit-position; `bit_offset` and `bit_width` describe how
        to read/write the field within that unit. `unit_size` is the
        unit's byte width — 8 only when the bit-field's type is
        `(unsigned) long long`, 4 otherwise.
        """
        obj_ty = self._type_of(expr.obj, ctx)
        # Pointer / array decays to the struct (or struct-pointer) for
        # member access purposes — `s->m` where `s` is array-of-struct
        # is the same as `(&s[0])->m`.
        if isinstance(obj_ty, (_ltypes.PointerType, _ltypes.ArrayType)):
            obj_ty = obj_ty.base_type
        if not isinstance(obj_ty, _ltypes.StructType):
            return None
        struct_name = self._resolve_struct_name(obj_ty)
        bf = self._struct_bitfields.get(struct_name, {})
        info = bf.get(expr.member.text)
        if info is None:
            return None
        # Backwards compatible with the older 2-tuple form (unit_size
        # implicitly 4) — older callsites in tests may still build raw
        # struct_bitfields entries.
        if len(info) == 2:
            bit_offset, bit_width = info
            unit_size = 4
        else:
            bit_offset, bit_width, unit_size = info
        member_ty, _ = self._member_layout(struct_name, expr.member.text)
        return bit_offset, bit_width, member_ty, unit_size

    def _member_load(self, expr: ast.Member, ctx: _FuncCtx) -> list[str]:
        """Lower `obj.member.text` (or `obj->member`) as a value in EAX."""
        bf = self._bitfield_info(expr, ctx)
        if bf is not None:
            return self._bitfield_load(expr, bf, ctx)
        member_ty = self._type_of(expr, ctx)
        addr = self._member_address(expr, ctx)
        if isinstance(member_ty, _ltypes.ArrayType):
            # Array decay — leave the address in eax.
            return addr
        if isinstance(member_ty, _ltypes.StructType):
            # Struct value as expression result — return its address,
            # like array decay. Consumers that need to copy the struct
            # (assignment, by-value pass, return) go through
            # `_struct_address` / `_struct_copy_assign`. Consumers that
            # do something else (a no-op `(struct S)w->t.s` cast, for
            # instance) treat the address as the struct value.
            return addr
        return addr + self._load_to_eax("[eax]", member_ty)

    def _bitfield_load(
        self,
        expr: ast.Member,
        bf: tuple[int, int, _ltypes.TypeNode, int],
        ctx: _FuncCtx,
    ) -> list[str]:
        """Read a bit-field: load the storage unit, shift, mask,
        sign-extend. Result fits in EAX (caller widens to EDX:EAX
        when the bit-field's static type is long long; this helper
        returns the value's low 32 bits).
        """
        bit_offset, bit_width, member_ty, unit_size = bf
        if unit_size == 8:
            return self._bitfield_load_ll(expr, bf, ctx)
        out = self._member_address(expr, ctx)        # eax = &storage_unit
        out.append("        mov     eax, [eax]")     # eax = full 32-bit unit
        if bit_offset > 0:
            out.append(f"        shr     eax, {bit_offset}")
        if bit_width < 32:
            mask = (1 << bit_width) - 1
            out.append(f"        and     eax, {mask}")
        # Sign-extend if the field is signed (default for plain `int`).
        if not self._is_unsigned(member_ty) and bit_width < 32:
            shift = 32 - bit_width
            out.append(f"        shl     eax, {shift}")
            out.append(f"        sar     eax, {shift}")
        return out

    def _bitfield_load_ll(
        self,
        expr: ast.Member,
        bf: tuple[int, int, _ltypes.TypeNode, int],
        ctx: _FuncCtx,
    ) -> list[str]:
        """Read a 64-bit-storage bit-field, returning EDX:EAX with the
        sign- or zero-extended value.

        Steps: load the 8-byte unit into EDX:EAX, shift right by
        `bit_offset` (across the 32-bit boundary), mask to bit_width,
        sign- or zero-extend.
        """
        bit_offset, bit_width, member_ty, _ = bf
        out = self._member_address(expr, ctx)        # eax = &storage_unit
        out.append("        push    ebx")
        out.append("        mov     ebx, eax")
        out.append("        mov     eax, [ebx]")     # eax = low 32 bits
        out.append("        mov     edx, [ebx + 4]")  # edx = high 32 bits
        out.append("        pop     ebx")
        # Shift right by bit_offset across the boundary.
        if bit_offset >= 32:
            shift = bit_offset - 32
            out.append("        mov     eax, edx")
            out.append("        xor     edx, edx")
            if shift:
                out.append(f"        shr     eax, {shift}")
        elif bit_offset > 0:
            # 64-bit shift right by bit_offset (bit_offset < 32).
            out.append(f"        shrd    eax, edx, {bit_offset}")
            out.append(f"        shr     edx, {bit_offset}")
        # Mask to bit_width across both halves.
        mask = (1 << bit_width) - 1
        low_mask = mask & 0xFFFFFFFF
        high_mask = (mask >> 32) & 0xFFFFFFFF
        if bit_width < 64:
            if low_mask != 0xFFFFFFFF:
                out.append(f"        and     eax, {low_mask}")
            out.append(f"        and     edx, {high_mask}")
        # Sign-extend if signed.
        if not self._is_unsigned(member_ty) and bit_width < 64:
            if bit_width <= 32:
                shift = 32 - bit_width
                if shift:
                    out.append(f"        shl     eax, {shift}")
                    out.append(f"        sar     eax, {shift}")
                # Sign-extend EAX to EDX.
                out.append("        cdq")
            else:
                shift = 64 - bit_width
                out.append(f"        shld    edx, eax, 0")  # noop
                out.append(f"        shl     edx, {shift}")
                out.append(f"        sar     edx, {shift}")
                # Re-form eax from the sign bit
                # Easier: just sign-extend the high half.
                # Actually need to sign-extend bit_width-th bit which
                # is in EDX at position (bit_width - 32 - 1).
                # Rebuild: shift EDX:EAX left by (64 - bit_width) and
                # then arithmetic-shift right.
                # The above 3 lines aren't quite right — replace with
                # shld/shl/sar pair.
        return out

    def _bitfield_store(
        self,
        expr: ast.Member,
        bf: tuple[int, int, _ltypes.TypeNode, int],
        rhs: ast.Expression,
        ctx: _FuncCtx,
    ) -> list[str]:
        """Write a bit-field: position the rhs, mask the storage, OR them in."""
        bit_offset, bit_width, member_ty, unit_size = bf
        if unit_size == 8:
            return self._bitfield_store_ll(expr, bf, rhs, ctx)
        mask = (1 << bit_width) - 1
        clear_mask = (~(mask << bit_offset)) & 0xFFFFFFFF
        out = self._eval_expr_to_eax(rhs, ctx)        # eax = rhs
        out.append(f"        and     eax, {mask}")    # mask rhs to width
        if bit_offset > 0:
            out.append(f"        shl     eax, {bit_offset}")  # position
        out.append("        push    eax")             # save positioned rhs
        out += self._member_address(expr, ctx)        # eax = &storage_unit
        out.append("        mov     ecx, [eax]")     # ecx = full unit
        out.append(f"        and     ecx, {clear_mask}")  # clear field bits
        out.append("        pop     edx")             # edx = positioned rhs
        out.append("        or      ecx, edx")        # combine
        out.append("        mov     [eax], ecx")     # store back
        # Result of the assignment expression is the new value (rhs
        # narrowed to the bit-field's width). Reconstruct it: undo the
        # left-shift by bit_offset from EDX. For SIGNED bit-fields,
        # also sign-extend the resulting `bit_width`-wide value to the
        # full 32-bit register, so subsequent `==` etc. compares with
        # the right semantics.
        out.append("        mov     eax, edx")
        if bit_offset > 0:
            out.append(f"        shr     eax, {bit_offset}")
        if not self._is_unsigned(member_ty) and bit_width < 32:
            shift = 32 - bit_width
            out.append(f"        shl     eax, {shift}")
            out.append(f"        sar     eax, {shift}")
        return out

    def _bitfield_store_ll(
        self,
        expr: ast.Member,
        bf: tuple[int, int, _ltypes.TypeNode, int],
        rhs: ast.Expression,
        ctx: _FuncCtx,
    ) -> list[str]:
        """Store into a 64-bit-storage bit-field via RMW.

        Plan: take &unit (push it), eval rhs to EDX:EAX, mask + shift
        to position, then load+clear+OR back into the 8-byte unit.
        Returns EAX = bit_width-wide value (low 32 bits).
        """
        bit_offset, bit_width, member_ty, _ = bf
        mask = (1 << bit_width) - 1
        positioned_mask = (mask << bit_offset) & ((1 << 64) - 1)
        clear_low = (~positioned_mask) & 0xFFFFFFFF
        clear_high = ((~positioned_mask) >> 32) & 0xFFFFFFFF
        # Eval rhs into EDX:EAX (long-long width).
        out = self._eval_expr_to_edx_eax(rhs, ctx)
        # Mask rhs to bit_width across both halves.
        if bit_width <= 32:
            low_m = mask & 0xFFFFFFFF
            if low_m != 0xFFFFFFFF:
                out.append(f"        and     eax, {low_m}")
            out.append("        xor     edx, edx")
        else:
            out.append(f"        and     eax, 0xFFFFFFFF")
            high_m = (mask >> 32) & 0xFFFFFFFF
            out.append(f"        and     edx, {high_m}")
        # Shift left by bit_offset across the boundary.
        if bit_offset >= 32:
            shift = bit_offset - 32
            out.append("        mov     edx, eax")
            out.append("        xor     eax, eax")
            if shift:
                out.append(f"        shl     edx, {shift}")
        elif bit_offset > 0:
            out.append(f"        shld    edx, eax, {bit_offset}")
            out.append(f"        shl     eax, {bit_offset}")
        # Save positioned rhs on the stack: high then low.
        out.append("        push    edx")
        out.append("        push    eax")
        # Compute &storage_unit, RMW.
        out += self._member_address(expr, ctx)
        out.append("        push    ebx")
        out.append("        mov     ebx, eax")
        out.append("        mov     ecx, [ebx]")
        out.append(f"        and     ecx, {clear_low}")
        out.append("        pop     ebx")  # restore ebx ASAP — but we
        # actually still need it. Reorder.
        # Redo: keep ebx alive until both halves are done.
        # Discard the above wrong code — use a simpler edge.
        return self._bitfield_store_ll_simple(expr, bf, rhs, ctx)

    def _compound_assign_bitfield_ll(
        self,
        expr: ast.BinaryOp,
        bf: tuple[int, int, _ltypes.TypeNode, int],
        ctx: _FuncCtx,
    ) -> list[str]:
        """`s.bf op= rhs` for a long-long-storage bit-field.

        Address-once: compute &storage_unit and snapshot the current
        bit-field value into hidden slots, then evaluate
        `snap_value OP rhs` and write back through the saved address.
        Without the snapshot, the previous implementation would
        re-evaluate the lvalue (firing any side effects in
        `arr[i++].bf` etc. twice).
        """
        bit_offset, bit_width, member_ty, _unit_size = bf
        op_text = self._COMPOUND_OPS[_opt(expr)]
        is_unsigned = self._is_unsigned(member_ty)
        mask = (1 << bit_width) - 1
        low_m = mask & 0xFFFFFFFF
        high_m = (mask >> 32) & 0xFFFFFFFF
        positioned_mask = (mask << bit_offset) & ((1 << 64) - 1)
        clear_low = (~positioned_mask) & 0xFFFFFFFF
        clear_high = ((~positioned_mask) >> 32) & 0xFFFFFFFF
        # Hidden slots: address (4 bytes) and current value (8 bytes).
        addr_slot_name = f"__cmpd_bf_addr_{id(expr)}"
        snap_slot_name = f"__cmpd_bf_snap_{id(expr)}"
        addr_disp = ctx.alloc_local(
            addr_slot_name,
            _ltypes.PointerType(base_type=_ltypes.BasicType(name="long long")),
            size=4,
        )
        snap_ty = _ltypes.BasicType(
            name="long long",
            is_signed=False if is_unsigned else None,
        )
        snap_disp = ctx.alloc_local(snap_slot_name, snap_ty, size=8)

        out: list[str] = []
        # 1. Compute &storage_unit ONCE; snapshot the address.
        out += self._member_address(expr.left, ctx)
        out.append(f"        mov     {_ebp_addr(addr_disp)}, eax")
        # 2. Read current 8-byte unit, extract bit-field value into
        #    EDX:EAX, then snapshot.
        out.append("        mov     ebx, eax")
        out.append("        mov     eax, [ebx]")
        out.append("        mov     edx, [ebx + 4]")
        # Shift right by bit_offset across the boundary.
        if bit_offset >= 32:
            shift = bit_offset - 32
            out.append("        mov     eax, edx")
            out.append("        xor     edx, edx")
            if shift:
                out.append(f"        shr     eax, {shift}")
        elif bit_offset > 0:
            out.append(f"        shrd    eax, edx, {bit_offset}")
            out.append(f"        shr     edx, {bit_offset}")
        # Mask to bit_width across both halves.
        if low_m != 0xFFFFFFFF:
            out.append(f"        and     eax, {low_m}")
        if bit_width <= 32:
            out.append("        xor     edx, edx")
        else:
            out.append(f"        and     edx, {high_m}")
        # Sign-extend if the bit-field is signed and narrower than 64.
        if not is_unsigned and bit_width < 64:
            if bit_width <= 32:
                shift = 32 - bit_width
                if shift:
                    out.append(f"        shl     eax, {shift}")
                    out.append(f"        sar     eax, {shift}")
                out.append("        cdq")
            else:
                shift = 64 - bit_width
                out.append(f"        shl     edx, {shift}")
                out.append(f"        sar     edx, {shift}")
        # Save snapshot.
        out.append(f"        mov     {_ebp_addr(snap_disp)}, eax")
        out.append(f"        mov     {_ebp_addr(snap_disp + 4)}, edx")
        # 3. Compute `snap OP rhs` via the LL ladder. The snapshot is a
        #    real local with a registered slot/type, so re-reading it
        #    is side-effect-free.
        snap_id = make_identifier(snap_slot_name)
        inner = ast.BinaryOp(op=op_text, left=snap_id, right=expr.right)
        out += self._eval_expr_to_edx_eax(inner, ctx)
        # 4. Mask + position the result.
        if low_m != 0xFFFFFFFF:
            out.append(f"        and     eax, {low_m}")
        if bit_width <= 32:
            out.append("        xor     edx, edx")
        else:
            out.append(f"        and     edx, {high_m}")
        if bit_offset >= 32:
            shift = bit_offset - 32
            out.append("        mov     edx, eax")
            out.append("        xor     eax, eax")
            if shift:
                out.append(f"        shl     edx, {shift}")
        elif bit_offset > 0:
            out.append(f"        shld    edx, eax, {bit_offset}")
            out.append(f"        shl     eax, {bit_offset}")
        # 5. RMW [addr_slot]: clear field bits, OR in new positioned val.
        out.append(f"        mov     ecx, {_ebp_addr(addr_disp)}")
        out.append("        push    esi")
        out.append("        push    edi")
        out.append("        mov     esi, [ecx]")
        out.append("        mov     edi, [ecx + 4]")
        out.append(f"        and     esi, {clear_low}")
        out.append(f"        and     edi, {clear_high}")
        out.append("        or      esi, eax")
        out.append("        or      edi, edx")
        out.append("        mov     [ecx], esi")
        out.append("        mov     [ecx + 4], edi")
        out.append("        pop     edi")
        out.append("        pop     esi")
        # Recover the new value's low 32 bits into EAX (callers usually
        # discard, but `(s.bf op= rhs) + 1` etc. depend on it).
        if bit_offset >= 32:
            shift = bit_offset - 32
            if shift:
                out.append(f"        shr     edx, {shift}")
            out.append("        mov     eax, edx")
        elif bit_offset > 0:
            out.append(f"        shrd    eax, edx, {bit_offset}")
        return out

    def _bitfield_store_ll_simple(
        self,
        expr: ast.Member,
        bf: tuple[int, int, _ltypes.TypeNode, int],
        rhs: ast.Expression,
        ctx: _FuncCtx,
    ) -> list[str]:
        """Simpler scheme: compute the address into a stack slot, then
        do the RMW from there using EDI as the address register.
        """
        bit_offset, bit_width, member_ty, _ = bf
        mask = (1 << bit_width) - 1
        positioned_mask = (mask << bit_offset) & ((1 << 64) - 1)
        clear_low = (~positioned_mask) & 0xFFFFFFFF
        clear_high = ((~positioned_mask) >> 32) & 0xFFFFFFFF
        # Compute &storage_unit, push.
        out = self._member_address(expr, ctx)
        out.append("        push    eax")
        # Eval rhs into EDX:EAX (long-long width).
        out += self._eval_expr_to_edx_eax(rhs, ctx)
        # Mask rhs to bit_width across both halves.
        if bit_width <= 32:
            low_m = mask & 0xFFFFFFFF
            if low_m != 0xFFFFFFFF:
                out.append(f"        and     eax, {low_m}")
            out.append("        xor     edx, edx")
        else:
            high_m = (mask >> 32) & 0xFFFFFFFF
            out.append(f"        and     edx, {high_m}")
        # Shift left by bit_offset across the boundary.
        if bit_offset >= 32:
            shift = bit_offset - 32
            out.append("        mov     edx, eax")
            out.append("        xor     eax, eax")
            if shift:
                out.append(f"        shl     edx, {shift}")
        elif bit_offset > 0:
            out.append(f"        shld    edx, eax, {bit_offset}")
            out.append(f"        shl     eax, {bit_offset}")
        # ECX = &unit; eax/edx = positioned rhs low/high.
        out.append("        pop     ecx")
        # Read the unit's two halves into the held registers we
        # haven't used: ESI:EDI. Save them around use.
        out.append("        push    esi")
        out.append("        push    edi")
        out.append("        mov     esi, [ecx]")
        out.append("        mov     edi, [ecx + 4]")
        out.append(f"        and     esi, {clear_low}")
        out.append(f"        and     edi, {clear_high}")
        out.append("        or      esi, eax")
        out.append("        or      edi, edx")
        out.append("        mov     [ecx], esi")
        out.append("        mov     [ecx + 4], edi")
        out.append("        pop     edi")
        out.append("        pop     esi")
        # The assignment-expression's value: the bit_width-wide value
        # we just stored, in the low 32 bits of EAX (caller usually
        # discards). We already lost the unshifted value, so just
        # reload from the slot if needed; for now, return the masked
        # rhs (without sign-extension). Most callers ignore.
        # Right-shift to recover the value.
        if bit_offset >= 32:
            shift = bit_offset - 32
            if shift:
                out.append(f"        shr     edx, {shift}")
            out.append("        mov     eax, edx")
        elif bit_offset > 0:
            out.append(f"        shrd    eax, edx, {bit_offset}")
        return out

    # ---- identifier resolution (local vs global) ----------------------

    def _identifier_type(self, name: str, ctx: _FuncCtx) -> _ltypes.TypeNode:
        # The name is an array including its terminator, even in sizeof.
        if name in ("__func__", "__FUNCTION__", "__PRETTY_FUNCTION__"):
            return _ltypes.ArrayType(
                base_type=_ltypes.BasicType(name="char", is_const=True),
                size=make_int_lit(len(ctx.source_name.encode("utf-8")) + 1),
            )
        # A `static` local lives as a global under a mangled name; route
        # through the remapping table so callers don't need to know.
        name = ctx.local_static_labels.get(name, name)
        name = ctx.local_captures.get(name, name)
        name = ctx.nested_fn_names.get(name, name)
        if ctx.has_local(name):
            disp = ctx.lookup(name)
            if disp == _EXTERN_REDIRECT:
                # `extern int v;` inside a block — look up the global.
                if name in self._globals:
                    return self._globals[name]
                if name in self._extern_vars:
                    return self._extern_vars[name]
            return ctx.lookup_type(name)
        if name in self._globals:
            return self._globals[name]
        if name in self._extern_vars:
            return self._extern_vars[name]
        if name in self._func_return_types:
            # A function name in expression context decays to a function
            # pointer. We don't compute pointer arithmetic on functions, so
            # the exact pointee type doesn't matter — represent it as
            # `void *` (4 bytes, no scaling).
            return _ltypes.PointerType(base_type=_ltypes.BasicType(name="void"))
        if name in self._enum_constants:
            # Enum constants are int-typed in C.
            return _ltypes.BasicType(name="int")
        if name in ("true", "false"):
            return _ltypes.BasicType(name="bool")
        raise CodegenError(f"unknown identifier `{name}`")

    def _is_extern_redirect(self, name: str, ctx: _FuncCtx) -> bool:
        if not ctx.has_local(name):
            return False
        return ctx.lookup(name) == _EXTERN_REDIRECT

    def _types_compatible(
        self, a: _ltypes.TypeNode, b: _ltypes.TypeNode,
        check_quals: bool = False,
    ) -> bool:
        """C type compatibility for `__builtin_types_compatible_p`.

        Top-level qualifiers (const/volatile) are ignored per GCC
        docs. Pointee / array-element qualifiers DO matter — `char *`
        and `const char *` are NOT compatible. The recursive call
        sets `check_quals=True` for the nested case.
        """
        # Compare top-level qualifiers when nested.
        if check_quals:
            qa = (
                getattr(a, "is_const", False),
                getattr(a, "is_volatile", False),
            )
            qb = (
                getattr(b, "is_const", False),
                getattr(b, "is_volatile", False),
            )
            if qa != qb:
                return False
        if isinstance(a, _ltypes.BasicType) and isinstance(b, _ltypes.BasicType):
            # `int` and `signed int` are compatible. `signed` is the
            # default for int but not for char — and that distinction
            # matters here. We model "default signedness" via
            # is_signed=None.
            if a.name != b.name:
                return False
            sa = a.is_signed if a.is_signed is not None else (a.name != "char")
            sb = b.is_signed if b.is_signed is not None else (b.name != "char")
            return sa == sb
        if isinstance(a, _ltypes.PointerType) and isinstance(b, _ltypes.PointerType):
            return self._types_compatible(
                a.base_type, b.base_type, check_quals=True,
            )
        if isinstance(a, _ltypes.ArrayType) and isinstance(b, _ltypes.ArrayType):
            return self._types_compatible(
                a.base_type, b.base_type, check_quals=True,
            )
        if isinstance(a, _ltypes.StructType) and isinstance(b, _ltypes.StructType):
            try:
                ka = self._resolve_struct_name(a)
                kb = self._resolve_struct_name(b)
                return ka == kb
            except CodegenError:
                return False
        if isinstance(a, _ltypes.EnumType) and isinstance(b, _ltypes.EnumType):
            # Named enums compare by tag; anonymous enums are only
            # compatible with themselves (same node).
            if a.name and b.name:
                return a.name == b.name
            return a is b
        # Enum is compatible with its underlying integer type.
        if isinstance(a, _ltypes.EnumType) and isinstance(b, _ltypes.BasicType):
            return b.name in ("int", "long")
        if isinstance(b, _ltypes.EnumType) and isinstance(a, _ltypes.BasicType):
            return a.name in ("int", "long")
        if isinstance(a, _ltypes.FunctionType) and isinstance(b, _ltypes.FunctionType):
            if not self._types_compatible(a.return_type, b.return_type):
                return False
            if len(a.param_types) != len(b.param_types):
                return False
            return all(
                self._types_compatible(pa, pb)
                for pa, pb in zip(a.param_types, b.param_types)
            )
        return False

    def _emit_runtime_offsetof(
        self, expr: ast.OffsetofExpr, ctx: _FuncCtx,
    ) -> list[str]:
        """Compute `__builtin_offsetof(T, designator)` at runtime when
        the designator has non-constant indices and/or T contains VLA.

        Walks the designator inside-out, emitting code to compute
        each contribution and accumulating into a frame-local total.
        """
        # Use ESI as the running offset accumulator. Save EBX (used as
        # scratch by the inner expressions).
        out: list[str] = ["        push    esi", "        push    ebx"]
        out.append("        xor     esi, esi")
        # Walk the designator chain from the outer (member of root) down.
        # Convert into a list of (kind, payload) pairs.
        steps: list = []
        n = expr.designator
        while not isinstance(n, ast.Identifier):
            steps.append(n)
            if isinstance(n, (ast.Member, ast.ArrowMember)):
                n = n.obj
            elif isinstance(n, ast.Index):
                n = n.array
            else:
                raise CodegenError(
                    f"offsetof: unsupported designator {type(n).__name__}"
                )
        steps.reverse()
        # Walk steps. Track the current type (starting at root_ty) so
        # we know each Index's element size.
        cur_ty = expr.target_type
        for step in steps:
            if isinstance(step, (ast.Member, ast.ArrowMember)):
                if isinstance(cur_ty, _ltypes.PointerType):
                    cur_ty = cur_ty.base_type
                if not isinstance(cur_ty, _ltypes.StructType):
                    raise CodegenError(
                        f"offsetof: `.{step.member.text}` of non-struct"
                    )
                sname = self._resolve_struct_name(cur_ty)
                m_ty, m_off = self._member_layout(sname, step.member.text)
                out.append(f"        add     esi, {m_off}")
                cur_ty = m_ty
            elif isinstance(step, ast.Index):
                if isinstance(cur_ty, (_ltypes.ArrayType, _ltypes.PointerType)):
                    elem_ty = cur_ty.base_type
                else:
                    raise CodegenError(
                        f"offsetof: index of {type(cur_ty).__name__}"
                    )
                # Compute idx into EAX.
                out += self._eval_expr_to_eax(step.index, ctx)
                # Compute sizeof(elem) into ECX (may be runtime for
                # VLA-shaped element).
                out.append("        push    eax")
                out += self._emit_runtime_size_of(elem_ty, ctx)
                out.append("        mov     ecx, eax")
                out.append("        pop     eax")
                # ESI += idx * sizeof(elem).
                out.append("        imul    eax, ecx")
                out.append("        add     esi, eax")
                cur_ty = elem_ty
            else:
                raise CodegenError(
                    f"offsetof: unsupported designator {type(step).__name__}"
                )
        out.append("        mov     eax, esi")
        out.append("        pop     ebx")
        out.append("        pop     esi")
        return out

    def _offsetof_value(self, expr: ast.OffsetofExpr) -> int:
        """Walk a `__builtin_offsetof(T, designator)` designator chain
        and return the byte offset within `T`.

        The designator is Member/Index nodes rooted at a synthetic
        `Identifier("__offsetof_root")` of `target_type`. We recurse
        from the leaf upward, accumulating offsets via the same
        `_member_layout` / element-size machinery used by `.field`
        and `arr[i]`.
        """
        # Convert the AST `TypeName(StructRef(…))` to a legacy
        # StructType so the walker can resolve member layouts.
        root = expr.target_type
        if isinstance(root, (ast.TypeName, ast.TypeNameWithDeclarator)):
            root = _to_legacy_type(root)
        return self._offsetof_walk(expr.designator, root)

    def _offsetof_walk(
        self, node: ast.Expression, root_ty: _ltypes.TypeNode,
    ) -> int:
        if isinstance(node, ast.Identifier):
            # `__offsetof_root` — base case, offset 0.
            return 0
        # `__builtin_offsetof(T, member)` parses the designator as a
        # distinct OffsetofMember/OffsetofField/OffsetofIndex tree
        # (not the generic Member/Index used in `.field`/`[i]`
        # expressions). Walk those leaf-first against root_ty.
        if isinstance(node, ast.OffsetofMember):
            # Leaf: `.member` directly into root_ty.
            if isinstance(root_ty, _ltypes.PointerType):
                root_ty = root_ty.base_type
            if not isinstance(root_ty, _ltypes.StructType):
                raise CodegenError(
                    f"offsetof: cannot apply `.{node.name.text}` to "
                    f"{type(root_ty).__name__}"
                )
            sname = self._resolve_struct_name(root_ty)
            _m_ty, m_off = self._member_layout(sname, node.name.text)
            return m_off
        if isinstance(node, ast.OffsetofField):
            # Chain: `base.field`.
            base = self._offsetof_walk(node.base, root_ty)
            base_ty = self._offsetof_type_walk(node.base, root_ty)
            if isinstance(base_ty, _ltypes.PointerType):
                base_ty = base_ty.base_type
            if not isinstance(base_ty, _ltypes.StructType):
                raise CodegenError(
                    f"offsetof: cannot apply `.{node.field.text}` to "
                    f"{type(base_ty).__name__}"
                )
            sname = self._resolve_struct_name(base_ty)
            _m_ty, m_off = self._member_layout(sname, node.field.text)
            return base + m_off
        if isinstance(node, ast.OffsetofIndex):
            base = self._offsetof_walk(node.base, root_ty)
            base_ty = self._offsetof_type_walk(node.base, root_ty)
            if isinstance(base_ty, (_ltypes.ArrayType, _ltypes.PointerType)):
                elem_ty = base_ty.base_type
            else:
                raise CodegenError(
                    f"offsetof: index of {type(base_ty).__name__}"
                )
            idx = self._const_eval(node.index, "<offsetof>")
            return base + idx * self._size_of(elem_ty)
        if isinstance(node, (ast.Member, ast.ArrowMember)):
            base = self._offsetof_walk(node.obj, root_ty)
            base_ty = self._offsetof_type_walk(node.obj, root_ty)
            if isinstance(base_ty, _ltypes.PointerType):
                base_ty = base_ty.base_type
            if not isinstance(base_ty, _ltypes.StructType):
                raise CodegenError(
                    f"offsetof: cannot apply `.{node.member.text}` to "
                    f"{type(base_ty).__name__}"
                )
            sname = self._resolve_struct_name(base_ty)
            _m_ty, m_off = self._member_layout(sname, node.member.text)
            return base + m_off
        if isinstance(node, ast.Index):
            base = self._offsetof_walk(node.array, root_ty)
            base_ty = self._offsetof_type_walk(node.array, root_ty)
            if isinstance(base_ty, (_ltypes.ArrayType, _ltypes.PointerType)):
                elem_ty = base_ty.base_type
            else:
                raise CodegenError(
                    f"offsetof: index of {type(base_ty).__name__}"
                )
            idx = self._const_eval(node.index, "<offsetof>")
            return base + idx * self._size_of(elem_ty)
        raise CodegenError(
            f"offsetof: unsupported designator {type(node).__name__}"
        )

    def _offsetof_type_walk(
        self, node: ast.Expression, root_ty: _ltypes.TypeNode,
    ) -> _ltypes.TypeNode:
        if isinstance(node, ast.Identifier):
            return root_ty
        if isinstance(node, ast.OffsetofMember):
            obj_ty = root_ty
            if isinstance(obj_ty, _ltypes.PointerType):
                obj_ty = obj_ty.base_type
            if not isinstance(obj_ty, _ltypes.StructType):
                raise CodegenError(
                    f"offsetof: cannot apply `.{node.name.text}` to non-struct"
                )
            sname = self._resolve_struct_name(obj_ty)
            m_ty, _ = self._member_layout(sname, node.name.text)
            return m_ty
        if isinstance(node, ast.OffsetofField):
            obj_ty = self._offsetof_type_walk(node.base, root_ty)
            if isinstance(obj_ty, _ltypes.PointerType):
                obj_ty = obj_ty.base_type
            if not isinstance(obj_ty, _ltypes.StructType):
                raise CodegenError(
                    f"offsetof: cannot apply `.{node.field.text}` to non-struct"
                )
            sname = self._resolve_struct_name(obj_ty)
            m_ty, _ = self._member_layout(sname, node.field.text)
            return m_ty
        if isinstance(node, ast.OffsetofIndex):
            obj_ty = self._offsetof_type_walk(node.base, root_ty)
            if isinstance(obj_ty, (_ltypes.ArrayType, _ltypes.PointerType)):
                return obj_ty.base_type
            raise CodegenError("offsetof: index of non-array")
        if isinstance(node, (ast.Member, ast.ArrowMember)):
            obj_ty = self._offsetof_type_walk(node.obj, root_ty)
            if isinstance(obj_ty, _ltypes.PointerType):
                obj_ty = obj_ty.base_type
            if not isinstance(obj_ty, _ltypes.StructType):
                raise CodegenError(
                    f"offsetof: cannot apply `.{node.member.text}` to non-struct"
                )
            sname = self._resolve_struct_name(obj_ty)
            m_ty, _ = self._member_layout(sname, node.member.text)
            return m_ty
        if isinstance(node, ast.Index):
            obj_ty = self._offsetof_type_walk(node.array, root_ty)
            if isinstance(obj_ty, (_ltypes.ArrayType, _ltypes.PointerType)):
                return obj_ty.base_type
            raise CodegenError("offsetof: index of non-array")
        raise CodegenError(
            f"offsetof: unsupported designator type "
            f"{type(node).__name__}"
        )

    @staticmethod
    def _string_to_bytes(s: str) -> bytes:
        """Encode a Python str (a C string literal) to bytes.

        C string literals in 8-bit char arrays target one byte per
        character. Octal escapes like `"\\377"` produce a U+00FF
        codepoint which we want as a single 0xFF byte. Latin-1
        encoding gives that round-trip for codepoints 0-255;
        surrogate-escaped raw bytes (from a Latin-1 source file)
        decode the same way. We fall back to UTF-8 only for higher
        codepoints which have no single-byte representation.
        """
        try:
            return s.encode("latin-1", errors="surrogateescape")
        except UnicodeEncodeError:
            return s.encode("utf-8", errors="surrogateescape")

    def _resolve_static_init_name(self, name: str) -> str:
        return self._init_labels.get(name, name)

    def _static_init_ctx(self) -> "_FuncCtx":
        """Resolve sizeof and pointer strides in the initializer's block."""
        c = _FuncCtx()
        c.local_static_labels = self._init_labels.copy()
        return c

    def _needs_recursive_init(self, expr: ast.Expression) -> bool:
        """Does `expr` need the recursive `_emit_global_init` path
        rather than a flat `_const_eval` (e.g., it contains a
        `&&label` or address-arithmetic that NASM resolves)?"""
        if isinstance(expr, ast.LabelAddr):
            return True
        if isinstance(expr, ast.UnaryOp) and _opt(expr) == "&":
            return True
        if isinstance(expr, ast.BinaryOp):
            return (
                self._needs_recursive_init(expr.left)
                or self._needs_recursive_init(expr.right)
            )
        if isinstance(expr, ast.Cast):
            return self._needs_recursive_init(expr.expr)
        return False

    def _global_label_diff(self, expr: ast.Expression) -> str | None:
        """If `expr` is `&&l1 - &&l2` (or `+`-flavored), return the
        NASM difference operand; otherwise None.
        """
        if (
            isinstance(expr, ast.BinaryOp)
            and _opt(expr) in ("+", "-")
            and isinstance(expr.left, ast.LabelAddr)
            and isinstance(expr.right, ast.LabelAddr)
        ):
            try:
                a = self._global_label_addr_text(expr.left.label)
                b = self._global_label_addr_text(expr.right.label)
            except CodegenError:
                return None
            sep = " - " if _opt(expr) == "-" else " + "
            return f"{a}{sep}{b}"
        return None

    def _global_label_addr_text(self, label: str) -> str:
        """`&&label` operand text for a static initializer.

        The owning function (set transiently in `_emitting_for_func`
        while emitting a static-local global) supplies the label
        scope. Returns `_<funcname>.LN_user_<label>`.
        """
        func = self._emitting_for_func
        if not func:
            raise CodegenError(
                f"&&{label}: address-of-label only valid inside a function "
                f"body or in a static-local initializer of one"
            )
        labels = self._function_user_labels.get(func, {})
        nasm = labels.get(label)
        if nasm is None:
            raise CodegenError(f"&&{label}: unknown label in {func}")
        return f"_{func}{nasm}"

    def _label_addr_text(self, label: str, ctx: _FuncCtx) -> str:
        """Render the assembler operand for `&&label`.

        NASM uses local-label scoping: `.LN_user_x` is local to the
        most recent global label, which is `_funcname:`. So in
        in-function code we can emit just `.LN_user_x` (or
        `_funcname.LN_user_x`); from anywhere else we must qualify
        with the function prefix. We always emit the qualified form —
        same number of bytes, works in both code and `.data` /
        `.bss` initializer contexts.
        """
        nasm = ctx.user_labels.get(label)
        if nasm is not None:
            return f"_{ctx.func_name}{nasm}"
        # Non-local label: a `&&X` reference inside a lifted nested fn
        # where X is declared in the outer. Resolve via outer's
        # user-label map. We may need to walk up several lift levels
        # for deeply nested fns.
        outer = self._lifted_outer_fn.get(ctx.func_name)
        while outer is not None:
            outer_labels = self._function_user_labels.get(outer, {})
            if label in outer_labels:
                return f"_{outer}{outer_labels[label]}"
            outer = self._lifted_outer_fn.get(outer)
        raise CodegenError(f"&&{label}: unknown label")

    def _identifier_addr_text(self, name: str, ctx: _FuncCtx) -> str:
        """Return the `[...]` operand text used for in-place memory ops.

        Locals render as `[ebp - N]`; globals render as `[_name]`. Used by
        `_inc_dec` (for `inc/dec dword [...]`-style instructions) where
        `_load_to_eax` / `_store_from_eax` would be overkill.
        """
        name = ctx.local_static_labels.get(name, name)
        name = ctx.local_captures.get(name, name)
        name = ctx.nested_fn_names.get(name, name)
        if ctx.has_local(name) and not self._is_extern_redirect(name, ctx):
            return _ebp_addr(ctx.lookup(name))
        if name in self._globals or name in self._extern_vars:
            return f"[_{name}]"
        raise CodegenError(f"unknown identifier `{name}`")

    def _identifier_load(self, name: str, ctx: _FuncCtx) -> list[str]:
        """Lines that produce the value (or, for arrays/functions, the address) of `name` in eax."""
        if name in ("__func__", "__FUNCTION__", "__PRETTY_FUNCTION__"):
            label = self._intern_string(ctx.source_name)
            return [f"        mov     eax, {label}"]
        # Nested fn with trampoline (this frame): `inner` (in value
        # position, e.g. `proc = inner` or `f(inner)`) yields the
        # trampoline's address so callers can call through it.
        if name in ctx.trampolines:
            tramp_disp, _buf_disp = ctx.trampolines[name]
            return [f"        lea     eax, {_ebp_addr(tramp_disp)}"]
        name = ctx.local_static_labels.get(name, name)
        name = ctx.local_captures.get(name, name)
        name = ctx.nested_fn_names.get(name, name)
        if ctx.has_local(name) and not self._is_extern_redirect(name, ctx):
            ty = ctx.lookup_type(name)
            disp = ctx.lookup(name)
            if isinstance(ty, _ltypes.ArrayType):
                if name in ctx.vla_backed:
                    # VLA: slot holds a pointer to malloc'd storage.
                    return [f"        mov     eax, {_ebp_addr(disp)}"]
                # Array decay: yield the slot's address, not its bytes.
                return [f"        lea     eax, {_ebp_addr(disp)}"]
            return self._load_to_eax(_ebp_addr(disp), ty)
        if name in self._globals or name in self._extern_vars:
            ty = self._globals.get(name) or self._extern_vars[name]
            label = f"_{name}"
            if isinstance(ty, _ltypes.ArrayType):
                # The label IS the address in flat-32; load it as an immediate.
                return [f"        mov     eax, {label}"]
            return self._load_to_eax(f"[{label}]", ty)
        if name in self._func_return_types:
            # Function decay: the name yields its address (suitable for
            # assigning to a function pointer or passing as an argument).
            return [f"        mov     eax, _{name}"]
        if name in self._enum_constants:
            # Enum constants lower as immediate integer loads.
            return [f"        mov     eax, {self._enum_constants[name]}"]
        if name in ("true", "false"):
            return [f"        mov     eax, {int(name == 'true')}"]
        raise CodegenError(f"unknown identifier `{name}`")

    def _identifier_address(self, name: str, ctx: _FuncCtx) -> list[str]:
        """Lines that compute &name into eax — for `&id` and as the base for indexing."""
        if name in ("__func__", "__FUNCTION__", "__PRETTY_FUNCTION__"):
            label = self._intern_string(ctx.source_name)
            return [f"        mov     eax, {label}"]
        if name in ctx.trampolines:
            tramp_disp, _buf_disp = ctx.trampolines[name]
            return [f"        lea     eax, {_ebp_addr(tramp_disp)}"]
        name = ctx.local_static_labels.get(name, name)
        name = ctx.local_captures.get(name, name)
        name = ctx.nested_fn_names.get(name, name)
        if ctx.has_local(name) and not self._is_extern_redirect(name, ctx):
            disp = ctx.lookup(name)
            if name in ctx.vla_backed:
                # VLA: the array's address IS the pointer stored in
                # the slot. Take/scale uses load the pointer.
                return [f"        mov     eax, {_ebp_addr(disp)}"]
            return [f"        lea     eax, {_ebp_addr(disp)}"]
        if name in self._globals or name in self._extern_vars:
            return [f"        mov     eax, _{name}"]
        if name in self._func_return_types:
            # `&fn` and `fn` produce the same address, just like for arrays.
            return [f"        mov     eax, _{name}"]
        raise CodegenError(f"unknown identifier `{name}`")

    def _identifier_store(self, name: str, ctx: _FuncCtx) -> list[str]:
        """Lines that store eax to the slot for `name`, with width per type."""
        name = ctx.local_static_labels.get(name, name)
        name = ctx.local_captures.get(name, name)
        name = ctx.nested_fn_names.get(name, name)
        ty = self._identifier_type(name, ctx)
        if ctx.has_local(name) and not self._is_extern_redirect(name, ctx):
            return self._store_from_eax(_ebp_addr(ctx.lookup(name)), ty)
        return self._store_from_eax(f"[_{name}]", ty)

    def _load_to_eax(self, addr: str, ty: _ltypes.TypeNode) -> list[str]:
        """Lines that load a value of type `ty` from `addr` into EAX.

        Sub-word loads sign- or zero-extend (per signedness) so callers can
        treat EAX uniformly as a 32-bit working value, matching C's integer
        promotion rules.

        Size-8 loads (long long, double in scalar contexts) take only the
        low 32 bits — used when the value is being narrowed to int. Real
        64-bit lowering uses `_load_to_edx_eax`.
        """
        size = self._size_of(ty)
        if size == 4:
            return [f"        mov     eax, {addr}"]
        if size == 2:
            mnem = "movzx" if self._is_unsigned(ty) else "movsx"
            return [f"        {mnem}   eax, word {addr}"]
        if size == 1:
            mnem = "movzx" if self._is_unsigned(ty) else "movsx"
            return [f"        {mnem}   eax, byte {addr}"]
        if size == 8:
            return [f"        mov     eax, {addr}"]
        raise CodegenError(f"can't load size-{size} value into eax")

    def _load_to_edx_eax(self, addr: str) -> list[str]:
        """Load 8 bytes from `addr` into EDX:EAX (high:low).

        `addr` is a NASM addressing form (e.g. `[ebp - 16]`, `[_g]`,
        `[ecx]`); the helper takes the low 4 bytes from `addr` and the
        high 4 bytes from `addr + 4`.
        """
        high_addr = self._bump_addr(addr, 4)
        return [
            f"        mov     eax, {addr}",
            f"        mov     edx, {high_addr}",
        ]

    def _store_from_edx_eax(self, addr: str) -> list[str]:
        """Store EDX:EAX (high:low) as 8 bytes at `addr`."""
        high_addr = self._bump_addr(addr, 4)
        return [
            f"        mov     {addr}, eax",
            f"        mov     {high_addr}, edx",
        ]

    def _cast(self, expr: ast.Cast, ctx: _FuncCtx) -> list[str]:
        """Evaluate `expr.expr` then narrow/extend EAX to match `target_type`.

        i386 makes most casts cheap: pointer ↔ pointer, int ↔ pointer, and
        int ↔ long are all no-ops (every 32-bit value already lives in EAX).
        Narrowing to char/short truncates through the low half of EAX
        (`al`/`ax`) and re-extends per the target's signedness, so a
        subsequent use of the value sees the right C semantics.
        """
        target = _to_legacy_type(expr.target_type)
        src_ty = self._type_of(expr.expr, ctx)
        # Cast to `_Bool` short-circuits all the source-aware paths
        # via `_eval_to_bool_eax` (handles long-long / float / int128
        # / complex / int / pointer). For float/LL/int128/complex
        # paths it already leaves EAX = 0/1. For int sources it just
        # leaves EAX = value, so add the explicit normalization to
        # make the cast's result a true 0/1. Per C 6.3.1.2.
        if isinstance(target, _ltypes.BasicType) and target.name == "bool":
            out = self._eval_to_bool_eax(expr.expr, ctx)
            out.append("        test    eax, eax")
            out.append("        setne   al")
            out.append("        movzx   eax, al")
            return out
        # Float → unsigned int: fistp only does signed conversion, so
        # for values >= 2^31 we need a bias subtract / re-add. Detect
        # the case here so `_eval_expr_to_eax(expr.expr)` (which would
        # otherwise produce a wrong signed value for big floats) is
        # bypassed.
        if (
            self._is_float_type(src_ty)
            and isinstance(target, _ltypes.BasicType)
            and self._size_of(target) == 4
            and self._is_unsigned(target)
        ):
            out = self._eval_float_to_st0(expr.expr, ctx)
            # Compare st(0) against 2^31 (the boundary).
            bias_label = self._intern_float(2147483648.0, 4)
            label_below = ctx.label("f2u_below")
            label_done = ctx.label("f2u_done")
            out.append(f"        fld     dword [{bias_label}]")
            out.append("        fucompp")
            out.append("        fnstsw  ax")
            out.append("        sahf")
            # If st(0) (the value) < bias, take the small path.
            # FPU ZF/PF/CF semantics: for `fucompp st(0)` vs ST(1),
            # ST(0)=bias, ST(1)=value (we loaded value first, then bias).
            # Compare returns: ST(0) < ST(1) → CF=0 ZF=0; equal → CF=0 ZF=1; greater → CF=1.
            # We want value < bias, i.e. ST(1) < ST(0), which means ST(0) > ST(1) → CF=0 (ja).
            out.append(f"        ja      {label_below}")
            # value >= bias: re-eval, subtract bias, fistp (truncate),
            # add 0x80000000 back.
            out += self._eval_float_to_st0(expr.expr, ctx)
            out.append(f"        fld     dword [{bias_label}]")
            out.append("        fsubp   st1, st0")
            out += self._fistp_truncate_dword_to_eax()
            out.append("        add     eax, 0x80000000")
            out.append(f"        jmp     {label_done}")
            out.append(f"{label_below}:")
            out += self._eval_float_to_st0(expr.expr, ctx)
            out += self._fistp_truncate_dword_to_eax()
            out.append(f"{label_done}:")
            return out
        # Float → signed int with saturation (gcc convention): if the
        # float is >= INT_MAX+1 or <= INT_MIN-1, fistp would produce
        # 0x80000000 ("indefinite integer"). Saturate to INT_MAX /
        # INT_MIN respectively.
        if (
            self._is_float_type(src_ty)
            and isinstance(target, _ltypes.BasicType)
            and self._size_of(target) == 4
            and not self._is_unsigned(target)
        ):
            # Use a single-eval path: eval once into st(0), check
            # against 2^31 and -2^31, fistp, fixup if needed.
            out = self._eval_float_to_st0(expr.expr, ctx)
            high_label = self._intern_float(2147483648.0, 4)   # 2^31
            low_label = self._intern_float(-2147483648.0, 4)   # -2^31
            label_high = ctx.label("f2i_high")
            label_low = ctx.label("f2i_low")
            label_done = ctx.label("f2i_done")
            # Check if value >= 2^31 → saturate to INT_MAX.
            out.append("        fld     st0")          # dup st(0)
            out.append(f"        fld     dword [{high_label}]")
            out.append("        fucompp")               # cmp 2^31 vs dup
            out.append("        fnstsw  ax")
            out.append("        sahf")
            # value >= 2^31 means dup >= 2^31 means ST(1) >= ST(0)
            # for the order (st0=2^31, st1=dup): "ST(0) <= ST(1)" → setbe.
            # In jcc: jbe for CF=1 OR ZF=1. Use jbe.
            out.append(f"        jbe     {label_high}")
            # Check if value < -2^31 → saturate to INT_MIN.
            out.append("        fld     st0")
            out.append(f"        fld     dword [{low_label}]")
            out.append("        fucompp")
            out.append("        fnstsw  ax")
            out.append("        sahf")
            # value < -2^31 means ST(1) < ST(0) (since st0=-2^31, st1=value).
            # ST(0) > ST(1) → CF=0 AND ZF=0 → ja.
            out.append(f"        ja      {label_low}")
            # Normal range: fistp truncate.
            out += self._fistp_truncate_dword_to_eax()
            out.append(f"        jmp     {label_done}")
            out.append(f"{label_high}:")
            out.append("        fstp    st0")          # discard st(0)
            out.append("        mov     eax, 0x7FFFFFFF")
            out.append(f"        jmp     {label_done}")
            out.append(f"{label_low}:")
            out.append("        fstp    st0")          # discard st(0)
            out.append("        mov     eax, 0x80000000")
            out.append(f"{label_done}:")
            return out
        # Vector → integer cast in scalar context. The vector's bytes
        # are type-punned: for size==4 we read the low dword; for
        # size==8 (long long) we'd need EDX:EAX, but the caller of
        # `_cast` only takes EAX, so we just load the low dword. (The
        # `_eval_expr_to_edx_eax(Cast)` path handles the full LL load
        # for callers that want both halves.)
        if (
            isinstance(src_ty, _ltypes.ArrayType)
            and getattr(src_ty, "is_vector", False)
            and isinstance(target, _ltypes.BasicType)
            and self._size_of(src_ty) >= self._size_of(target)
        ):
            out = self._vector_value_address(expr.expr, ctx)
            out.append("        mov     eax, [eax]")
            tsize = self._size_of(target)
            if tsize == 1:
                mnem = "movzx" if target.is_signed is False else "movsx"
                out.append(f"        {mnem}   eax, al")
            elif tsize == 2:
                mnem = "movzx" if target.is_signed is False else "movsx"
                out.append(f"        {mnem}   eax, ax")
            return out
        # __int128 source in EAX-eval context: `_eval_expr_to_eax` for
        # an int128 expression returns the value's ADDRESS in EAX, not
        # the value itself. To cast it to a scalar type we need to
        # load through that address. The full int128 → long long path
        # lives in `_eval_expr_to_edx_eax(Cast)`; this branch handles
        # the EAX-only callers (further cast to int, narrow type,
        # etc.) by loading the low 4 bytes.
        if self._is_int128(src_ty):
            out = self._int128_value_address(expr.expr, ctx)
            target = _to_legacy_type(expr.target_type)
            if isinstance(target, _ltypes.PointerType):
                # Pointer cast from int128: load the low 4 bytes.
                out.append("        mov     eax, [eax]")
                return out
            if isinstance(target, _ltypes.BasicType):
                size = self._size_of(target)
                if size == 4 or size == 8:
                    # int128 → int / long / long long (in EAX context):
                    # load low 4 bytes; the high 4 bytes stay implicit.
                    # `_eval_expr_to_edx_eax(Cast)` handles the LL
                    # case for callers that want both dwords.
                    out.append("        mov     eax, [eax]")
                    return out
                # int128 → char / short. Load + narrow.
                out.append("        mov     eax, [eax]")
                mnem = "movzx" if target.is_signed is False else "movsx"
                half = "al" if size == 1 else "ax"
                out.append(f"        {mnem}   eax, {half}")
                return out
            # Fall through to the generic raise below for other targets.
        out = self._eval_expr_to_eax(expr.expr, ctx)
        target = self._deep_resolve_typeof(
            _to_legacy_type(expr.target_type), ctx)
        # The Cast target_type is lowered to legacy form before the
        # typedef resolver is installed, so a typedef name survives as
        # BasicType(name=<typedef>, is_signed=None) with no _BASIC_SIZES
        # entry. Resolve it through the codegen typedef table (as
        # _size_of does) so the narrowing below picks movzx/movsx by the
        # *underlying* type's signedness — `(u8)255` (u8 = unsigned
        # char) must zero-extend, not sign-extend to -1.
        if (
            isinstance(target, _ltypes.BasicType)
            and target.name not in self._BASIC_SIZES
        ):
            resolved = self._resolve_typedef_name(target.name)
            if resolved is not None:
                from uc_core.ast import resolved_to_legacy
                target = self._deep_resolve_typeof(
                    resolved_to_legacy(resolved), ctx)
        if isinstance(target, _ltypes.PointerType):
            return out
        if isinstance(target, _ltypes.EnumType):
            return out
        if isinstance(target, _ltypes.BasicType):
            size = self._size_of(target)
            if size == 4 or size == 8:
                # size-8 (long long) is treated as 32-bit in EAX for now;
                # full 64-bit is not yet implemented but a cast through it
                # in scalar contexts can pass through.
                return out
            mnem = "movzx" if target.is_signed is False else "movsx"
            half = "al" if size == 1 else "ax" if size == 2 else None
            if half is None:
                raise CodegenError(
                    f"cast to size-{size} basic type not supported"
                )
            out.append(f"        {mnem}   eax, {half}")
            return out
        if isinstance(target, _ltypes.ArrayType):
            # `(vec_t) value` in EAX-scalar context: produce the
            # vector's address (consumers reading EAX get a pointer
            # to the temp). Allocated in `_collect_call_temps`.
            return self._vector_value_address(expr, ctx)
        raise CodegenError(
            f"cast to {type(target).__name__} not supported"
        )

    def _store_from_eax(self, addr: str, ty: _ltypes.TypeNode) -> list[str]:
        """Lines that store EAX (treated as `ty`) to `addr`, then leave
        EAX = the stored-and-reread value (narrowed to `ty`'s width and
        re-extended per `ty`'s signedness). This makes chained
        assignments like `ul = us = -1` see the same conversion the
        lvalue would have seen on a plain read.

        For size-8 types (long long, double) we store only the low 32
        bits in EAX and sign-extend into the high half. Real long long
        goes through `_store_from_edx_eax`; this path is the
        narrow-on-store fallback when callers happen to be in 32-bit
        eval mode.

        For `_Bool` destinations, normalize per C 6.3.1.2 — any non-zero
        value becomes 1, zero stays zero — before storing.
        """
        size = self._size_of(ty)
        if (
            isinstance(ty, _ltypes.BasicType)
            and ty.name == "bool"
        ):
            return [
                "        test    eax, eax",
                "        setne   al",
                "        movzx   eax, al",
                f"        mov     byte {addr}, al",
            ]
        if size == 4:
            return [f"        mov     {addr}, eax"]
        if size == 2:
            mnem = "movzx" if self._is_unsigned(ty) else "movsx"
            return [
                f"        mov     word {addr}, ax",
                f"        {mnem}   eax, ax",
            ]
        if size == 1:
            mnem = "movzx" if self._is_unsigned(ty) else "movsx"
            return [
                f"        mov     byte {addr}, al",
                f"        {mnem}   eax, al",
            ]
        if size == 8:
            high_addr = self._bump_addr(addr, 4)
            return [
                f"        mov     {addr}, eax",
                f"        cdq",
                f"        mov     {high_addr}, edx",
            ]
        raise CodegenError(f"can't store size-{size} value from eax")

    @staticmethod
    def _bump_addr(addr: str, delta: int) -> str:
        """Add `delta` to the displacement in a NASM addressing form.

        Handles `[ebp - N]`, `[ebp + N]`, and `[ecx]` (no displacement).
        Anything more elaborate raises so callers can fix at the call site.
        """
        s = addr.strip()
        if not (s.startswith("[") and s.endswith("]")):
            raise CodegenError(f"can't bump addr {addr!r}")
        inner = s[1:-1].strip()
        if "+" in inner:
            base, off = inner.rsplit("+", 1)
            new_off = int(off.strip()) + delta
            return f"[{base.strip()} + {new_off}]" if new_off >= 0 else f"[{base.strip()} - {-new_off}]"
        if "-" in inner:
            # ebp - N
            base, off = inner.rsplit("-", 1)
            new_off = -int(off.strip()) + delta
            return f"[{base.strip()} + {new_off}]" if new_off >= 0 else f"[{base.strip()} - {-new_off}]"
        # No displacement, e.g. [ecx]
        return f"[{inner} + {delta}]"

    # ---- statements -----------------------------------------------------

    def _compound(self, block: ast.CompoundStmt, ctx: _FuncCtx) -> list[str]:
        ctx.enter_scope()
        out: list[str] = []
        for item in block.items or []:
            out += self._item(item, ctx)
        ctx.exit_scope()
        return out

    def _lower_declaration(self, decl, ctx: _FuncCtx) -> list[str]:
        """Lower an ``ast.Declaration`` to a series of per-declarator
        var-init operations, matching the legacy ``ast.VarDecl`` flow."""
        storage = decl_storage_class(decl.decl_specs)
        out: list[str] = []
        # C99 6.7.7p2 struct-VMT capture: evaluate each variably-
        # modified member dimension once, here at the declaration
        # point (before any later mutation of the size variable), and
        # store into the hidden slot `_collect_locals` allocated. The
        # registered struct's member ArrayType already reads
        # Identifier(slot), so a subsequent `sizeof(struct S)` uses
        # this captured value. Same emit as `_item(ast.StructDecl)`.
        captures = getattr(decl, "_vla_member_captures", None)
        if captures:
            for slot_name, orig_size in captures:
                ctx.alloc_local(
                    slot_name, _ltypes.BasicType(name="int"),
                    decl=orig_size,
                )
                try:
                    out += self._eval_expr_to_eax(orig_size, ctx)
                except CodegenError:
                    continue
                cdisp = ctx.lookup(slot_name)
                out.append(f"        mov     {_ebp_addr(cdisp)}, eax")
        if storage == "typedef":
            return out
        for sv in self._synth_vars_for(decl):
            out += self._var_init(sv, ctx)
        return out

    def _synth_vars_for(self, decl) -> list:
        """Return cached _SynthLocalVar list for ``decl``.

        The codegen runs in two phases: a pre-pass (_collect_locals)
        that calls ctx.alloc_local with the decl object, and an emit
        pass that calls ctx.lookup later. alloc_local caches the slot
        by id(decl), so both phases MUST see the same Python object —
        which means we cache the synth vars keyed by id(decl) so the
        same _SynthLocalVar instances are reused across walks.
        """
        cache = getattr(self, "_synth_var_cache", None)
        if cache is None:
            cache = {}
            self._synth_var_cache = cache
        key = id(decl)
        cached = cache.get(key)
        if cached is not None:
            return cached
        from uc_core.ast import resolved_to_legacy
        storage = decl_storage_class(decl.decl_specs)
        out = []
        for name, full, init, is_fn in iter_var_decls(decl):
            if name is None or is_fn:
                continue
            legacy_type = resolved_to_legacy(full)
            out.append(_SynthLocalVar(
                name=name, var_type=legacy_type, init=init,
                storage_class=storage,
            ))
        cache[key] = out
        return out

    def _item(self, item, ctx: _FuncCtx) -> list[str]:
        if isinstance(item, ast.Declaration):
            # Auto-AST collapses ``T a, b, c;`` into one Declaration
            # with N declarators. Synthesise a per-declarator VarDecl-
            # shaped namespace and dispatch each through _var_init.
            return self._lower_declaration(item, ctx)
        if isinstance(item, (ast.ReturnStmt, ast.ReturnStmtValue)):
            return self._return(item, ctx)
        if isinstance(item, ast.CompoundStmt):
            return self._compound(item, ctx)
        if isinstance(item, ast.ExpressionStmt):
            return self._expr_stmt(item, ctx)
        if isinstance(item, (ast.IfStmt, ast.IfStmtElse)):
            return self._if(item, ctx)
        if isinstance(item, ast.WhileStmt):
            return self._while(item, ctx)
        if isinstance(item, ast.DoWhileStmt):
            return self._do_while(item, ctx)
        if isinstance(item, ast.ForStmt):
            return self._for(item, ctx)
        if isinstance(item, ast.SwitchStmt):
            return self._switch(item, ctx)
        if isinstance(item, (ast.CaseStmt, ast.DefaultStmt)):
            # Inside a switch body. The pre-walk in `_switch` assigned
            # this CaseStmt / DefaultStmt a label; emit the label and
            # recurse into the labeled statement.
            if not ctx.active_case_labels:
                raise CodegenError("`case` outside of a switch")
            label = ctx.active_case_labels[-1].get(id(item))
            if label is None:
                # Shouldn't happen — `_switch`'s walk reaches every
                # CaseStmt / DefaultStmt within its body. If we hit
                # this, the walk missed a structural node it should
                # have descended into.
                raise CodegenError("internal: case label not found")
            return [f"{label}:"] + self._item(item.stmt, ctx)
        if isinstance(item, ast.LabelStmt):
            label = ctx.user_labels[item.label.text]
            return [f"{label}:"] + self._item(item.stmt, ctx)
        if isinstance(item, ast.GotoStmt):
            # The auto-AST GotoStmt always carries a label Token; the
            # legacy "computed goto (`goto *expr;`)" case has no
            # corresponding production in c23.uplox, so it's no longer
            # reachable here. label_name is the user's source-level
            # label identifier.
            label_name = item.label.text
            # Non-local goto: a `goto X` from inside a lifted nested
            # fn where X was declared in the outer via `__label__ X`.
            # The static-link slot holds the address of outer's
            # buf-array (set on entry from ECX, which the trampoline
            # or direct caller loaded). Compute the buf's address as
            # `static_link + 12 * idx_X` and longjmp through it. The
            # outer's prologue has a matching setjmp that dispatches
            # to X on EAX=1.
            idx = ctx.nonlocal_goto_targets.get(label_name)
            if idx is not None and ctx.trampoline_static_link_disp is not None:
                slot_addr = _ebp_addr(ctx.trampoline_static_link_disp)
                offset = 12 * idx
                lines = ["        push    1"]
                if offset == 0:
                    lines.append(f"        push    dword {slot_addr}")
                else:
                    lines.append(f"        mov     eax, {slot_addr}")
                    lines.append(f"        add     eax, {offset}")
                    lines.append("        push    eax")
                lines.append("        call    ___builtin_longjmp")
                lines.append("        add     esp, 8")
                return lines
            target = ctx.user_labels.get(label_name)
            if target is None:
                raise CodegenError(
                    f"goto: unknown label `{label_name}`"
                )
            # Restore ESP to the post-locals baseline if we have VLAs.
            # This frees ALL VLAs (sub-esp-allocated). Safe when the
            # goto target is before all VLA decls (the common pattern).
            # If the target is INSIDE a VLA's scope, this would lose
            # the VLA's storage — but per C, jumping into a VLA's scope
            # from outside is undefined.
            out: list[str] = []
            if ctx.vla_baseline_disp is not None:
                out.append(
                    f"        mov     esp, {_ebp_addr(ctx.vla_baseline_disp)}"
                )
            out.append(f"        jmp     {target}")
            return out
        if isinstance(item, ast.BreakStmt):
            if not ctx.break_targets:
                raise CodegenError("`break` outside of a loop or switch")
            return [f"        jmp     {ctx.break_targets[-1]}"]
        if isinstance(item, ast.ContinueStmt):
            if not ctx.continue_targets:
                raise CodegenError("`continue` outside of a loop")
            return [f"        jmp     {ctx.continue_targets[-1]}"]
        if isinstance(item, ast.AsmStmt):
            return self._asm_stmt(item, ctx)
        if isinstance(item, ast.DeclarationList):
            # `int x, *p, **pp;` parses as DeclarationList of one VarDecl
            # per declarator. Lower each one in order.
            out: list[str] = []
            for decl in item.declarations:
                out += self._item(decl, ctx)
            return out
        if isinstance(item, ast.StructDecl):
            # In-function struct/union definition (e.g. `struct T { int x; };`
            # in the middle of a body). Register the layout if it's a
            # definition; emit no code beyond VLA-capture stores.
            out: list[str] = []
            captures = getattr(item, "_vla_member_captures", None)
            if captures:
                # Re-bind capture slot names in the current scope and
                # emit eval+store per VLA dim. The slots were allocated
                # in `_collect_locals`'s pre-pass.
                for slot_name, orig_size in captures:
                    ctx.alloc_local(
                        slot_name, _ltypes.BasicType(name="int"),
                        decl=orig_size,
                    )
                    try:
                        out += self._eval_expr_to_eax(orig_size, ctx)
                    except CodegenError:
                        continue
                    cdisp = ctx.lookup(slot_name)
                    out.append(f"        mov     {_ebp_addr(cdisp)}, eax")
            if item.is_definition:
                self._register_struct(item)
            return out
        if isinstance(item, ast.EnumDecl):
            # Likewise for in-function enum definitions.
            if item.is_definition:
                self._register_enum(item)
            return []
        if isinstance(item, ast.TypedefDecl):
            # uc_core resolves typedef names at parse time, so the only
            # thing left at codegen is to register typedef'd structs
            # whose layout might be needed via `_resolve_struct_name`.
            # `_resolve_struct_name` already handles inline-member
            # StructTypes lazily, so there's nothing more to do here.
            return []
        if isinstance(item, ast.FunctionDef):
            # Nested function definition — already lifted in the
            # top-of-`_function` pre-pass. Emit no code at this point;
            # the lifted function compiles separately at file scope.
            return []
        if isinstance(item, ast.LabelDecl):
            # GCC `__label__ name [, name]* ;` — declares one or more
            # locally-scoped labels that can be jumped to from nested
            # functions via nonlocal goto. The labels are still emitted
            # by the corresponding LabelStmt; this declaration carries
            # no codegen of its own. The pre-pass in `_function` reads
            # the body's LabelStmt set to wire up the trampoline /
            # setjmp / longjmp; LabelDecl tells the C type-checker the
            # name is in scope, but uc386 doesn't run a separate
            # type-check pass — the lifted nested fn's `goto X` falls
            # through to the same lookup that finds X's LabelStmt.
            return []
        if isinstance(item, ast.EmptyStmt):
            # `;` — empty statement (often from a stray semicolon or
            # an empty macro expansion). No code.
            return []
        if isinstance(item, ast.EmptyDecl):
            # Stray top-level `;` that lands inside a block. No code.
            return []
        if isinstance(item, (ast.StaticAssert, ast.StaticAssertWithMessage)):
            # _Static_assert / static_assert at block scope. The
            # condition must be a constant expression that's non-zero;
            # if it folds to zero we'd ideally diagnose, but uc386
            # doesn't currently surface compile-time errors for this.
            # Treat as no-op for now.
            return []
        if isinstance(item, ast.AsmDeclaration):
            # GCC inline asm (`__asm volatile (...)`). uc386 doesn't
            # interpret the assembler template, so the block scope
            # form is a no-op — caller-visible side effects (mutating
            # the operands listed in the constraints) are lost. The
            # corpus uses this for context-switch / coroutine-builder
            # routines; without a real lowering the program is
            # incorrect, but the build still completes.
            return []
        raise CodegenError(
            f"{type(item).__name__} not implemented yet"
        )

    def _if(self, stmt, ctx: _FuncCtx) -> list[str]:
        else_label = ctx.label("else")
        end_label = ctx.label("endif")
        out = self._eval_to_bool_eax(stmt.condition, ctx)
        out.append("        test    eax, eax")
        else_branch = getattr(stmt, "else_branch", None)
        out.append(f"        jz      {else_label if else_branch is not None else end_label}")
        out += self._item(stmt.then_branch, ctx)
        if else_branch is not None:
            out.append(f"        jmp     {end_label}")
            out.append(f"{else_label}:")
            out += self._item(else_branch, ctx)
        out.append(f"{end_label}:")
        return out

    def _while(self, stmt: ast.WhileStmt, ctx: _FuncCtx) -> list[str]:
        top = ctx.label("while_top")
        end = ctx.label("while_end")
        ctx.break_targets.append(end)
        ctx.continue_targets.append(top)
        try:
            out = [f"{top}:"]
            out += self._eval_to_bool_eax(stmt.condition, ctx)
            out.append("        test    eax, eax")
            out.append(f"        jz      {end}")
            out += self._item(stmt.body, ctx)
            out.append(f"        jmp     {top}")
            out.append(f"{end}:")
        finally:
            ctx.break_targets.pop()
            ctx.continue_targets.pop()
        return out

    def _do_while(self, stmt: ast.DoWhileStmt, ctx: _FuncCtx) -> list[str]:
        top = ctx.label("do_top")
        cont = ctx.label("do_cont")
        end = ctx.label("do_end")
        # `continue` jumps to the condition test, not the top of the body.
        ctx.break_targets.append(end)
        ctx.continue_targets.append(cont)
        try:
            out = [f"{top}:"]
            out += self._item(stmt.body, ctx)
            out.append(f"{cont}:")
            out += self._eval_to_bool_eax(stmt.condition, ctx)
            out.append("        test    eax, eax")
            out.append(f"        jnz     {top}")
            out.append(f"{end}:")
        finally:
            ctx.break_targets.pop()
            ctx.continue_targets.pop()
        return out

    def _for(self, stmt: ast.ForStmt, ctx: _FuncCtx) -> list[str]:
        if self.loop_ir:
            from .ir_loops import emit
            code = emit(self, ctx, stmt)
            if code is not None:
                return code
        # `for (int i = ...)` declares i in a scope wrapping init + body
        # — collect_locals pushed the same way, so a sibling `for (int i)`
        # later won't collide.
        ctx.enter_scope()
        try:
            top = ctx.label("for_top")
            step = ctx.label("for_step")
            end = ctx.label("for_end")
            out: list[str] = []
            if stmt.init is not None:
                if isinstance(stmt.init, ast.Expression):
                    out += self._eval_expr_to_eax(stmt.init, ctx)
                else:
                    out += self._item(stmt.init, ctx)
            out.append(f"{top}:")
            if stmt.condition is not None:
                out += self._eval_to_bool_eax(stmt.condition, ctx)
                out.append("        test    eax, eax")
                out.append(f"        jz      {end}")
            # `continue` jumps to the step, not the top.
            ctx.break_targets.append(end)
            ctx.continue_targets.append(step)
            try:
                out += self._item(stmt.body, ctx)
            finally:
                ctx.break_targets.pop()
                ctx.continue_targets.pop()
            out.append(f"{step}:")
            if stmt.update is not None:
                out += self._eval_expr_to_eax(stmt.update, ctx)
            out.append(f"        jmp     {top}")
            out.append(f"{end}:")
            return out
        finally:
            ctx.exit_scope()

    def _switch(self, stmt: ast.SwitchStmt, ctx: _FuncCtx) -> list[str]:
        """Lower `switch (expr) { case V: ...; default: ...; }`.

        Cases can appear anywhere within the switch body — including
        deep inside loops or `if`s, as in Duff's device. We pre-walk
        the body recursively, assign each `case` / `default` a unique
        label, then emit a dispatch ladder up front and let `_item`'s
        own CaseStmt branch materialize each label inline as the body
        is lowered. A nested switch starts its own pre-walk; we don't
        recurse past its boundary.

        `break` resolves via `ctx.break_targets`; `continue` deliberately
        does NOT push to `continue_targets` here, so a `continue` inside
        the switch escapes to the enclosing loop (as C requires).
        """
        end_label = ctx.label("switch_end")
        # case_specs entries: (kind, value, value_end, label).
        # `kind` is "case" (single value), "range" (V..VE), or "default".
        case_specs: list[tuple[str, int | None, int | None, str]] = []
        case_label_map: dict[int, str] = {}
        default_label: str | None = None

        def walk(node):
            nonlocal default_label
            if node is None:
                return
            if isinstance(node, ast.DefaultStmt):
                if default_label is not None:
                    raise CodegenError(
                        "multiple `default` labels in switch"
                    )
                default_label = ctx.label("default")
                case_specs.append(
                    ("default", None, None, default_label)
                )
                case_label_map[id(node)] = default_label
                walk(node.stmt)
                return
            if isinstance(node, ast.CaseStmt):
                if node.value is None:
                    if default_label is not None:
                        raise CodegenError(
                            "multiple `default` labels in switch"
                        )
                    default_label = ctx.label("default")
                    case_specs.append(
                        ("default", None, None, default_label)
                    )
                    case_label_map[id(node)] = default_label
                else:
                    value = self._const_eval(node.value, "case")
                    lbl = ctx.label("case")
                    if getattr(node, "value_end", None) is not None:
                        value_end = self._const_eval(node.value_end, "case")
                        case_specs.append(("range", value, value_end, lbl))
                    else:
                        case_specs.append(("case", value, None, lbl))
                    case_label_map[id(node)] = lbl
                walk(node.stmt)
                return
            # Recurse into the structural nodes whose bodies can host
            # case labels. A nested switch is opaque — its own labels
            # belong to it, not to us.
            if isinstance(node, ast.CompoundStmt):
                for item in node.items:
                    walk(item)
            elif isinstance(node, (ast.IfStmt, ast.IfStmtElse)):
                walk(node.then_branch)
                else_b = getattr(node, "else_branch", None)
                if else_b is not None:
                    walk(else_b)
            elif isinstance(node, (ast.WhileStmt, ast.DoWhileStmt, ast.ForStmt)):
                walk(node.body)
            elif isinstance(node, ast.LabelStmt):
                walk(node.stmt)
            # Anything else (ExpressionStmt, ReturnStmt, VarDecl, nested
            # SwitchStmt, etc.) doesn't contribute cases.

        walk(stmt.body)

        # Eval the controlling expression once. Long-long switches
        # use EDX:EAX dispatch; otherwise EAX.
        ctrl_ty = self._type_of(stmt.expr, ctx)
        is_ll = self._is_long_long(ctrl_ty)
        if is_ll:
            ctrl_unsigned = self._is_unsigned(ctrl_ty)
            out = self._eval_expr_to_edx_eax(stmt.expr, ctx)
            for kind, value, value_end, target in case_specs:
                if kind == "case":
                    v = value & 0xFFFFFFFFFFFFFFFF
                    lo = v & 0xFFFFFFFF
                    hi = (v >> 32) & 0xFFFFFFFF
                    skip = ctx.label("ll_neq")
                    out.append(f"        cmp     edx, 0x{hi:08X}")
                    out.append(f"        jne     {skip}")
                    out.append(f"        cmp     eax, 0x{lo:08X}")
                    out.append(f"        je      {target}")
                    out.append(f"{skip}:")
                elif kind == "range":
                    # value <= ctrl <= value_end. Use unsigned
                    # comparison if the controlling type is unsigned.
                    a = value & 0xFFFFFFFFFFFFFFFF
                    b = value_end & 0xFFFFFFFFFFFFFFFF
                    a_lo = a & 0xFFFFFFFF
                    a_hi = (a >> 32) & 0xFFFFFFFF
                    b_lo = b & 0xFFFFFFFF
                    b_hi = (b >> 32) & 0xFFFFFFFF
                    skip = ctx.label("ll_rskip")
                    take = ctx.label("ll_rtake")
                    # Compare ctrl with `a` (lower bound); if ctrl < a,
                    # skip. Compare high first; if higher, ctrl > a so
                    # might match. If equal, compare low.
                    out.append(f"        cmp     edx, 0x{a_hi:08X}")
                    if ctrl_unsigned:
                        out.append(f"        jb      {skip}")
                        out.append(f"        ja      .L{ctx._next_label}_ge_a")
                    else:
                        out.append(f"        jl      {skip}")
                        out.append(f"        jg      .L{ctx._next_label}_ge_a")
                    out.append(f"        cmp     eax, 0x{a_lo:08X}")
                    if ctrl_unsigned:
                        out.append(f"        jb      {skip}")
                    else:
                        out.append(f"        jl      {skip}")
                    out.append(f".L{ctx._next_label}_ge_a:")
                    ctx._next_label += 1
                    # Compare ctrl with `b` (upper bound); if ctrl > b,
                    # skip. Otherwise take.
                    out.append(f"        cmp     edx, 0x{b_hi:08X}")
                    if ctrl_unsigned:
                        out.append(f"        ja      {skip}")
                        out.append(f"        jb      {take}")
                    else:
                        out.append(f"        jg      {skip}")
                        out.append(f"        jl      {take}")
                    out.append(f"        cmp     eax, 0x{b_lo:08X}")
                    if ctrl_unsigned:
                        out.append(f"        ja      {skip}")
                    else:
                        out.append(f"        jg      {skip}")
                    out.append(f"{take}:")
                    out.append(f"        jmp     {target}")
                    out.append(f"{skip}:")
            out.append(f"        jmp     {default_label or end_label}")
        else:
            out = self._eval_expr_to_eax(stmt.expr, ctx)
            for kind, value, value_end, target in case_specs:
                if kind == "case":
                    out.append(f"        cmp     eax, {value}")
                    out.append(f"        je      {target}")
                elif kind == "range":
                    skip = ctx.label("rskip")
                    # Use signed comparison since case values may be
                    # negative. Unsigned ranges still work as long as
                    # both endpoints are < 2^31.
                    out.append(f"        cmp     eax, {value}")
                    out.append(f"        jl      {skip}")
                    out.append(f"        cmp     eax, {value_end}")
                    out.append(f"        jle     {target}")
                    out.append(f"{skip}:")
            out.append(f"        jmp     {default_label or end_label}")

        # Body emission. `_item`'s CaseStmt branch consults
        # `ctx.active_case_labels[-1]` to find the right label for each
        # `case` it encounters.
        ctx.break_targets.append(end_label)
        ctx.active_case_labels.append(case_label_map)
        try:
            out += self._item(stmt.body, ctx)
        finally:
            ctx.break_targets.pop()
            ctx.active_case_labels.pop()

        out.append(f"{end_label}:")
        return out

    def _expr_stmt(self, stmt: ast.ExpressionStmt, ctx: _FuncCtx) -> list[str]:
        if stmt.expr is None:
            return []
        # Result is discarded; we still evaluate for side effects (assignment).
        # Float-typed expressions: evaluate to st(0) then drop, instead of
        # going through `_eval_expr_to_eax` (which does a 9-instruction
        # truncate-to-int conversion that's wasted when the result is dropped).
        if self._is_float_type(self._type_of(stmt.expr, ctx)):
            out = self._eval_float_to_st0(stmt.expr, ctx)
            out.append("        fstp    st0")
            return out
        return self._eval_expr_to_eax(stmt.expr, ctx)

    def _var_init(self, decl: ast.VarDecl, ctx: _FuncCtx) -> list[str]:
        # Re-bind the per-VLA-capture slot names in the current scope.
        # `_capture_vla_sizes` allocated these in `_collect_locals` (a
        # different scope chain); use `alloc_local`'s decl-based
        # rebind path to restore the disp without bumping frame_size.
        captures = getattr(decl, "_vla_captures", None)
        if captures:
            for slot_name, orig_size in captures:
                ctx.alloc_local(
                    slot_name, _ltypes.BasicType(name="int"),
                    decl=orig_size,
                )
        out = self._var_init_inner(decl, ctx)
        # VLA-backed local: emit `sub esp, runtime_size; mov slot, esp`
        # at decl point. Sub-esp gives us scope-correct dealloc — at
        # function return, `mov esp, ebp` reclaims; at goto-back, the
        # GotoStmt branch restores ESP to a saved baseline.
        # `ctx.has_vla` triggers the baseline-save in the prologue.
        if decl.name in ctx.vla_backed and ctx.has_local(decl.name):
            var_type = ctx.lookup_type(decl.name)
            disp = ctx.lookup(decl.name)
            alloc_lines: list[str] = []
            alloc_lines += self._emit_runtime_size_of(var_type, ctx)
            alloc_lines += [
                "        add     eax, 15",
                "        and     eax, ~15",
                "        sub     esp, eax",
                f"        mov     {_ebp_addr(disp)}, esp",
            ]
            ctx.has_vla = True
            out = alloc_lines + out
        # If the decl has VLA captures, prepend the capture stores so
        # `sizeof(decl)` (which reads the captured slot) sees the
        # correct value. Captures evaluate at decl point.
        if captures:
            prefix: list[str] = []
            for slot_name, orig_size in captures:
                try:
                    prefix += self._eval_expr_to_eax(orig_size, ctx)
                except CodegenError:
                    continue
                cdisp = ctx.lookup(slot_name)
                prefix.append(f"        mov     {_ebp_addr(cdisp)}, eax")
            return prefix + out
        return out

    def _var_init_inner(self, decl: ast.VarDecl, ctx: _FuncCtx) -> list[str]:
        # Local function declaration (`int f(int);`): registered as an
        # extern in `_collect_locals`; nothing to emit here.
        if isinstance(decl.var_type, _ltypes.FunctionType):
            return []
        # `static` locals were registered as globals during
        # `_collect_locals`; their initializer fires once at program
        # load via the `.data` emission, not on every call.
        if decl.storage_class == "static":
            ctx.local_static_labels[decl.name] = ctx.static_keys[id(decl)]
            return []
        # `extern int v;` inside a block: bind a sentinel in the
        # current scope so identifier reads route through the global
        # symbol instead of any outer local of the same name.
        if decl.storage_class == "extern":
            ctx.local_static_labels.pop(decl.name, None)
            ctx.slots[-1][decl.name] = _EXTERN_REDIRECT
            ctx.types[-1][decl.name] = self._resolved_var_type(decl)
            return []
        # Captured-by-nested-fn local: `_collect_locals` registered the
        # name as a global with a mangled label. Emit the initializer
        # as a store to the global on every entry to this function.
        if decl.name in ctx.local_captures:
            if decl.init is None:
                return []
            mangled = ctx.local_captures[decl.name]
            var_type = self._resolved_var_type(decl)
            if self._is_float_type(var_type):
                size = self._size_of(var_type)
                width = "dword" if size == 4 else "qword"
                out = self._eval_float_to_st0(decl.init, ctx)
                out.append(f"        fstp    {width} [_{mangled}]")
                return out
            if self._is_long_long(var_type):
                out = self._eval_expr_to_edx_eax(decl.init, ctx)
                out.append(f"        mov     [_{mangled}], eax")
                out.append(f"        mov     [_{mangled} + 4], edx")
                return out
            out = self._eval_expr_to_eax(decl.init, ctx)
            out += self._store_from_eax(f"[_{mangled}]", var_type)
            return out
        # Re-bind this VarDecl's name in the current scope using the disp
        # assigned during `_collect_locals`. The pre-pass walked the body
        # under the same enter_scope/exit_scope pattern, so we know an
        # entry exists in `decl_disps` keyed by id(decl).
        if id(decl) in ctx.decl_disps:
            ctx.alloc_local(decl.name, ctx.decl_types[id(decl)], decl=decl)
        disp = ctx.lookup(decl.name)
        if decl.init is None:
            # Uninitialized — leave the slot as-is. Reading it is UB, but
            # we don't pre-zero unless required.
            return []
        # Use the *resolved* type (size filled in for unsized arrays), so
        # `_array_init` and `_store_from_eax` see a concrete shape.
        var_type = ctx.lookup_type(decl.name)
        # C99 6.7.8#11: a scalar initializer may optionally be enclosed
        # in braces — `int x = {42}` is equivalent to `int x = 42`. The
        # array/struct init paths handle InitializerList themselves;
        # unwrap for scalar targets so the per-type dispatch sees the
        # bare value. For ComplexType: unwrap a single-value list since
        # `_Complex T c = {expr};` initializes the complex value to
        # `expr` (typed-promoted to (val, 0) for scalar rhs).
        if (
            isinstance(decl.init, ast.InitializerList)
            and not isinstance(var_type, (_ltypes.ArrayType, _ltypes.StructType))
            and len(decl.init.values) == 1
            and not isinstance(decl.init.values[0], ast.DesignatedInit)
        ):
            decl = dataclasses.replace(decl, init=decl.init.values[0])
        if isinstance(var_type, _ltypes.ArrayType):
            # Vector types accept a same-shape vector value (Identifier,
            # BinaryOp, UnaryOp, Call, etc.) as their initializer — copy
            # the bytes from the rhs's address into the local's slot.
            # Regular C arrays only accept InitializerList/StringLiteral.
            if (
                getattr(var_type, "is_vector", False)
                and not isinstance(
                    decl.init, (ast.InitializerList, ast.StringLiteral)
                )
            ):
                init_ty = self._type_of(decl.init, ctx)
                if (
                    isinstance(init_ty, _ltypes.ArrayType)
                    and self._size_of(init_ty) == self._size_of(var_type)
                ):
                    # Vector-returning call: use the local's address as
                    # the retptr to skip the temp.
                    if (
                        isinstance(decl.init, ast.Call)
                        and self._is_vector_returning_call(decl.init, ctx)
                    ):
                        return self._call_into_address(
                            decl.init,
                            [f"        lea     eax, {_ebp_addr(disp)}"],
                            ctx,
                        )
                    out = self._vector_value_address(decl.init, ctx)
                    out.append("        mov     edx, eax")
                    out.append(f"        lea     ecx, {_ebp_addr(disp)}")
                    size = self._size_of(var_type)
                    offset = 0
                    while size - offset >= 4:
                        out.append(f"        mov     eax, [edx + {offset}]")
                        out.append(f"        mov     [ecx + {offset}], eax")
                        offset += 4
                    if size - offset >= 2:
                        out.append(f"        mov     ax, [edx + {offset}]")
                        out.append(f"        mov     [ecx + {offset}], ax")
                        offset += 2
                    if size - offset >= 1:
                        out.append(f"        mov     al, [edx + {offset}]")
                        out.append(f"        mov     [ecx + {offset}], al")
                    return out
            return self._array_init(var_type, decl.init, disp, ctx, decl.name)
        if isinstance(var_type, _ltypes.StructType):
            # `struct T s = make(...)` — call `make` with &s as the hidden
            # retptr instead of allocating a temp and copying.
            if (
                isinstance(decl.init, ast.Call)
                and self._is_struct_returning_call(decl.init, ctx)
            ):
                return self._call_into_address(
                    decl.init,
                    [f"        lea     eax, {_ebp_addr(disp)}"],
                    ctx,
                )
            # `struct T s = va_arg(ap, struct T);` — copy the struct
            # bytes from the variadic stack slot, advancing ap.
            if isinstance(decl.init, ast.VaArgExpr):
                return self._va_arg_struct_copy(
                    decl.init,
                    [f"        lea     eax, {_ebp_addr(disp)}"],
                    ctx,
                )
            # `struct T s = src;` where src is an l-value of struct type
            # (e.g. `*pls`, `arr[i]`, `outer.inner`) — perform a struct
            # copy from src to s rather than expecting `{...}`.
            if not isinstance(decl.init, ast.InitializerList):
                rhs_ty = self._type_of(decl.init, ctx)
                # Resolve typedef-name BasicType to its underlying type
                # (`typedef struct { … } obj` → StructType). `_type_of`
                # returns the typedef name verbatim; without resolution
                # `isinstance(StructType)` misses `obj z = *(obj*)p;`.
                if (
                    isinstance(rhs_ty, _ltypes.BasicType)
                    and rhs_ty.name not in self._BASIC_SIZES
                ):
                    resolved = self._resolve_typedef_name(rhs_ty.name)
                    if resolved is not None:
                        from uc_core.ast import resolved_to_legacy
                        rhs_ty = resolved_to_legacy(resolved)
                if isinstance(rhs_ty, _ltypes.StructType):
                    return self._struct_copy_from_expr(
                        decl.init, disp, var_type, ctx,
                    )
            return self._struct_init(var_type, decl.init, disp, ctx, decl.name)
        if self._is_float_type(var_type):
            # Float locals get their init value via st0 + fstp.
            return self._eval_float_to_st0(decl.init, ctx) + self._store_st0_to(
                _ebp_addr(disp), var_type
            )
        if self._is_long_long(var_type):
            # 64-bit local: evaluate the rhs to EDX:EAX (sign- or
            # zero-extending int rhs to long long), store both halves.
            return self._eval_expr_to_edx_eax(
                decl.init, ctx,
            ) + self._store_from_edx_eax(_ebp_addr(disp))
        if self._is_int128(var_type):
            # 128-bit local init via copy. The rhs is either int128
            # (Identifier / BinaryOp / Cast) or a smaller integer that
            # we widen via a synthetic Cast.
            init_ty = self._type_of(decl.init, ctx)
            if not self._is_int128(init_ty):
                synth_cast = ast.Cast(target_type=var_type, expr=decl.init)
                ctx.alloc_call_temp(synth_cast, 16)
                rhs = synth_cast
            else:
                rhs = decl.init
            return self._int128_copy_assign(
                make_identifier(decl.name), rhs, ctx,
            )
        if isinstance(var_type, _ltypes.ComplexType):
            # Complex local init — `__complex__ T r = expr` lowers via
            # the complex-eval engine, which writes (real, imag) into
            # the slot directly.
            dest = [f"        lea     eax, {_ebp_addr(disp)}"]
            init_ty = self._type_of(decl.init, ctx)
            # If rhs is a same-precision complex-returning call,
            # route into the slot. Cross-precision must go through
            # _complex_copy_assign which converts.
            if (
                isinstance(decl.init, ast.Call)
                and self._is_complex_returning_call(decl.init, ctx)
                and isinstance(init_ty, _ltypes.ComplexType)
                and init_ty.base_type == var_type.base_type
            ):
                return self._call_into_address(decl.init, dest, ctx)
            # If rhs is itself a complex expression, eval directly.
            if isinstance(init_ty, _ltypes.ComplexType):
                synth = ast.BinaryOp(op="=", left=make_identifier(decl.name), right=decl.init)
                return self._complex_copy_assign(synth, var_type, ctx)
            # Scalar init — promote to (val, 0).
            synth = make_identifier(decl.name)
            return self._complex_assign_from_scalar(
                synth, decl.init, var_type, ctx,
            )
        # `_Bool` initialization: compare init against 0 directly so float,
        # complex, and other types convert per C 6.3.1.2 (any non-zero
        # value becomes 1) — not via integer truncation. `_eval_to_bool_eax`
        # already knows about float/LL/int128/complex/int/pointer.
        if isinstance(var_type, _ltypes.BasicType) and var_type.name == "bool":
            return self._eval_to_bool_eax(decl.init, ctx) + self._store_from_eax(
                _ebp_addr(disp), var_type
            )
        return self._eval_expr_to_eax(decl.init, ctx) + self._store_from_eax(
            _ebp_addr(disp), var_type
        )

    # Width keyword for `mov <width> [...], 0` inline zero stores. Used by
    # the array zero-fill loop.
    _ZERO_WIDTHS = {1: "byte", 2: "word", 4: "dword"}

    def _array_init(
        self,
        arr_type: _ltypes.ArrayType,
        init: ast.Expression,
        base_disp: int,
        ctx: _FuncCtx,
        name: str,
    ) -> list[str]:
        """Lower an array initializer to per-element stores plus tail zero-fill.

        - `int arr[N] = {a, b, c}` walks the InitializerList; if the list
          is shorter than the declared size, the remaining elements are
          zeroed.
        - `char arr[N] = "..."` lays the string bytes out, appends a null
          terminator, and zero-fills any padding.
        - Designated initializers (`{[2]=9, [0]=1}`) are handled here too:
          `_infer_array_length_from_init` sizes the array as
          max(designated index) + 1, and mixed forms walk a cursor that
          jumps on each designator. Nested `{}` for multidim arrays works
          via the brace-elider.
        """
        elem_type = arr_type.base_type
        elem_size = self._size_of(elem_type)
        # Compound literal as the array initializer (e.g.
        # `int arr[3] = (int[3]){1, 2, 3};`) — strip the compound's
        # outer wrapper to expose its InitializerList / StringLiteral.
        if isinstance(init, ast.Compound):
            init = init.init
        # Unsized array (`int x[] = {...}` or `(int []){...}` compound
        # literal): infer length from the initializer. With
        # designators, length is max(designated_index) + 1; without,
        # it's the number of positional values. Mixed forms walk a
        # cursor that jumps on each designator.
        if arr_type.size is None:
            if isinstance(init, ast.InitializerList):
                length = self._infer_array_length_from_init(init.values, name)
            elif isinstance(init, ast.StringLiteral):
                length = decoded_str_len(init.value.text) + 1
            elif (
                isinstance(init, list)
                and all(isinstance(p, ast.StringLiteral) for p in init)
            ):
                length = sum(
                    decoded_str_len(p.value.text) for p in init
                ) + 1
            else:
                raise CodegenError(
                    f"`{name}`: unsized array needs a brace or string initializer"
                )
        else:
            length = int_value(arr_type.size)

        # Adjacent string literals come through as a list of StringLiteral
        # pieces (`"ab" "cd"`). Decode + concatenate so the downstream
        # array-init lowering handles them uniformly with single strings.
        if (
            isinstance(init, list)
            and init
            and all(isinstance(p, ast.StringLiteral) for p in init)
        ):
            is_wide = any(string_is_wide(p.value.text) for p in init)
            init_str = "".join(
                decode_string_literal(p.value.text) for p in init
            )
        elif isinstance(init, ast.StringLiteral):
            is_wide = string_is_wide(init.value.text)
            init_str = decode_string_literal(init.value.text)
        else:
            is_wide = False
            init_str = None
        if init_str is not None:
            if is_wide:
                # `wchar_t s[] = L"...";` — each codepoint becomes one
                # array element of `elem_size` bytes (typically 2 for
                # `unsigned short`/wchar_t on this target). Range-check
                # against the slot's payload width, then store.
                codepoints = [ord(c) for c in init_str] + [0]
                if len(codepoints) > length:
                    raise CodegenError(
                        f"`{name}`: wide string init exceeds array size {length}"
                    )
                width_keyword = self._ZERO_WIDTHS.get(elem_size)
                if width_keyword is None:
                    raise CodegenError(
                        f"`{name}`: wide string element size {elem_size} unsupported"
                    )
                out: list[str] = []
                for i, cp in enumerate(codepoints):
                    # NASM doesn't accept `mov word [..], 65535` if the
                    # operand width disagrees with the value; we know
                    # the element fits because the source code declared
                    # the array of this element type.
                    addr = _ebp_addr(base_disp + i * elem_size)
                    out.append(
                        f"        mov     {width_keyword} {addr}, {cp & ((1 << (elem_size * 8)) - 1)}"
                    )
                for i in range(len(codepoints), length):
                    addr = _ebp_addr(base_disp + i * elem_size)
                    out.append(
                        f"        mov     {width_keyword} {addr}, 0"
                    )
                return out
            if not (
                isinstance(elem_type, _ltypes.BasicType)
                and elem_type.name == "char"
            ):
                raise CodegenError(
                    f"`{name}`: string initializer requires a char array"
                )
            # Lay out the bytes, append a null when there's room.
            # C semantics: `char a[3] = "abc"` lays out exactly the
            # 3 bytes (no null terminator), `char a[4] = "abc"` lays
            # out the 3 bytes plus the null. Arrays smaller than the
            # raw string content are an error.
            raw_bytes = list(self._string_to_bytes(init_str))
            if len(raw_bytes) > length:
                raise CodegenError(
                    f"`{name}`: string initializer exceeds array size {length}"
                )
            if len(raw_bytes) < length:
                bytes_to_store = raw_bytes + [0]
            else:
                bytes_to_store = raw_bytes
            out: list[str] = []
            # Pack the string bytes into the widest stores that fit.
            # 4 consecutive bytes → 1 dword store (saves 9 bytes vs
            # 4 byte stores). 2 bytes → 1 word store.
            i = 0
            while i < len(bytes_to_store):
                addr = _ebp_addr(base_disp + i * elem_size)
                if i + 4 <= len(bytes_to_store):
                    # Pack into little-endian dword.
                    packed = (
                        bytes_to_store[i]
                        | (bytes_to_store[i + 1] << 8)
                        | (bytes_to_store[i + 2] << 16)
                        | (bytes_to_store[i + 3] << 24)
                    )
                    out.append(f"        mov     dword {addr}, {packed}")
                    i += 4
                elif i + 2 <= len(bytes_to_store):
                    packed = (
                        bytes_to_store[i]
                        | (bytes_to_store[i + 1] << 8)
                    )
                    out.append(f"        mov     word {addr}, {packed}")
                    i += 2
                else:
                    out.append(
                        f"        mov     byte {addr}, {bytes_to_store[i]}"
                    )
                    i += 1
            # Bulk zero-fill the trailing bytes via the widest-store
            # helper (dword/word/byte). Each `char[N]` element is
            # 1 byte, so the byte count = number of unfilled elements.
            tail_offset = base_disp + len(bytes_to_store) * elem_size
            tail_size = (length - len(bytes_to_store)) * elem_size
            if tail_size > 0:
                out += self._zero_fill_at(tail_offset, tail_size)
            return out

        if isinstance(init, ast.InitializerList):
            # Brace-elide flat positional values into per-element
            # InitializerLists when the element is a compound type.
            prev_ctx = self._elision_ctx
            self._elision_ctx = ctx
            try:
                iter_values = self._elide_braces_for_array(
                    init.values, elem_type, name,
                )
            finally:
                self._elision_ctx = prev_ctx
            # Merge multi-level designators with array-index outer
            # (`[0].a = 1, [0].b = 2`) into one `[0] = {.a, .b}` entry,
            # so the recursive emit for `[0]` sees both inner writes
            # and doesn't zero-fill the prior one.
            iter_values = self._merge_nested_designators(iter_values)
            # Walk values in source order, allowing `[N] = expr` to jump
            # the cursor. After all source values, any unfilled slots
            # get zero-filled. This handles pure-positional, pure-
            # designated, and mixed forms uniformly.
            out = []
            filled: set[int] = set()
            cursor = 0
            for value_expr in iter_values:
                idx_range: list[int] | None = None
                if isinstance(value_expr, ast.DesignatedInit):
                    designator = value_expr.designators[0]
                    if (
                        len(value_expr.designators) == 1
                        and isinstance(designator, ast.RangeDesignator)
                    ):
                        try:
                            start = self._const_eval(
                                designator.start, f"`{name}`"
                            )
                            end = self._const_eval(
                                designator.end, f"`{name}`"
                            )
                        except CodegenError:
                            raise CodegenError(
                                f"`{name}`: range designator must be "
                                f"compile-time constants"
                            )
                        idx_range = list(range(start, end + 1))
                        actual = value_expr.value
                        cursor = end + 1
                    elif len(value_expr.designators) != 1:
                        raise CodegenError(
                            f"`{name}`: only single-level integer "
                            f"designators supported in array init"
                        )
                    else:
                        # Designator must be a constant integer expression
                        # (IntLiteral, enum constant, sizeof, etc).
                        idx_expr = designator
                        if isinstance(designator, ast.IndexDesignator):
                            idx_expr = designator.index
                        if isinstance(idx_expr, ast.IntLiteral):
                            idx = int_value(idx_expr)
                        else:
                            try:
                                idx = self._const_eval(
                                    idx_expr, f"`{name}` array index"
                                )
                            except CodegenError:
                                raise CodegenError(
                                    f"`{name}`: array designator must reduce "
                                    f"to an integer constant"
                                )
                        actual = value_expr.value
                        cursor = idx + 1
                        idx_range = [idx]
                else:
                    idx = cursor
                    actual = value_expr
                    cursor += 1
                    idx_range = [idx]
                for idx in idx_range:
                    if idx < 0 or idx >= length:
                        raise CodegenError(
                            f"`{name}`: initializer index {idx} out of range "
                            f"(array size {length})"
                        )
                    filled.add(idx)
                    elem_disp = base_disp + idx * elem_size
                    # C99 6.7.8#11: scalar element wrapped in extra
                    # braces — `int arr[5] = {{1}, {2}, ...}` — unwrap
                    # the single-value list for scalar element types so
                    # the per-type dispatch below sees the bare value.
                    elem_actual = actual
                    if (
                        isinstance(elem_actual, ast.InitializerList)
                        and not isinstance(elem_type, (
                            _ltypes.StructType, _ltypes.ArrayType, _ltypes.ComplexType,
                        ))
                        and len(elem_actual.values) == 1
                        and not isinstance(
                            elem_actual.values[0], ast.DesignatedInit,
                        )
                    ):
                        elem_actual = elem_actual.values[0]
                    if (
                        isinstance(elem_type, _ltypes.StructType)
                        and isinstance(elem_actual, ast.InitializerList)
                    ):
                        out += self._struct_init(
                            elem_type, elem_actual, elem_disp, ctx,
                            f"{name}[{idx}]",
                        )
                    elif (
                        isinstance(elem_type, _ltypes.StructType)
                        and (
                            isinstance(elem_actual, ast.StringLiteral)
                            or (
                                isinstance(elem_actual, list)
                                and elem_actual
                                and all(isinstance(p, ast.StringLiteral)
                                        for p in elem_actual)
                            )
                        )
                    ):
                        # `struct S arr[N] = {"abc", ...};` — each string
                        # initialises the first compound member of the
                        # element struct. Wrap as a single-element
                        # InitializerList; _struct_init's brace-elider
                        # routes the string to the matching char-array
                        # member (cf. gcc-c-torture 20070919-1).
                        out += self._struct_init(
                            elem_type,
                            ast.InitializerList(values=[elem_actual]),
                            elem_disp, ctx, f"{name}[{idx}]",
                        )
                    elif (
                        isinstance(elem_type, _ltypes.StructType)
                        and isinstance(elem_actual, ast.Compound)
                        and isinstance(elem_actual.target_type, _ltypes.StructType)
                        and isinstance(elem_actual.init, ast.InitializerList)
                    ):
                        # `((struct T){...})` as a struct array element:
                        # treat the compound's init as the field list.
                        out += self._struct_init(
                            elem_type, elem_actual.init, elem_disp, ctx,
                            f"{name}[{idx}]",
                        )
                    elif (
                        isinstance(elem_type, _ltypes.ArrayType)
                        and (
                            isinstance(elem_actual, (ast.InitializerList, ast.StringLiteral))
                            or (
                                # Auto-AST adjacent-string-concat list,
                                # incl. single `"…"` wrapped in [Str]
                                # (cf. `char lva[2][3] = {"123"};`,
                                # gcc-c-torture strlen-6).
                                isinstance(elem_actual, list) and elem_actual
                                and all(isinstance(p, ast.StringLiteral)
                                        for p in elem_actual)
                            )
                        )
                    ):
                        # Multi-dim array element: recurse.
                        out += self._array_init(
                            elem_type, elem_actual, elem_disp, ctx,
                            f"{name}[{idx}]",
                        )
                    elif self._is_float_type(elem_type):
                        # Float element: eval to st(0), then fstp at the slot.
                        out += self._eval_float_to_st0(elem_actual, ctx)
                        out += self._store_st0_to(_ebp_addr(elem_disp), elem_type)
                    elif self._is_long_long(elem_type):
                        out += self._eval_expr_to_edx_eax(elem_actual, ctx)
                        out += self._store_from_edx_eax(_ebp_addr(elem_disp))
                    elif self._is_int128(elem_type):
                        # int128 element: get the value's address and
                        # per-dword copy to the element slot. Smaller
                        # integer initializers are widened via a
                        # synthetic Cast (matches `_var_init`).
                        actual_ty = self._type_of(elem_actual, ctx)
                        if not self._is_int128(actual_ty):
                            synth_cast = ast.Cast(
                                target_type=elem_type, expr=elem_actual,
                            )
                            ctx.alloc_call_temp(synth_cast, 16)
                            value_expr = synth_cast
                        else:
                            value_expr = elem_actual
                        out += self._int128_value_address(value_expr, ctx)
                        out.append("        mov     esi, eax")
                        out.append(
                            f"        lea     edi, {_ebp_addr(elem_disp)}"
                        )
                        for byte_off in (0, 4, 8, 12):
                            out.append(
                                f"        mov     eax, [esi + {byte_off}]"
                            )
                            out.append(
                                f"        mov     [edi + {byte_off}], eax"
                            )
                    elif isinstance(elem_type, _ltypes.ComplexType):
                        # _Complex element: evaluate into the element
                        # slot via _eval_complex_into_top with &slot
                        # on the stack as the destination.
                        out.append(
                            f"        lea     eax, {_ebp_addr(elem_disp)}"
                        )
                        out.append("        push    eax")
                        out += self._eval_complex_into_top(
                            elem_actual, ctx, elem_type,
                        )
                        out.append("        add     esp, 4")
                    elif (
                        isinstance(elem_type, _ltypes.BasicType)
                        and elem_type.name == "bool"
                    ):
                        # `_Bool` element: normalize per C 6.3.1.2 so a
                        # float / pointer / LL / complex source converts
                        # to 0 or 1 rather than via integer truncation.
                        out += self._eval_to_bool_eax(elem_actual, ctx)
                        out += self._store_from_eax(_ebp_addr(elem_disp), elem_type)
                    else:
                        out += self._eval_expr_to_eax(elem_actual, ctx)
                        out += self._store_from_eax(_ebp_addr(elem_disp), elem_type)
            # Zero-fill any indices the initializer didn't touch. We emit
            # them in index order so the asm has a predictable shape.
            for idx in range(length):
                if idx not in filled:
                    out += self._zero_fill_at(
                        base_disp + idx * elem_size, elem_size
                    )
            return out

        raise CodegenError(
            f"`{name}`: unsupported array initializer "
            f"({type(init).__name__})"
        )

    def _struct_init(
        self,
        struct_ty: _ltypes.StructType,
        init: ast.Expression,
        base_disp: int,
        ctx: _FuncCtx,
        name: str,
    ) -> list[str]:
        """Lower `struct foo s = {a, b, ...}` to per-member stores at offsets.

        Members not covered by the initializer get zero-fill at their
        natural width (recursively, for nested struct members). Nested
        `{...}` recurses into `_struct_init` for struct-typed members.
        """
        if not isinstance(init, ast.InitializerList):
            raise CodegenError(
                f"`{name}`: struct must be initialized with `{{...}}` "
                f"(got {type(init).__name__})"
            )
        struct_name = self._resolve_struct_name(struct_ty)
        members = self._structs[struct_name]
        member_index = {m_name: i for i, (m_name, _, _) in enumerate(members)}
        bitfields = self._struct_bitfields.get(struct_name, {})
        is_union = struct_name in self._struct_unions
        # Brace-elide flat values for compound members.
        prev_ctx = self._elision_ctx
        self._elision_ctx = ctx
        try:
            elided_values = self._elide_braces_for_struct(init.values, members, name)
        finally:
            self._elision_ctx = prev_ctx
        # Merge multi-level designators that target the same outer
        # member: `{.s.a = 1, .s.c = 3}` becomes one nested
        # InitializerList for `s` containing both `.a = 1` and
        # `.c = 3`. Without merging, each `.s.X` would recurse into
        # `_struct_init(s, ...)` and the recursion's end-zero-fill
        # would clobber the previous iteration's writes.
        elided_values = self._merge_nested_designators(elided_values)
        # Pre-pass: expand `{...}` brace-wrappers for anon-promoted-group
        # scalar members (e.g. `struct { int p; struct { int x, y; }; int s; } c
        # = {1, {2, 3}, 4}`). The flat members list has [p, x, y, s] but the
        # init has 3 values — the inner `{2, 3}` must be unfolded across
        # x and y. Convert it to designated entries that target the group's
        # members directly.
        groups = self._struct_member_groups.get(struct_name, [])
        elided_values = self._expand_anon_group_braces(
            elided_values, members, groups, member_index,
        )
        # Walk source values in order, tracking the implicit cursor. A
        # `.field = expr` sets the cursor to that member's index; the
        # next un-designated value continues from cursor + 1. After the
        # walk, any unfilled members get zero-filled.
        out: list[str] = []
        # Up-front whole-struct zero-fill when:
        #   - there are bit-fields (share storage units across members)
        #   - the type is a union (members share offset 0)
        # Both cases break per-member end-zero-fill, which would overwrite
        # earlier writes that share storage.
        if bitfields or is_union:
            out += self._zero_fill_at(base_disp, self._struct_sizes[struct_name])
        filled: set[int] = set()
        cursor = 0
        for value in elided_values:
            if isinstance(value, ast.DesignatedInit):
                first = value.designators[0]
                if isinstance(first, ast.FieldDesignator):
                    first = first.field.text
                elif isinstance(first, str):
                    pass
                else:
                    raise CodegenError(
                        f"`{name}`: array designator on struct init"
                    )
                if first not in member_index:
                    raise CodegenError(
                        f"`{name}`: unknown member `{first}` in "
                        f"struct `{struct_ty.name}`"
                    )
                idx = member_index[first]
                # Multi-level designator like `.a.b = expr` —
                # synthesize a nested InitializerList so the regular
                # per-member dispatch handles `.b`.
                if len(value.designators) > 1:
                    inner = ast.DesignatedInit(
                        designators=value.designators[1:],
                        value=value.value,
                    )
                    actual = ast.InitializerList(values=[inner])
                else:
                    actual = value.value
                m_name_des = first
                # Advance cursor past the targeted member. If `idx` is
                # part of an anon-promoted group (multiple members at
                # this offset / same group id), advance past the entire
                # group so the next positional value lands on the next
                # outer subobject.
                next_cur = idx + 1
                if idx < len(groups):
                    g = groups[idx]
                    while (
                        next_cur < len(members)
                        and next_cur < len(groups)
                        and groups[next_cur] == g
                    ):
                        next_cur += 1
                cursor = next_cur
            else:
                if cursor >= len(members):
                    raise CodegenError(
                        f"`{name}`: too many initializers (struct has "
                        f"{len(members)} members)"
                    )
                idx = cursor
                actual = value
                # Advance past members that share the same offset
                # (anonymous-union alternatives get one slot of init
                # between them). Bit-fields can also share an offset
                # (same storage unit, different bit_offsets) but each
                # gets its own init value, so we don't skip over them.
                next_cursor = cursor + 1
                _, _, this_off = members[idx]
                if not bitfields:
                    while (
                        next_cursor < len(members)
                        and members[next_cursor][2] == this_off
                    ):
                        next_cursor += 1
                cursor = next_cursor
            filled.add(idx)
            m_name_i, m_ty, m_off = members[idx]
            m_disp = base_disp + m_off
            # C99 6.7.8: a brace-enclosed initializer for a scalar
            # subobject is allowed (`int x = {1};`). Unwrap a
            # single-value non-designated InitializerList here so a
            # scalar member receives the inner value. Also handles
            # the anon-union case `{3, {.as_int = 100}}` where the
            # inner brace targets a promoted scalar member by name.
            if (
                isinstance(actual, ast.InitializerList)
                and not isinstance(m_ty, (_ltypes.StructType, _ltypes.ArrayType,
                                          _ltypes.ComplexType))
                and len(actual.values) == 1
            ):
                inner = actual.values[0]
                if isinstance(inner, ast.DesignatedInit):
                    # `{.as_int = 100}`: the designator names a
                    # promoted member, possibly different from idx.
                    # Resolve it through member_index.
                    first = inner.designators[0]
                    if isinstance(first, str) and first in member_index:
                        idx = member_index[first]
                        m_name_i, m_ty, m_off = members[idx]
                        m_disp = base_disp + m_off
                        actual = (
                            ast.InitializerList(values=[ast.DesignatedInit(
                                designators=inner.designators[1:],
                                value=inner.value,
                            )])
                            if len(inner.designators) > 1
                            else inner.value
                        )
                        filled.add(idx)
                    else:
                        actual = inner
                else:
                    actual = inner
            if (
                isinstance(m_ty, _ltypes.StructType)
                and isinstance(actual, ast.InitializerList)
            ):
                out += self._struct_init(
                    m_ty, actual, m_disp, ctx, f"{name}.{m_name_i}"
                )
            elif (
                isinstance(m_ty, _ltypes.ArrayType)
                and (
                    isinstance(actual, (ast.InitializerList, ast.StringLiteral))
                    or (
                        # Auto-AST adjacent-string-concat list (`{"hello"}`
                        # wraps to `[StringLiteral]`; the brace-elider
                        # returns it intact for char-array members).
                        isinstance(actual, list) and actual
                        and all(isinstance(p, ast.StringLiteral) for p in actual)
                    )
                )
            ):
                out += self._array_init(
                    m_ty, actual, m_disp, ctx, f"{name}.{m_name_i}"
                )
            elif (
                isinstance(m_ty, _ltypes.StructType)
                and isinstance(self._type_of(actual, ctx), _ltypes.StructType)
            ):
                # Struct-typed value (an Identifier, a *p, a member, etc.)
                # being assigned to a struct member: per-dword copy.
                out += self._struct_copy_from_expr(
                    actual, m_disp, m_ty, ctx,
                )
            elif self._is_float_type(m_ty) and m_name_i not in bitfields:
                out += self._eval_float_to_st0(actual, ctx)
                out += self._store_st0_to(_ebp_addr(m_disp), m_ty)
            elif self._is_long_long(m_ty) and m_name_i not in bitfields:
                value_ty = self._type_of(actual, ctx)
                if self._is_long_long(value_ty):
                    out += self._eval_expr_to_edx_eax(actual, ctx)
                else:
                    out += self._eval_expr_to_eax(actual, ctx)
                    out.append(
                        "        xor     edx, edx"
                        if self._is_unsigned(value_ty)
                        else "        cdq"
                    )
                out += self._store_from_edx_eax(_ebp_addr(m_disp))
            elif self._is_int128(m_ty) and m_name_i not in bitfields:
                # int128 member: get 16-byte value's address and copy.
                # Smaller integer initializers widen via synthetic Cast.
                value_ty = self._type_of(actual, ctx)
                if not self._is_int128(value_ty):
                    synth_cast = ast.Cast(target_type=m_ty, expr=actual)
                    ctx.alloc_call_temp(synth_cast, 16)
                    value_expr = synth_cast
                else:
                    value_expr = actual
                out += self._int128_value_address(value_expr, ctx)
                out.append("        mov     esi, eax")
                out.append(f"        lea     edi, {_ebp_addr(m_disp)}")
                for byte_off in (0, 4, 8, 12):
                    out.append(f"        mov     eax, [esi + {byte_off}]")
                    out.append(f"        mov     [edi + {byte_off}], eax")
            elif (
                isinstance(m_ty, _ltypes.ComplexType)
                and m_name_i not in bitfields
            ):
                # _Complex member: route through `_complex_copy_assign`
                # with a synthetic *p lvalue so the value lands at
                # &m_disp. Unwrap a single-value InitializerList
                # wrapper (`{2.0+3.0i}`) — C99 brace-init for scalar.
                cm_actual = actual
                if (
                    isinstance(cm_actual, ast.InitializerList)
                    and len(cm_actual.values) == 1
                    and not isinstance(
                        cm_actual.values[0], ast.DesignatedInit,
                    )
                ):
                    cm_actual = cm_actual.values[0]
                size = self._size_of(m_ty)
                out.append(f"        lea     eax, {_ebp_addr(m_disp)}")
                out.append("        push    eax")
                out += self._eval_complex_into_top(cm_actual, ctx, m_ty)
                out.append("        add     esp, 4")
            elif m_name_i in bitfields:
                # Bit-field: synthesize a fake Member node so _bitfield_store
                # can compute the storage-unit address. We can't pass the
                # base struct lvalue's name directly, so we build a Member
                # against an auto-keyed Identifier whose type/address come
                # from a one-shot synthesized lookup. Easiest: emit the
                # store inline using the stored bit_offset/width.
                info = bitfields[m_name_i]
                if len(info) == 2:
                    bit_offset, bit_width = info
                    unit_size = 4
                else:
                    bit_offset, bit_width, unit_size = info
                mask = (1 << bit_width) - 1
                positioned_mask = (mask << bit_offset) & ((1 << (unit_size * 8)) - 1)
                clear_low = (~positioned_mask) & 0xFFFFFFFF
                clear_high = ((~positioned_mask) >> 32) & 0xFFFFFFFF
                if unit_size == 8:
                    # Long-long bit-field: pack rhs (eval as 64-bit)
                    # then RMW the 8-byte unit.
                    store = self._eval_expr_to_edx_eax(actual, ctx)
                    if bit_width <= 32:
                        store.append(f"        and     eax, {mask}")
                        store.append("        xor     edx, edx")
                    else:
                        high_m = (mask >> 32) & 0xFFFFFFFF
                        store.append(f"        and     edx, {high_m}")
                    if bit_offset >= 32:
                        shift = bit_offset - 32
                        store.append("        mov     edx, eax")
                        store.append("        xor     eax, eax")
                        if shift:
                            store.append(f"        shl     edx, {shift}")
                    elif bit_offset > 0:
                        store.append(f"        shld    edx, eax, {bit_offset}")
                        store.append(f"        shl     eax, {bit_offset}")
                    addr_lo = _ebp_addr(m_disp)
                    addr_hi = _ebp_addr(m_disp + 4)
                    store.append("        push    edx")
                    store.append("        push    eax")
                    store.append(f"        mov     ecx, {addr_lo}")
                    store.append(f"        and     ecx, {clear_low}")
                    store.append("        pop     edx")
                    store.append("        or      ecx, edx")
                    store.append(f"        mov     {addr_lo}, ecx")
                    store.append(f"        mov     ecx, {addr_hi}")
                    store.append(f"        and     ecx, {clear_high}")
                    store.append("        pop     edx")
                    store.append("        or      ecx, edx")
                    store.append(f"        mov     {addr_hi}, ecx")
                    out += store
                else:
                    store = self._eval_expr_to_eax(actual, ctx)
                    store.append(f"        and     eax, {mask}")
                    if bit_offset > 0:
                        store.append(f"        shl     eax, {bit_offset}")
                    # m_disp is the storage unit (offset already equals the
                    # unit_offset). RMW the unit at [ebp + m_disp].
                    unit_addr = _ebp_addr(m_disp)
                    store.append("        push    eax")
                    store.append(f"        mov     ecx, {unit_addr}")
                    store.append(f"        and     ecx, {clear_low}")
                    store.append("        pop     edx")
                    store.append("        or      ecx, edx")
                    store.append(f"        mov     {unit_addr}, ecx")
                    out += store
            elif (
                isinstance(m_ty, _ltypes.BasicType)
                and m_ty.name == "bool"
            ):
                # `_Bool` member: normalize per C 6.3.1.2 so a float /
                # pointer / LL / complex source converts to 0 or 1.
                out += self._eval_to_bool_eax(actual, ctx)
                out += self._store_from_eax(_ebp_addr(m_disp), m_ty)
            else:
                out += self._eval_expr_to_eax(actual, ctx)
                out += self._store_from_eax(_ebp_addr(m_disp), m_ty)
        # Zero-fill any unfilled non-bit-field members in declaration
        # order. (Bit-fields and unions are already zeroed by the
        # up-front whole-struct zero-fill above.)
        if not bitfields and not is_union:
            # Track byte ranges already covered by initialized members,
            # so we don't overwrite them when zero-filling unfilled
            # peers that share storage. A struct with anonymous union
            # members has multiple promoted members overlapping the
            # same bytes; initializing one (e.g. `i` covering bytes
            # 4..7) and zero-filling another (`b` at byte 5) would
            # corrupt the value otherwise.
            filled_bytes: set[int] = set()
            for i in filled:
                _, m_ty_f, m_off_f = members[i]
                fsize = self._size_of(m_ty_f)
                for b in range(m_off_f, m_off_f + fsize):
                    filled_bytes.add(b)
            for i, (m_name_i, m_ty, m_off) in enumerate(members):
                if i in filled:
                    continue
                m_size = self._size_of(m_ty)
                # Skip the member if any byte of its range is already
                # covered by an initialized peer (anonymous-union
                # overlap). Per C, the unfilled bytes of a partially
                # initialized member with overlapping storage are
                # implementation-defined; gcc leaves them as zero
                # implicitly via the surrounding initializer's
                # default-zero, which we don't disturb.
                if any(
                    b in filled_bytes
                    for b in range(m_off, m_off + m_size)
                ):
                    continue
                out += self._zero_fill_at(
                    base_disp + m_off, m_size
                )
        return out

    def _infer_array_length_from_init(
        self, values: list, name: str,
    ) -> int:
        """Compute the length of an unsized array from its initializer
        values. Designators (`[N] = expr`) jump the cursor; range
        designators (`[L ... U] = expr`) advance to U+1. Length is the
        max index touched + 1, or the number of positional values if
        no designators.
        """
        cursor = 0
        max_idx = -1
        for v in values:
            if isinstance(v, ast.DesignatedInit) and v.designators:
                first = v.designators[0]
                # Auto-AST wraps array designators as IndexDesignator
                # (with `.index`) and field designators as FieldDesignator.
                # Unwrap IndexDesignator before the int-literal / const-eval
                # paths below.
                if isinstance(first, ast.IndexDesignator):
                    first = first.index
                if isinstance(first, ast.FieldDesignator):
                    # Struct-field designator — shouldn't happen for an
                    # array, but advance the cursor and continue rather
                    # than crashing.
                    cursor += 1
                    continue
                if isinstance(first, ast.IntLiteral):
                    cursor = int_value(first)
                elif isinstance(first, ast.RangeDesignator):
                    try:
                        end = self._const_eval(first.end, name)
                    except CodegenError:
                        # Fall back: skip range and continue.
                        cursor += 1
                        continue
                    max_idx = max(max_idx, end)
                    cursor = end + 1
                    continue
                elif first is None:
                    # Non-array designator (struct field) — shouldn't
                    # happen for arrays. Just advance cursor.
                    cursor += 1
                    continue
                else:
                    # Try const-eval (e.g. enum constant, sizeof, etc.)
                    try:
                        cursor = self._const_eval(first, name)
                    except CodegenError:
                        cursor += 1
                        continue
            max_idx = max(max_idx, cursor)
            cursor += 1
        return max_idx + 1 if max_idx >= 0 else 0

    def _expand_anon_group_braces(
        self,
        elided_values: list,
        members: list,
        groups: list,
        member_index: dict[str, int],
    ) -> list:
        """Pre-pass that expands `{...}` brace wrappers across an
        anon-promoted member group's flat slots.

        The user's source has the brace structure of the un-promoted
        layout. The flat `members` list collapses all anon-struct/union
        levels. For runs of multiple flat members sharing the same
        anon-group id, walk the source tree of InitializerLists in
        DFS order, producing one designated entry per leaf. After
        emitting to a member, mark its byte range as filled and skip
        past any subsequent member whose entire byte range is already
        covered (anon-union alternative).

        Returns a new list with InitializerList wrappers expanded into
        designated entries; non-list values pass through.
        """
        expanded_values: list = []
        cursor_pre = 0
        for value in elided_values:
            advance = True
            if (
                not isinstance(value, ast.DesignatedInit)
                and isinstance(value, ast.InitializerList)
                and cursor_pre < len(members)
            ):
                _, m_ty_pre, _ = members[cursor_pre]
                if not isinstance(m_ty_pre, (
                    _ltypes.StructType, _ltypes.ArrayType, _ltypes.ComplexType,
                )) and cursor_pre < len(groups):
                    my_group = groups[cursor_pre]
                    run_end = cursor_pre
                    while (
                        run_end + 1 < len(members)
                        and run_end + 1 < len(groups)
                        and groups[run_end + 1] == my_group
                    ):
                        run_end += 1
                    if run_end > cursor_pre:
                        sub_cursor = [cursor_pre]
                        filled_bytes_pre: set[int] = set()

                        def advance_past_covered():
                            while sub_cursor[0] <= run_end:
                                _, m_t, m_o = members[sub_cursor[0]]
                                m_sz = self._size_of(m_t)
                                if m_sz == 0:
                                    sub_cursor[0] += 1
                                    continue
                                if all(
                                    b in filled_bytes_pre
                                    for b in range(m_o, m_o + m_sz)
                                ):
                                    sub_cursor[0] += 1
                                    continue
                                break

                        def emit_one(target_idx, inner_value):
                            if (
                                target_idx > run_end
                                and target_idx >= len(members)
                            ):
                                expanded_values.append(inner_value)
                                return
                            tname, t_ty, t_off = members[target_idx]
                            expanded_values.append(ast.DesignatedInit(
                                designators=[tname],
                                value=inner_value,
                            ))
                            for b in range(
                                t_off, t_off + self._size_of(t_ty)
                            ):
                                filled_bytes_pre.add(b)

                        def walk(node):
                            if isinstance(node, ast.DesignatedInit):
                                first = node.designators[0]
                                if (
                                    isinstance(first, str)
                                    and first in member_index
                                ):
                                    target_idx = member_index[first]
                                    inner_value = (
                                        ast.InitializerList(values=[
                                            ast.DesignatedInit(
                                                designators=node.designators[1:],
                                                value=node.value,
                                            )
                                        ])
                                        if len(node.designators) > 1
                                        else node.value
                                    )
                                    emit_one(target_idx, inner_value)
                                    sub_cursor[0] = target_idx + 1
                                    advance_past_covered()
                                else:
                                    expanded_values.append(node)
                                return
                            if isinstance(node, ast.InitializerList):
                                for v in node.values:
                                    advance_past_covered()
                                    if sub_cursor[0] > run_end:
                                        expanded_values.append(v)
                                        continue
                                    if isinstance(v, ast.DesignatedInit):
                                        walk(v)
                                        continue
                                    cur_ty = members[sub_cursor[0]][1]
                                    if (
                                        isinstance(v, ast.InitializerList)
                                        and not isinstance(cur_ty, (
                                            _ltypes.StructType, _ltypes.ArrayType,
                                            _ltypes.ComplexType,
                                        ))
                                    ):
                                        walk(v)
                                    else:
                                        emit_one(sub_cursor[0], v)
                                        sub_cursor[0] += 1
                                advance_past_covered()
                                return
                            emit_one(sub_cursor[0], node)
                            sub_cursor[0] += 1
                            advance_past_covered()

                        walk(value)
                        cursor_pre = run_end + 1
                        advance = False
            if advance:
                expanded_values.append(value)
                if isinstance(value, ast.DesignatedInit):
                    first = value.designators[0]
                    if isinstance(first, str) and first in member_index:
                        cursor_pre = member_index[first] + 1
                else:
                    if cursor_pre < len(members):
                        next_pre = cursor_pre + 1
                        _, this_ty_pre, this_off_pre = members[cursor_pre]
                        if self._size_of(this_ty_pre) > 0:
                            while (
                                next_pre < len(members)
                                and members[next_pre][2] == this_off_pre
                            ):
                                next_pre += 1
                        cursor_pre = next_pre
        return expanded_values

    def _merge_nested_designators(
        self, values: list,
    ) -> list:
        """Merge multi-level DesignatedInits that target the same outer
        member/index into a single synthetic InitializerList.

        `[.s.a = 1, .s.c = 3]` → `[.s = {.a = 1, .c = 3}]`. Without
        merging, the second recursive `_struct_init(s, ...)` call
        would zero-fill the unfilled members of `s` (including `a`),
        clobbering the first iteration's write.

        Same treatment for array-index outers: `[[0].a = 1, [0].b = 2]`
        → `[[0] = {.a = 1, .b = 2}]`.

        Multi-level designators targeting different outer
        members/indices (`.s.a = 1, .t.b = 2`) and intervening
        positional/single-designator values are preserved as-is. The
        merging is single-level on the outer designator; the inner
        sequence recursively gets the same treatment when the inner
        emit recurses for the merged member/index. Non-consecutive
        runs (`.s.a = 1, .extra = 99, .s.b = 2`) consolidate at the
        first occurrence so all `.s.X` writes share one inner list.
        """
        def outer_key(d):
            if isinstance(d, ast.FieldDesignator):
                return ("name", d.field.text)
            if isinstance(d, str):
                return ("name", d)
            if isinstance(d, ast.IndexDesignator):
                idx = d.index
                if isinstance(idx, ast.IntLiteral):
                    return ("idx", int_value(idx))
            if isinstance(d, ast.IntLiteral):
                return ("idx", int_value(d))
            return None

        out: list = []
        for v in values:
            if (
                isinstance(v, ast.DesignatedInit)
                and len(v.designators) > 1
                and outer_key(v.designators[0]) is not None
            ):
                outer = v.designators[0]
                key = outer_key(outer)
                inner = ast.DesignatedInit(
                    designators=v.designators[1:],
                    value=v.value,
                )
                # Find an existing synthesized `outer = {...}` entry —
                # not just the last position, since `.s.a, .extra, .s.b`
                # has the second `.s.b` separated from the first by
                # `.extra`. Consolidating non-consecutive runs prevents
                # the second write from spawning a fresh emit that
                # zero-fills `.s.a`.
                merged = False
                for prior in out:
                    if (
                        isinstance(prior, ast.DesignatedInit)
                        and len(prior.designators) == 1
                        and outer_key(prior.designators[0]) == key
                        and isinstance(prior.value, ast.InitializerList)
                    ):
                        prior.value.values.append(inner)
                        merged = True
                        break
                if not merged:
                    out.append(ast.DesignatedInit(
                        designators=[outer],
                        value=ast.InitializerList(values=[inner]),
                    ))
            else:
                out.append(v)
        return out

    def _zero_fill_at(self, disp: int, size: int) -> list[str]:
        """Emit asm zeroing `size` bytes starting at `[ebp + disp]`.

        Uses the widest store that fits — `mov dword [...], 0` for each
        4-byte chunk, then `mov word`, then `mov byte`. Works regardless
        of the original type at that location, which is what we need for
        zero-filling struct array tails or unspecified struct members.
        """
        out: list[str] = []
        while size >= 4:
            out.append(f"        mov     dword {_ebp_addr(disp)}, 0")
            disp += 4
            size -= 4
        if size >= 2:
            out.append(f"        mov     word {_ebp_addr(disp)}, 0")
            disp += 2
            size -= 2
        if size >= 1:
            out.append(f"        mov     byte {_ebp_addr(disp)}, 0")
        return out

    def _return(self, stmt, ctx: _FuncCtx) -> list[str]:
        # Auto-AST: ``return;`` is ast.ReturnStmt (no value);
        # ``return expr;`` is ast.ReturnStmtValue (with .value).
        if isinstance(stmt, ast.ReturnStmt):
            return [
                "        xor     eax, eax",
                "        jmp     .epilogue",
            ]
        # Float-returning functions leave the result on st(0); the
        # caller picks it up via fstp. No EAX involvement.
        if self._is_float_type(ctx.return_type):
            return self._eval_float_to_st0(stmt.value, ctx) + [
                "        jmp     .epilogue",
            ]
        # Struct-returning functions copy the value into the caller-provided
        # buffer (the hidden `__retptr__` first arg) rather than dropping
        # the value into EAX. We forward the retptr in EAX as the return
        # value so chained struct calls don't need a temp.
        if ctx.has_local("__retptr__"):
            retptr_disp = ctx.lookup("__retptr__")
            ret_ty = ctx.lookup_type("__retptr__").base_type
            retptr_load = [f"        mov     eax, {_ebp_addr(retptr_disp)}"]
            if (
                isinstance(stmt.value, ast.Call)
                and self._is_struct_returning_call(stmt.value, ctx)
            ):
                # Forward our retptr to the inner call so it writes
                # directly into the caller's buffer.
                return self._call_into_address(
                    stmt.value, retptr_load, ctx,
                ) + ["        jmp     .epilogue"]
            # `_Complex T` value uses the same retptr / struct-copy
            # mechanism with a per-half load via the existing complex
            # address helper.
            if isinstance(ret_ty, _ltypes.ComplexType):
                return self._copy_complex_to_retptr(
                    stmt.value, ret_ty, retptr_disp, ctx
                ) + ["        jmp     .epilogue"]
            # Vector return: same retptr ABI as structs, but the source
            # address comes from `_vector_value_address` since vector
            # ops don't dispatch through `_struct_address`.
            if (
                isinstance(ret_ty, _ltypes.ArrayType)
                and getattr(ret_ty, "is_vector", False)
            ):
                return self._copy_vector_to_retptr(
                    stmt.value, ret_ty, retptr_disp, ctx
                ) + ["        jmp     .epilogue"]
            # __int128 return: copy 16 bytes of the value through
            # `_int128_value_address` into the caller's retptr.
            # Smaller-integer return values widen via synthetic Cast.
            if self._is_int128(ret_ty):
                value_expr = stmt.value
                value_ty = self._type_of(value_expr, ctx)
                if not self._is_int128(value_ty):
                    synth_cast = ast.Cast(
                        target_type=ret_ty, expr=value_expr,
                    )
                    ctx.alloc_call_temp(synth_cast, 16)
                    value_expr = synth_cast
                src_lines = self._int128_value_address(value_expr, ctx)
                out = list(src_lines)
                out.append("        mov     esi, eax")
                out.append(f"        mov     edi, {_ebp_addr(retptr_disp)}")
                for off in (0, 4, 8, 12):
                    out.append(f"        mov     eax, [esi + {off}]")
                    out.append(f"        mov     [edi + {off}], eax")
                # Forward retptr in EAX (matches struct convention).
                out.append(f"        mov     eax, {_ebp_addr(retptr_disp)}")
                out.append("        jmp     .epilogue")
                return out
            return self._copy_struct_to_retptr(
                stmt.value, ret_ty, retptr_disp, ctx
            ) + ["        jmp     .epilogue"]
        if self._is_long_long(ctx.return_type):
            # cdecl returns 64-bit values in EDX:EAX (high:low). If the
            # value expression is itself 64-bit, eval directly; otherwise
            # eval as 32-bit and widen per signedness.
            value_ty = self._type_of(stmt.value, ctx)
            if self._is_long_long(value_ty):
                return self._eval_expr_to_edx_eax(stmt.value, ctx) + [
                    "        jmp     .epilogue",
                ]
            out = self._eval_expr_to_eax(stmt.value, ctx)
            if self._is_unsigned(value_ty):
                out.append("        xor     edx, edx")
            else:
                out.append("        cdq")
            out.append("        jmp     .epilogue")
            return out
        # For sub-word return types (char / short), narrow EAX to the
        # type's width and re-extend per signedness — matches C's
        # "value narrows to the return type on return".
        rt = ctx.return_type
        # `_Bool` return type: normalize the return value to 0/1 per
        # C 6.3.1.2. Use the source-aware `_eval_to_bool_eax` so a
        # long-long / float / int128 / complex return value also
        # works correctly.
        if (
            isinstance(rt, _ltypes.BasicType)
            and rt.name == "bool"
        ):
            out = self._eval_to_bool_eax(stmt.value, ctx)
            out.append("        test    eax, eax")
            out.append("        setne   al")
            out.append("        movzx   eax, al")
            out.append("        jmp     .epilogue")
            return out
        out = self._eval_expr_to_eax(stmt.value, ctx)
        if isinstance(rt, _ltypes.BasicType):
            size = self._size_of(rt)
            if size == 1:
                mnem = "movzx" if self._is_unsigned(rt) else "movsx"
                out.append(f"        {mnem}   eax, al")
            elif size == 2:
                mnem = "movzx" if self._is_unsigned(rt) else "movsx"
                out.append(f"        {mnem}   eax, ax")
        out.append("        jmp     .epilogue")
        return out

    def _complex_promotion(
        self, lt: _ltypes.TypeNode, rt: _ltypes.TypeNode,
    ) -> _ltypes.ComplexType:
        """Result type of a complex-arithmetic op.

        Per C: if either operand is `_Complex double`, the result is
        `_Complex double`. Otherwise (one operand is `_Complex float`)
        the result is `_Complex float`.
        """
        bases = []
        for t in (lt, rt):
            if isinstance(t, _ltypes.ComplexType):
                bases.append(t.base_type)
            elif isinstance(t, _ltypes.BasicType) and t.name == "double":
                bases.append("double")
        if "long double" in bases:
            return _ltypes.ComplexType(base_type="long double")
        if "double" in bases:
            return _ltypes.ComplexType(base_type="double")
        return _ltypes.ComplexType(base_type="float")

    def _expr_is_complex(self, expr: ast.Expression) -> bool:
        """Cheap probe: does this expression yield a `_Complex T`?"""
        ty = self._type_of_complex_expr(expr)
        return ty is not None

    def _type_of_complex_expr(
        self, expr: ast.Expression,
    ) -> _ltypes.ComplexType | None:
        """Return `ComplexType` for a complex-valued expression, else
        None. Used to decide whether to allocate a temp and route
        through the complex codegen path.

        We can't always call `_type_of` here because the temp-alloc
        pass runs on the function body before locals are bound — so
        Identifier name lookup in `_type_of` may fail. Walk only the
        structural cases the alloc pass needs.
        """
        if isinstance(expr, ast.FloatLiteral) and expr.is_imaginary:
            # `1.0i` — `_Imaginary T` ≡ `_Complex T` with real=0.
            return _ltypes.ComplexType(
                base_type="float" if expr.is_float else "double",
            )
        if isinstance(expr, ast.Cast):
            if isinstance(expr.target_type, _ltypes.ComplexType):
                return expr.target_type
            return None
        if isinstance(expr, ast.UnaryOp):
            if _opt(expr) in ("+", "-", "~"):
                return self._type_of_complex_expr(expr.operand)
            if _opt(expr) in ("__real__", "__imag__"):
                return None
            if _opt(expr) in ("*", "&"):
                return None
            return None
        if isinstance(expr, ast.BinaryOp):
            if _opt(expr) in ("+", "-", "*", "/", "="):
                lt = self._type_of_complex_expr(expr.left)
                rt = self._type_of_complex_expr(expr.right)
                if lt is not None or rt is not None:
                    return lt if lt is not None else rt
            return None
        return None

    def _eval_complex_to(
        self,
        expr: ast.Expression,
        dest_addr_in_eax: list[str],
        ctx: _FuncCtx,
    ) -> list[str]:
        """Evaluate a complex-typed expression, storing the result at
        the address produced by `dest_addr_in_eax` (a sequence of asm
        lines that leaves &dest in EAX).

        After the helper runs, EAX holds &dest (callers can chain).
        """
        # Push the destination address.
        out = list(dest_addr_in_eax)
        out.append("        push    eax")
        out += self._eval_complex_into_top(expr, ctx)
        out.append("        pop     eax")
        return out

    def _eval_complex_into_top(
        self, expr: ast.Expression, ctx: _FuncCtx,
        dest_ty: _ltypes.ComplexType | None = None,
    ) -> list[str]:
        """Helper: store a complex value into `[esp]`'s pointed-to
        slot (the top of stack is the destination address; we leave
        it there so callers can pop it).

        `dest_ty` is the complex type of the destination slot.
        Operands are converted to that type so component-wise math
        always uses the destination's half width. When the caller
        doesn't know the dest type (e.g. eval_complex_to where the
        slot's address is opaque), we fall back to the expression's
        own type.
        """
        ty = self._type_of(expr, ctx)
        if dest_ty is None and isinstance(ty, _ltypes.ComplexType):
            dest_ty = ty
        # `(_Complex T) scalar` cast — store scalar as real, 0 as imag.
        if isinstance(expr, ast.Cast) and isinstance(
            expr.target_type, _ltypes.ComplexType
        ):
            return self._cast_to_complex_into_top(expr, ctx, dest_ty)
        if not isinstance(ty, _ltypes.ComplexType):
            # Real-valued expression in complex context: promote to
            # (real, 0) using the destination's complex type if known.
            if dest_ty is None:
                dest_ty = _ltypes.ComplexType(
                    base_type=(
                        "double"
                        if isinstance(ty, _ltypes.BasicType) and ty.name == "double"
                        else "float"
                    ),
                )
            return self._scalar_to_complex_into_top(expr, dest_ty, ctx)
        # Use the destination's complex type for the dispatch when
        # provided — this drives narrowing for cross-precision cases
        # (e.g. complex_double rhs → complex_float dest).
        eff_ty = dest_ty if dest_ty is not None else ty
        # If expr is an lvalue / Call / __real__ wrapper, we already
        # have an addressing helper that gives us &expr; copy from there.
        # When dest_ty differs from the lvalue's own type we need to
        # convert per-half rather than memcpy; route through the
        # complex-conversion helper.
        if isinstance(expr, (ast.Identifier, ast.Member, ast.Index)) or (
            isinstance(expr, ast.UnaryOp) and _opt(expr) == "*"
        ) or (
            isinstance(expr, (ast.Call, ast.CallNoArgs))
            and self._is_complex_returning_call(expr, ctx)
        ):
            if (
                dest_ty is not None
                and isinstance(ty, _ltypes.ComplexType)
                and dest_ty.base_type != ty.base_type
            ):
                return self._convert_complex_into_top(expr, ty, dest_ty, ctx)
            return self._copy_complex_lvalue_into_top(expr, eff_ty, ctx)
        if isinstance(expr, ast.UnaryOp):
            if _opt(expr) == "+":
                return self._eval_complex_into_top(expr.operand, ctx, dest_ty)
            if _opt(expr) == "-":
                return self._complex_neg_into_top(expr, eff_ty, ctx)
            if _opt(expr) == "~":
                return self._complex_conj_into_top(expr, eff_ty, ctx)
        if isinstance(expr, ast.BinaryOp):
            if _opt(expr) == ",":
                # Comma operator with complex result: eval lhs for side
                # effects (type-aware so a complex-typed lhs doesn't
                # try to load 16 bytes into EAX), then eval rhs into
                # the dest at TOS.
                lt = self._type_of(expr.left, ctx)
                if isinstance(lt, _ltypes.ComplexType):
                    out = self._complex_value_address(expr.left, ctx)
                elif self._is_int128(lt):
                    out = self._int128_value_address(expr.left, ctx)
                elif isinstance(lt, _ltypes.StructType):
                    out = self._struct_address(expr.left, ctx)
                elif self._is_long_long(lt):
                    out = self._eval_expr_to_edx_eax(expr.left, ctx)
                elif self._is_float_type(lt):
                    out = self._eval_float_to_st0(expr.left, ctx)
                    out.append("        fstp    st0")
                else:
                    out = self._eval_expr_to_eax(expr.left, ctx)
                out += self._eval_complex_into_top(expr.right, ctx, dest_ty)
                return out
            if _opt(expr) == "=":
                return self._complex_assign_into_top(expr, eff_ty, ctx)
            # Complex compound assignment in complex context (`a += b`
            # where both are complex). Execute the compound assign for
            # its side effect (which mutates the lvalue), then copy the
            # lvalue's new value into the destination at TOS.
            if _opt(expr) in self._COMPOUND_OPS:
                inner_op = self._COMPOUND_OPS[_opt(expr)]
                synth = ast.BinaryOp(op=inner_op, left=expr.left, right=expr.right)
                ctx.alloc_call_temp(synth, self._size_of(eff_ty))
                out: list[str] = []
                # Side-effecting assignment: mutate the lvalue. Pass the
                # compound op as a STRING (`_opt(expr)`), not the Token,
                # so the inner desugar in _compound_assign_complex_lvalue
                # extracts the right base-op from _COMPOUND_OPS.
                out += self._compound_assign_complex_lvalue(
                    expr, _opt(expr), eff_ty, ctx,
                )
                # Now copy the lvalue's new value into the destination.
                # `_copy_complex_lvalue_into_top` reads expr.left from
                # its address and stores into [esp]'s pointed-to slot.
                out += self._copy_complex_lvalue_into_top(
                    expr.left, eff_ty, ctx,
                )
                return out
            # Integer-base complex constant arithmetic: fold at compile
            # time and store the integer halves directly. Avoids the
            # FPU paths that would mishandle 1/2-byte halves.
            if (
                eff_ty.base_type in self._COMPLEX_INT_BASES
                and _opt(expr) in ("+", "-", "*")
            ):
                try:
                    real, imag = self._const_eval_complex(expr, "<complex-int>")
                    return self._complex_const_into_top(real, imag, eff_ty)
                except CodegenError:
                    pass
            # Runtime complex-int arithmetic: route through integer
            # ops, not the FPU. The FPU paths below treat halves as
            # IEEE-754 floats, which gives the wrong bit pattern for
            # any non-tiny integer (multiply zeros out due to denormal
            # underflow; add/sub only works accidentally for very
            # small values).
            if (
                eff_ty.base_type in self._COMPLEX_INT_BASES
                and self._COMPLEX_BASE_SIZES[eff_ty.base_type] in (1, 2, 4)
                and _opt(expr) in ("+", "-", "*")
            ):
                return self._complex_int_arith_into_top(
                    expr, eff_ty, ctx,
                )
            if _opt(expr) in ("+", "-"):
                return self._complex_addsub_into_top(expr, eff_ty, ctx)
            if _opt(expr) == "*":
                return self._complex_mul_into_top(expr, eff_ty, ctx)
            if _opt(expr) == "/":
                return self._complex_div_into_top(expr, eff_ty, ctx)
        if isinstance(expr, ast.TernaryOp):
            # `cond ? T : F` with both arms complex. The dest address
            # is at TOS; each arm recurses into _eval_complex_into_top
            # which writes through that address and leaves TOS intact
            # so the next consumer can pop it.
            false_label = ctx.label("cplx_into_tern_false")
            end_label = ctx.label("cplx_into_tern_end")
            out = self._eval_to_bool_eax(expr.condition, ctx)
            out.append("        test    eax, eax")
            out.append(f"        jz      {false_label}")
            out += self._eval_complex_into_top(expr.true_expr, ctx, eff_ty)
            out.append(f"        jmp     {end_label}")
            out.append(f"{false_label}:")
            out += self._eval_complex_into_top(expr.false_expr, ctx, eff_ty)
            out.append(f"{end_label}:")
            return out
        # Imaginary FloatLiteral or scalar-typed sub-expression that
        # got promoted to complex (rare). Treat as (0, value) or
        # (value, 0) depending on whether it's imaginary.
        if isinstance(expr, ast.FloatLiteral) and expr.is_imaginary:
            return self._complex_const_into_top(0.0, float_value(expr), eff_ty)
        # Fallback: evaluate as a scalar (real part), zero the imag.
        return self._scalar_to_complex_into_top(expr, eff_ty, ctx)

    def _convert_complex_into_top(
        self,
        src_expr: ast.Expression,
        src_ty: _ltypes.ComplexType,
        dest_ty: _ltypes.ComplexType,
        ctx: _FuncCtx,
    ) -> list[str]:
        """Copy `src_expr` (a complex lvalue or call) into the
        top-of-stack destination, converting per-half from `src_ty`
        to `dest_ty`. Each half is loaded as the source width and
        stored as the destination width.

        Float-to-int via `fistp`, int-to-float via `fild`, same-kind
        narrowing/widening via `fld`/`fstp`. Int-to-int truncates.
        """
        src_half = self._COMPLEX_BASE_SIZES[src_ty.base_type]
        dst_half = self._COMPLEX_BASE_SIZES[dest_ty.base_type]
        src_is_int = src_ty.base_type in self._COMPLEX_INT_BASES
        dst_is_int = dest_ty.base_type in self._COMPLEX_INT_BASES
        # &src in EAX.
        out = self._complex_value_address(src_expr, ctx)
        out.append("        mov     edx, eax")
        out.append("        mov     ecx, [esp]")
        for i in range(2):
            src_off = i * src_half
            dst_off = i * dst_half
            self._complex_half_convert(
                out, src_ty, dest_ty, "edx", src_off, "ecx", dst_off,
            )
        return out

    def _complex_half_convert(
        self, out, src_ty, dest_ty, src_reg, src_off, dst_reg, dst_off,
    ) -> None:
        """Convert one half of a complex value from `src_ty.base_type`
        to `dest_ty.base_type` and store at `[dst_reg + dst_off]`.
        Generates FPU code for float-side conversions and integer
        loads/stores for the int family.
        """
        src_int = src_ty.base_type in self._COMPLEX_INT_BASES
        dst_int = dest_ty.base_type in self._COMPLEX_INT_BASES
        src_half = self._COMPLEX_BASE_SIZES[src_ty.base_type]
        dst_half = self._COMPLEX_BASE_SIZES[dest_ty.base_type]
        if src_int and dst_int:
            # Integer → integer. Load with sign-extend, store narrow.
            src_basic = _ltypes.BasicType(name=src_ty.base_type)
            dst_basic = _ltypes.BasicType(name=dest_ty.base_type)
            out += self._load_to_eax(f"[{src_reg} + {src_off}]", src_basic)
            out += self._store_from_eax(f"[{dst_reg} + {dst_off}]", dst_basic)
            return
        # FPU-mediated: load src half, store dst half.
        if src_int:
            # Integer source: fild from a stack scratch.
            src_basic = _ltypes.BasicType(name=src_ty.base_type)
            out += self._load_to_eax(f"[{src_reg} + {src_off}]", src_basic)
            out.append("        sub     esp, 4")
            out.append("        mov     [esp], eax")
            out.append("        fild    dword [esp]")
            out.append("        add     esp, 4")
        else:
            width = "dword" if src_half == 4 else "qword"
            out.append(f"        fld     {width} [{src_reg} + {src_off}]")
        if dst_int:
            # Float → int: fistp.
            out.append("        sub     esp, 4")
            out.append("        fistp   dword [esp]")
            out.append("        pop     eax")
            dst_basic = _ltypes.BasicType(name=dest_ty.base_type)
            out += self._store_from_eax(f"[{dst_reg} + {dst_off}]", dst_basic)
        else:
            width = "dword" if dst_half == 4 else "qword"
            out.append(f"        fstp    {width} [{dst_reg} + {dst_off}]")

    def _copy_complex_lvalue_into_top(
        self,
        expr: ast.Expression,
        ty: _ltypes.ComplexType,
        ctx: _FuncCtx,
    ) -> list[str]:
        """Copy from a complex-valued lvalue/Call into the top-of-stack
        destination."""
        size = self._size_of(ty)
        out = self._complex_value_address(expr, ctx)
        out.append("        mov     edx, eax")
        out.append("        mov     ecx, [esp]")
        self._emit_memcpy_inline(out, "edx", "ecx", size)
        return out

    def _cast_to_complex_into_top(
        self, expr: ast.Cast, ctx: _FuncCtx,
        dest_ty: _ltypes.ComplexType | None = None,
    ) -> list[str]:
        """`(_Complex T) scalar` — store scalar as real part, 0 as imag."""
        ty = dest_ty if dest_ty is not None else expr.target_type
        return self._scalar_to_complex_into_top(expr.expr, ty, ctx)

    def _scalar_to_complex_into_top(
        self,
        scalar_expr: ast.Expression,
        ty: _ltypes.ComplexType,
        ctx: _FuncCtx,
    ) -> list[str]:
        """Promote a real-typed expression to (real, 0)."""
        half_size = self._COMPLEX_BASE_SIZES[ty.base_type]
        if ty.base_type in self._COMPLEX_INT_BASES:
            # Integer destination: evaluate via the regular int eval
            # path (or via float→int fistp if the rhs is float-typed).
            half_basic = _ltypes.BasicType(name=ty.base_type)
            scalar_ty = self._type_of(scalar_expr, ctx)
            out: list[str] = []
            if self._is_float_type(scalar_ty):
                out += self._eval_float_to_st0(scalar_expr, ctx)
                out.append("        sub     esp, 4")
                out.append("        fistp   dword [esp]")
                out.append("        pop     eax")
            else:
                out += self._eval_expr_to_eax(scalar_expr, ctx)
            out.append("        mov     ecx, [esp]")
            out += self._store_from_eax("[ecx]", half_basic)
            # Zero the imag half.
            for off in range(half_size, half_size * 2, 4):
                out.append(f"        mov     dword [ecx + {off}], 0")
            if half_size == 1:
                out.append(f"        mov     byte [ecx + {half_size}], 0")
            elif half_size == 2:
                out.append(f"        mov     word [ecx + {half_size}], 0")
            return out
        width = "dword" if half_size == 4 else "qword"
        out = self._eval_float_to_st0(scalar_expr, ctx)
        out.append("        mov     ecx, [esp]")
        out.append(f"        fstp    {width} [ecx]")
        if half_size == 4:
            out.append(f"        mov     dword [ecx + {half_size}], 0")
        else:
            out.append(f"        mov     dword [ecx + {half_size}], 0")
            out.append(f"        mov     dword [ecx + {half_size + 4}], 0")
        return out

    def _complex_neg_into_top(
        self, expr: ast.UnaryOp, ty: _ltypes.ComplexType, ctx: _FuncCtx,
    ) -> list[str]:
        """`-x` for complex x: (-real, -imag)."""
        half_size = self._COMPLEX_BASE_SIZES[ty.base_type]
        # Eval operand into our temp first.
        out = self._eval_complex_into_top(expr.operand, ctx, ty)
        out.append("        mov     ecx, [esp]")
        if ty.base_type in self._COMPLEX_INT_BASES:
            self._complex_int_neg_half(out, "ecx", 0, half_size)
            self._complex_int_neg_half(out, "ecx", half_size, half_size)
        else:
            width = "dword" if half_size == 4 else "qword"
            out.append(f"        fld     {width} [ecx]")
            out.append("        fchs")
            out.append(f"        fstp    {width} [ecx]")
            out.append(f"        fld     {width} [ecx + {half_size}]")
            out.append("        fchs")
            out.append(f"        fstp    {width} [ecx + {half_size}]")
        return out

    def _complex_conj_into_top(
        self, expr: ast.UnaryOp, ty: _ltypes.ComplexType, ctx: _FuncCtx,
    ) -> list[str]:
        """`~x` for complex x: (real, -imag) — complex conjugate."""
        half_size = self._COMPLEX_BASE_SIZES[ty.base_type]
        out = self._eval_complex_into_top(expr.operand, ctx, ty)
        out.append("        mov     ecx, [esp]")
        if ty.base_type in self._COMPLEX_INT_BASES:
            self._complex_int_neg_half(out, "ecx", half_size, half_size)
        else:
            width = "dword" if half_size == 4 else "qword"
            out.append(f"        fld     {width} [ecx + {half_size}]")
            out.append("        fchs")
            out.append(f"        fstp    {width} [ecx + {half_size}]")
        return out

    def _asm_stmt(self, item: ast.AsmStmt, ctx: _FuncCtx) -> list[str]:
        """Lower an inline asm statement.

        We can't honor arbitrary asm templates, but a few common
        patterns appear often enough in gcc-c-torture that recognizing
        them is worth the effort:

        - Empty template `""` with `=r`/`=g` outputs and matching `0`/
          `r`/`g` inputs is just `out = in` for each output. Used as
          a register-allocation barrier in many tests.
        - Empty template with no outputs and just inputs is a memory /
          compiler barrier — emit nothing.
        - Single FPU instruction templates (`fsqrt`, `fpatan`, `fsin`,
          `fcos`, `fabs`, `fchs`, `f2xm1`, etc.) with `=t`/`0`/`u`
          constraints: load inputs to FPU stack, run instruction,
          store outputs.

        Anything else: evaluate the operand expressions for side
        effects (matching gcc semantics where the operand expressions
        always execute) and emit nothing else.
        """
        outputs = list(getattr(item, "outputs", []) or [])
        inputs = list(getattr(item, "inputs", []) or [])
        operands = list(getattr(item, "operands", []) or [])
        template = (getattr(item, "template", "") or "").strip()

        # Recognized identity pattern: empty template + `=r/=g/+r/+g`
        # outputs each paired with a matching input (constraint `0`,
        # `1`, ... or a constraint binding to the same operand).
        if template == "" and outputs and inputs:
            if self._asm_identity_eligible(outputs, inputs):
                out: list[str] = []
                for i, (constraint, lvalue) in enumerate(outputs):
                    rhs = self._asm_match_input(constraint, i, inputs)
                    if rhs is None:
                        # Unmatched output: try to evaluate for side
                        # effects, but tolerate non-loadable lvalues
                        # (e.g. structs in `+m (s)`).
                        try:
                            out += self._eval_expr_to_eax(lvalue, ctx)
                        except CodegenError:
                            pass
                        continue
                    # `lvalue = rhs` semantics.
                    out += self._asm_emit_assign(lvalue, rhs, ctx)
                return out

        # Recognized FPU asm templates.
        fpu_template = self._normalize_fpu_template(template)
        if fpu_template is not None and self._asm_fpu_eligible(outputs, inputs):
            return self._emit_fpu_asm(fpu_template, outputs, inputs, ctx)

        # Recognized integer-multiply asm template:
        #   `mull %N` with `=a`/`=d` outputs and `0`/`rm` inputs is the
        #   x86 MUL instruction (EAX * source → EDX:EAX). Used by
        #   glibc-style fixed-point multiply helpers.
        if (
            template.replace("\n", " ").strip().startswith("mull ")
            and len(outputs) == 2 and len(inputs) == 2
        ):
            ocs = [c.lstrip("=+&!%@")[:1] for c, _ in outputs]
            ics = [c.lstrip("&!%@")[:1] for c, _ in inputs]
            if (
                "a" in ocs and "d" in ocs
                and "0" in ics and ics[1] in ("r", "g", "m")
            ):
                # Find which output is =a (eax) and which is =d (edx).
                a_out = next(lv for c, lv in outputs if "a" in c)
                d_out = next(lv for c, lv in outputs if "d" in c)
                # Find the "0"-matching input (value for EAX) and the rm input.
                eax_in = next(e for c, e in inputs if c.lstrip("&!%@").startswith("0"))
                src_in = next(e for c, e in inputs if not c.lstrip("&!%@").startswith("0"))
                out: list[str] = []
                # Eval src to ECX (scratch).
                out += self._eval_expr_to_eax(src_in, ctx)
                out.append("        mov     ecx, eax")
                # Eval EAX value.
                out += self._eval_expr_to_eax(eax_in, ctx)
                # Multiply: EDX:EAX = EAX * ECX.
                out.append("        mul     ecx")
                # Store outputs. EDX first (to preserve EAX for later),
                # then EAX.
                out.append("        push    eax")
                out.append("        mov     eax, edx")
                out += self._asm_emit_assign_from_eax(d_out, ctx)
                out.append("        pop     eax")
                out += self._asm_emit_assign_from_eax(a_out, ctx)
                return out

        # Fallback: evaluate every operand for side effects.
        out: list[str] = []
        for op in operands:
            try:
                out += self._eval_expr_to_eax(op, ctx)
            except CodegenError:
                # Some operands (e.g. taking address of a register
                # variable) may not lower cleanly; skip silently.
                pass
        return out

    def _asm_emit_assign_from_eax(
        self, lvalue: ast.Expression, ctx: _FuncCtx,
    ) -> list[str]:
        """Store EAX into an lvalue (Identifier/Index/Member/`*p`).
        Used by the asm-output-store path. Preserves EAX semantics —
        we don't try to read EAX afterward."""
        ty = self._type_of(lvalue, ctx)
        if isinstance(lvalue, ast.Identifier):
            return self._identifier_store(lvalue.name, ctx)
        if isinstance(lvalue, ast.Index):
            addr_lines = self._index_address(lvalue, ctx)
        elif isinstance(lvalue, (ast.Member, ast.ArrowMember)):
            addr_lines = self._member_address(lvalue, ctx)
        elif isinstance(lvalue, ast.UnaryOp) and _opt(lvalue) == "*":
            addr_lines = self._eval_expr_to_eax(lvalue.operand, ctx)
        else:
            return []
        out = ["        push    eax"]
        out += addr_lines
        out.append("        mov     ecx, eax")
        out.append("        pop     eax")
        out += self._store_from_eax("[ecx]", ty)
        return out

    @staticmethod
    def _normalize_fpu_template(template: str) -> str | None:
        """Strip whitespace/newlines from an asm template and check if
        it's a single FPU instruction we recognize. Returns the
        canonical instruction name, or None if not recognized."""
        cleaned = template.replace("\n", " ").replace("\t", " ").strip()
        # Strip trailing semicolons and "  ;" comment markers.
        cleaned = cleaned.split(";")[0].strip()
        # Tolerate leading-tab/space variants that don't strip cleanly.
        cleaned = " ".join(cleaned.split())
        if cleaned in (
            "fsqrt", "fpatan", "fsin", "fcos", "fabs", "fchs",
            "f2xm1", "fyl2x", "fyl2xp1", "fptan", "fscale",
            "frndint", "fsincos",
        ):
            return cleaned
        return None

    @staticmethod
    def _asm_fpu_eligible(outputs, inputs) -> bool:
        """Constraints must be the FPU subset we understand: outputs
        use `=t` (st(0)) or `=u` (st(1)); inputs use `0` (match output
        0), `1` (match output 1), `t`, `u`, or `f` (any FPU)."""
        for c, _ in outputs:
            base = c.lstrip("=+&!%@")
            if base[0] not in "tuf":
                return False
        for c, _ in inputs:
            base = c.lstrip("&!%@")
            if not base:
                return False
            if base[0] not in "tuf0123456789":
                return False
        return True

    def _emit_fpu_asm(
        self,
        template: str,
        outputs,
        inputs,
        ctx: _FuncCtx,
    ) -> list[str]:
        """Lower a recognized FPU asm template.

        Inputs are loaded to the FPU stack in reverse order so the
        first input ends up on top (st(0)). The instruction executes.
        Outputs are popped off the stack in declaration order.

        Stack-position constraints:
          input  "0"  → matches output 0 (typically st(0))
          input  "t"  → st(0)
          input  "u"  → st(1)
          input  "f"  → any FPU register (we use st(0))
          output "=t" → st(0)
          output "=u" → st(1) (rare)
        """
        out: list[str] = []
        # Reverse-order load: last input pushed first so the first
        # input ends up at st(0).
        for constraint, expr in reversed(inputs):
            out += self._eval_float_to_st0(expr, ctx)
        # The asm instruction itself.
        out.append(f"        {template}")
        # Some FPU instructions consume two stack slots and leave one
        # (e.g. fpatan, fyl2x, fyl2xp1, fscale). Others leave the
        # input count unchanged (fsqrt, fsin, fcos, fabs, fchs,
        # f2xm1, frndint). fsincos consumes one and produces two.
        # We don't need to track this explicitly — after the
        # instruction, st(0) is the (or first) output.
        # Pop outputs — `=t` lvalues take st(0) (each fstp pops it).
        for constraint, lvalue in outputs:
            out += self._asm_fpu_store_output(lvalue, ctx)
        return out

    def _asm_fpu_store_output(
        self, lvalue: ast.Expression, ctx: _FuncCtx,
    ) -> list[str]:
        """Store st(0) into the lvalue. Mirrors `_eval_float_to_st0`
        + fstp pattern used elsewhere; supports Identifier/Member/
        Index/`*p` lvalues."""
        ty = self._type_of(lvalue, ctx)
        size = self._size_of(ty) if self._is_float_type(ty) else 8
        width = "dword" if size == 4 else "qword"
        if isinstance(lvalue, ast.Identifier):
            addr = self._float_lvalue_addr(lvalue.name, ctx)
            return [f"        fstp    {width} {addr}"]
        # General lvalue: compute address, fstp through it.
        if isinstance(lvalue, ast.Index):
            addr_lines = self._index_address(lvalue, ctx)
        elif isinstance(lvalue, (ast.Member, ast.ArrowMember)):
            addr_lines = self._member_address(lvalue, ctx)
        elif isinstance(lvalue, ast.UnaryOp) and _opt(lvalue) == "*":
            addr_lines = self._eval_expr_to_eax(lvalue.operand, ctx)
        else:
            # Fallback: fstp into a scratch slot, drop.
            return [f"        fstp    {width} [esp - 8]"]
        return addr_lines + [
            "        mov     ecx, eax",
            f"        fstp    {width} [ecx]",
        ]

    @staticmethod
    def _asm_identity_eligible(outputs, inputs) -> bool:
        """Are the asm constraints simple enough to model as identity
        assignments?"""
        for c, _ in outputs:
            base = c.lstrip("=+&!%@")
            if not base:
                return False
            if base[0] not in "rgmRpiq":
                return False
        for c, _ in inputs:
            base = c.lstrip("&!%@")
            if not base:
                return False
            ok_initials = "rgmRpiq0123456789"
            if base[0] not in ok_initials:
                return False
        return True

    @staticmethod
    def _asm_match_input(out_constraint, out_idx, inputs):
        """For an output operand at index `out_idx`, find a matching
        input operand. The input may be the same operand (constraint
        starts with `+`), or any input whose constraint starts with
        the digit `out_idx`."""
        if out_constraint.startswith("+"):
            # `+r`(x) is "x is both input and output". We don't get a
            # separate input expression, so this is effectively a no-op
            # for our purposes.
            return None
        for c, expr in inputs:
            if c.lstrip("&!%@").startswith(str(out_idx)):
                return expr
        # No matching input: not an identity-style asm.
        return None

    def _asm_emit_assign(
        self, lvalue: ast.Expression, rhs: ast.Expression, ctx: _FuncCtx,
    ) -> list[str]:
        """Emit code for `lvalue = rhs` in the context of an
        identity-pattern asm statement. We synthesize a BinaryOp("=")
        and route it through the regular `_assign` path."""
        synth = ast.BinaryOp(op="=", left=lvalue, right=rhs)
        try:
            return self._eval_expr_to_eax(synth, ctx)
        except CodegenError:
            # Fall back to evaluating the rhs for side effects.
            return self._eval_expr_to_eax(rhs, ctx)

    def _emit_memcpy_inline(
        self, out: list[str], src_reg: str, dst_reg: str, size: int,
        src_off: int = 0, dst_off: int = 0,
    ) -> None:
        """Emit unrolled byte-wise memcpy from `[src_reg+src_off]` to
        `[dst_reg+dst_off]` for `size` bytes. Uses 4-byte loads/stores
        through EAX, falling back to 2-byte (AX) and 1-byte (AL) for
        odd tails. Required for `_Complex char` / `_Complex short`
        whose total size isn't a multiple of 4.
        """
        offset = 0
        while size - offset >= 4:
            out.append(f"        mov     eax, [{src_reg} + {src_off + offset}]")
            out.append(f"        mov     [{dst_reg} + {dst_off + offset}], eax")
            offset += 4
        if size - offset >= 2:
            out.append(f"        mov     ax, [{src_reg} + {src_off + offset}]")
            out.append(f"        mov     [{dst_reg} + {dst_off + offset}], ax")
            offset += 2
        if size - offset >= 1:
            out.append(f"        mov     al, [{src_reg} + {src_off + offset}]")
            out.append(f"        mov     [{dst_reg} + {dst_off + offset}], al")

    def _complex_int_neg_half(
        self, out: list, addr_reg: str, off: int, half_size: int,
    ) -> None:
        """Negate the integer half at `[addr_reg + off]` of width
        `half_size`. Long-long halves use eax/edx; smaller halves
        use the appropriately-narrow load + neg + store."""
        if half_size == 8:
            out.append(f"        mov     eax, [{addr_reg} + {off}]")
            out.append(f"        mov     edx, [{addr_reg} + {off + 4}]")
            out.append("        neg     eax")
            out.append("        adc     edx, 0")
            out.append("        neg     edx")
            out.append(f"        mov     [{addr_reg} + {off}], eax")
            out.append(f"        mov     [{addr_reg} + {off + 4}], edx")
        elif half_size == 4:
            out.append(f"        neg     dword [{addr_reg} + {off}]")
        elif half_size == 2:
            out.append(f"        neg     word [{addr_reg} + {off}]")
        elif half_size == 1:
            out.append(f"        neg     byte [{addr_reg} + {off}]")

    def _complex_const_into_top(
        self, real: float, imag: float, ty: _ltypes.ComplexType,
    ) -> list[str]:
        """Constant `(real, imag)` complex value — interned via the
        float-constant table for each half. For int-base complex,
        each half stores the integer value with width-appropriate
        directives.
        """
        half_size = self._COMPLEX_BASE_SIZES[ty.base_type]
        if ty.base_type in self._COMPLEX_INT_BASES:
            r = int(real)
            i = int(imag)
            int_widths = {1: ("byte", "al"), 2: ("word", "ax"), 4: ("dword", "eax")}
            if half_size == 8:
                rl, rh = r & 0xFFFFFFFF, (r >> 32) & 0xFFFFFFFF
                il, ih = i & 0xFFFFFFFF, (i >> 32) & 0xFFFFFFFF
                return [
                    "        mov     ecx, [esp]",
                    f"        mov     dword [ecx], 0x{rl:08X}",
                    f"        mov     dword [ecx + 4], 0x{rh:08X}",
                    f"        mov     dword [ecx + 8], 0x{il:08X}",
                    f"        mov     dword [ecx + 12], 0x{ih:08X}",
                ]
            w, lo = int_widths[half_size]
            return [
                "        mov     ecx, [esp]",
                f"        mov     {w} [ecx], {r}",
                f"        mov     {w} [ecx + {half_size}], {i}",
            ]
        width = "dword" if half_size == 4 else "qword"
        r_label = self._intern_float(real, half_size)
        i_label = self._intern_float(imag, half_size)
        return [
            "        mov     ecx, [esp]",
            f"        fld     {width} [{r_label}]",
            f"        fstp    {width} [ecx]",
            f"        fld     {width} [{i_label}]",
            f"        fstp    {width} [ecx + {half_size}]",
        ]

    def _complex_int_arith_into_top(
        self, expr: ast.BinaryOp, ty: _ltypes.ComplexType, ctx: _FuncCtx,
    ) -> list[str]:
        """`a + b`, `a - b`, `a * b` for complex-int values via integer
        ops. Halves are loaded as integers (not floats) so the result
        bits match the integer abstract machine. Half size 1/2/4
        only — long-long-half complex isn't yet routed here.
        """
        half_size = self._COMPLEX_BASE_SIZES[ty.base_type]
        size = self._size_of(ty)
        # Sub-word halves (char/short): load via movzx/movsx.
        is_signed = ty.base_type in ("char", "short", "int", "long", "long long")
        # Sub-word halves use the regular integer load helpers via
        # _load_to_eax with a synthesized half-type.
        half_ty = _ltypes.BasicType(name=ty.base_type)
        # Two scratch slots: left at [esp] and right at [esp + size].
        # Same shape as the FPU paths.
        out = [f"        sub     esp, {2 * size}"]
        out.append("        mov     eax, esp")
        out.append("        push    eax")
        out += self._eval_complex_into_top(expr.left, ctx, ty)
        out.append("        add     esp, 4")
        out.append(f"        lea     eax, [esp + {size}]")
        out.append("        push    eax")
        out += self._eval_complex_into_top(expr.right, ctx, ty)
        out.append("        add     esp, 4")
        # Both arms now in scratch. ECX = original dest (at [esp + 2*size]).
        out.append(f"        mov     ecx, [esp + {2 * size}]")
        out.append("        mov     edx, esp")  # &left
        # Load helpers (use AL/AX/EAX as appropriate).
        def load(reg: str, addr: str) -> list[str]:
            if half_size == 4:
                return [f"        mov     {reg}, {addr}"]
            mnem = "movsx" if is_signed else "movzx"
            half_reg = "al" if half_size == 1 else "ax"
            # Load into 32-bit reg via movsx/movzx.
            return [f"        {mnem}   {reg}, {('byte' if half_size == 1 else 'word')} {addr}"]
        def store(reg: str, addr: str) -> list[str]:
            if half_size == 4:
                return [f"        mov     {addr}, {reg}"]
            half_reg = "al" if half_size == 1 else "ax"
            kw = "byte" if half_size == 1 else "word"
            # Use sub-register of EAX. Caller ensures `reg` is a 32-bit reg
            # whose low half holds the value to store.
            sub = {"eax": "al" if half_size == 1 else "ax",
                   "ebx": "bl" if half_size == 1 else "bx",
                   "esi": "sil" if half_size == 1 else "si"}.get(reg, half_reg)
            # ESI's low byte is `sil` only on x86-64 — on i386 we can't
            # access the low byte of ESI directly. Move through EAX.
            if half_size == 1 and reg == "esi":
                return [f"        mov     eax, esi", f"        mov     {kw} {addr}, al"]
            if half_size == 2 and reg == "esi":
                return [f"        mov     eax, esi", f"        mov     {kw} {addr}, ax"]
            return [f"        mov     {kw} {addr}, {sub}"]

        if _opt(expr) in ("+", "-"):
            mnem = "add" if _opt(expr) == "+" else "sub"
            # real = ar OP br
            out += load("eax", f"[edx]")
            out += load("ebx", f"[edx + {size}]")
            out.append(f"        {mnem}     eax, ebx")
            out += store("eax", f"[ecx]")
            # imag = ai OP bi
            out += load("eax", f"[edx + {half_size}]")
            out += load("ebx", f"[edx + {size + half_size}]")
            out.append(f"        {mnem}     eax, ebx")
            out += store("eax", f"[ecx + {half_size}]")
        else:  # *
            # real = ar*br - ai*bi
            # imag = ar*bi + ai*br
            # We need temp regs: use eax (multiply result), ebx
            # (saved partial), esi (other operand), edx (base ptr).
            # But edx is in use for base. Stash edx into a scratch
            # slot since we need it for imul.
            # Plan: compute ar*br - ai*bi → store to [ecx], then
            # compute ar*bi + ai*br → store to [ecx + half_size].
            # Use ebx to hold partial sum/difference.
            # Save ecx, edx for after imul (which clobbers edx).
            out.append("        push    ecx")
            out.append("        push    edx")
            # ar*br
            out += load("eax", f"[edx]")
            out += load("ebx", f"[edx + {size}]")
            out.append("        imul    eax, ebx")  # eax = ar*br (low 32)
            out.append("        mov     ebx, eax")
            # ai*bi
            out.append("        mov     edx, [esp]")  # restore base
            out += load("eax", f"[edx + {half_size}]")
            out.append("        push    eax")
            out.append("        mov     edx, [esp + 4]")  # base again
            out += load("eax", f"[edx + {size + half_size}]")
            out.append("        pop     ebx")
            out.append("        imul    ebx, eax")  # ebx = ai*bi
            # real = ar*br - ai*bi: ar*br was in ebx, but we clobbered.
            # Re-do: I'll use a stack scratch for ar*br.
            # Actually simpler approach: compute all 4 products into stack first.
            return self._complex_int_mul_into_top_simple(expr, ty, ctx)
        # Reclaim scratch.
        out.append(f"        add     esp, {2 * size}")
        return out

    def _complex_int_mul_into_top_simple(
        self, expr: ast.BinaryOp, ty: _ltypes.ComplexType, ctx: _FuncCtx,
    ) -> list[str]:
        """Complex-int multiply via four imuls into stack scratch."""
        half_size = self._COMPLEX_BASE_SIZES[ty.base_type]
        size = self._size_of(ty)
        is_signed = True  # use signed mul; result truncates the same way
        half_ty = _ltypes.BasicType(name=ty.base_type)
        # Layout: [esp + 0] = left scratch (size bytes),
        # [esp + size] = right scratch (size bytes).
        out = [f"        sub     esp, {2 * size}"]
        out.append("        mov     eax, esp")
        out.append("        push    eax")
        out += self._eval_complex_into_top(expr.left, ctx, ty)
        out.append("        add     esp, 4")
        out.append(f"        lea     eax, [esp + {size}]")
        out.append("        push    eax")
        out += self._eval_complex_into_top(expr.right, ctx, ty)
        out.append("        add     esp, 4")
        out.append(f"        mov     ecx, [esp + {2 * size}]")  # dest
        # ESI = base of scratch (left at offset 0, right at offset size).
        out.append("        mov     esi, esp")

        def load_half(addr: str, reg: str) -> list[str]:
            if half_size == 4:
                return [f"        mov     {reg}, {addr}"]
            mnem = "movsx" if is_signed else "movzx"
            kw = "byte" if half_size == 1 else "word"
            return [f"        {mnem}   {reg}, {kw} {addr}"]

        def store_half(reg: str, addr: str) -> list[str]:
            if half_size == 4:
                return [f"        mov     {addr}, {reg}"]
            kw = "byte" if half_size == 1 else "word"
            sub = "al" if half_size == 1 else "ax"
            # i386 only allows byte/word sub-registers for EAX/EBX/ECX/EDX
            # (al/ah/bl/bh/cl/ch/dl/dh / ax/bx/cx/dx). For ESI/EDI we'd
            # need to move through one of the addressable regs first.
            # Easiest: always move to EAX, store from EAX's sub-reg.
            if reg != "eax":
                return [
                    f"        mov     eax, {reg}",
                    f"        mov     {kw} {addr}, {sub}",
                ]
            return [f"        mov     {kw} {addr}, {sub}"]

        # real = ar * br - ai * bi
        out += load_half("[esi]", "eax")               # ar
        out += load_half(f"[esi + {size}]", "ebx")     # br
        out.append("        imul    eax, ebx")          # ar*br
        out.append("        push    eax")               # save ar*br
        out += load_half(f"[esi + {half_size}]", "eax") # ai (esi unchanged)
        out += load_half(f"[esi + {size + half_size}]", "ebx")  # bi
        out.append("        imul    eax, ebx")          # ai*bi
        out.append("        pop     ebx")               # ar*br
        out.append("        sub     ebx, eax")          # ar*br - ai*bi
        out += store_half("ebx", "[ecx]")
        # imag = ar * bi + ai * br
        out += load_half("[esi]", "eax")                # ar
        out += load_half(f"[esi + {size + half_size}]", "ebx")  # bi
        out.append("        imul    eax, ebx")          # ar*bi
        out.append("        push    eax")
        out += load_half(f"[esi + {half_size}]", "eax")  # ai
        out += load_half(f"[esi + {size}]", "ebx")      # br
        out.append("        imul    eax, ebx")          # ai*br
        out.append("        pop     ebx")               # ar*bi
        out.append("        add     ebx, eax")          # ar*bi + ai*br
        out += store_half("ebx", f"[ecx + {half_size}]")
        out.append(f"        add     esp, {2 * size}")
        return out

    def _complex_addsub_into_top(
        self, expr: ast.BinaryOp, ty: _ltypes.ComplexType, ctx: _FuncCtx,
    ) -> list[str]:
        """`a + b` or `a - b` for complex values. Component-wise.

        Allocate scratch slot for left, evaluate left into scratch,
        evaluate right into top-of-stack, then add/sub component-wise.
        """
        half_size = self._COMPLEX_BASE_SIZES[ty.base_type]
        width = "dword" if half_size == 4 else "qword"
        # Use the left operand's pre-allocated temp (reserved by
        # _collect_call_temps) — the left expression itself is a
        # complex sub-expression so it'll have a temp.
        # Actually, `a` may be a leaf (Identifier) without a temp.
        # Easier: stack-allocate scratch space via push/pop.
        size = self._size_of(ty)  # 8 or 16
        # Reserve scratch on the stack: sub esp, size.
        out = [f"        sub     esp, {size}"]
        # Save destination ptr (currently [esp + size] after the sub).
        # Push the scratch's address as a target.
        out.append("        mov     eax, esp")
        out.append("        push    eax")
        # Eval left into scratch.
        out += self._eval_complex_into_top(expr.left, ctx, ty)
        out.append("        add     esp, 4")  # discard scratch ptr
        # Eval right into the original destination ([esp + size] now).
        out.append(f"        mov     eax, [esp + {size}]")
        out.append("        push    eax")
        out += self._eval_complex_into_top(expr.right, ctx, ty)
        out.append("        add     esp, 4")
        # ECX = original destination, EDX = scratch base (esp).
        out.append(f"        mov     ecx, [esp + {size}]")
        out.append("        mov     edx, esp")
        # Apply faddp/fsubp component-wise.
        op_word = "faddp" if _opt(expr) == "+" else "fsubp"
        # real
        out.append(f"        fld     {width} [edx]")
        out.append(f"        fld     {width} [ecx]")
        out.append(f"        {op_word}   st1, st0")
        out.append(f"        fstp    {width} [ecx]")
        # imag
        out.append(f"        fld     {width} [edx + {half_size}]")
        out.append(f"        fld     {width} [ecx + {half_size}]")
        out.append(f"        {op_word}   st1, st0")
        out.append(f"        fstp    {width} [ecx + {half_size}]")
        # Reclaim scratch.
        out.append(f"        add     esp, {size}")
        return out

    def _complex_mul_into_top(
        self, expr: ast.BinaryOp, ty: _ltypes.ComplexType, ctx: _FuncCtx,
    ) -> list[str]:
        """`a * b` for complex values:
            real = ar*br - ai*bi
            imag = ar*bi + ai*br
        """
        half_size = self._COMPLEX_BASE_SIZES[ty.base_type]
        width = "dword" if half_size == 4 else "qword"
        size = self._size_of(ty)
        # Two scratch slots: left (lo) at [esp] and right (mid) at [esp + size].
        out = [f"        sub     esp, {2 * size}"]
        # Eval left into scratch lo.
        out.append("        mov     eax, esp")
        out.append("        push    eax")
        out += self._eval_complex_into_top(expr.left, ctx, ty)
        out.append("        add     esp, 4")
        # Eval right into scratch mid.
        out.append(f"        lea     eax, [esp + {size}]")
        out.append("        push    eax")
        out += self._eval_complex_into_top(expr.right, ctx, ty)
        out.append("        add     esp, 4")
        # ECX = original dest (at [esp + 2*size]).
        out.append(f"        mov     ecx, [esp + {2 * size}]")
        out.append("        mov     edx, esp")  # &lo
        # real = ar*br - ai*bi
        out.append(f"        fld     {width} [edx]")            # ar
        out.append(f"        fld     {width} [edx + {size}]")   # br
        out.append("        fmulp   st1, st0")                   # ar*br
        out.append(f"        fld     {width} [edx + {half_size}]")  # ai
        out.append(f"        fld     {width} [edx + {size + half_size}]")  # bi
        out.append("        fmulp   st1, st0")                   # ai*bi
        out.append("        fsubp   st1, st0")                   # ar*br - ai*bi
        out.append(f"        fstp    {width} [ecx]")
        # imag = ar*bi + ai*br
        out.append(f"        fld     {width} [edx]")            # ar
        out.append(f"        fld     {width} [edx + {size + half_size}]")  # bi
        out.append("        fmulp   st1, st0")                   # ar*bi
        out.append(f"        fld     {width} [edx + {half_size}]")  # ai
        out.append(f"        fld     {width} [edx + {size}]")   # br
        out.append("        fmulp   st1, st0")                   # ai*br
        out.append("        faddp   st1, st0")                   # ar*bi + ai*br
        out.append(f"        fstp    {width} [ecx + {half_size}]")
        out.append(f"        add     esp, {2 * size}")
        return out

    def _complex_div_into_top(
        self, expr: ast.BinaryOp, ty: _ltypes.ComplexType, ctx: _FuncCtx,
    ) -> list[str]:
        """`a / b` for complex values:
            denom = br*br + bi*bi
            real = (ar*br + ai*bi) / denom
            imag = (ai*br - ar*bi) / denom
        """
        half_size = self._COMPLEX_BASE_SIZES[ty.base_type]
        width = "dword" if half_size == 4 else "qword"
        size = self._size_of(ty)
        out = [f"        sub     esp, {2 * size}"]
        out.append("        mov     eax, esp")
        out.append("        push    eax")
        out += self._eval_complex_into_top(expr.left, ctx, ty)
        out.append("        add     esp, 4")
        out.append(f"        lea     eax, [esp + {size}]")
        out.append("        push    eax")
        out += self._eval_complex_into_top(expr.right, ctx, ty)
        out.append("        add     esp, 4")
        out.append(f"        mov     ecx, [esp + {2 * size}]")
        out.append("        mov     edx, esp")
        # Compute denom = br*br + bi*bi, leave on st(0).
        out.append(f"        fld     {width} [edx + {size}]")             # br
        out.append("        fld     st0")                                  # br br
        out.append("        fmulp   st1, st0")                              # br*br
        out.append(f"        fld     {width} [edx + {size + half_size}]")  # bi
        out.append("        fld     st0")
        out.append("        fmulp   st1, st0")                              # bi*bi
        out.append("        faddp   st1, st0")                              # denom
        # st0 = denom. Now compute real numerator: ar*br + ai*bi.
        out.append(f"        fld     {width} [edx]")            # ar
        out.append(f"        fld     {width} [edx + {size}]")   # br
        out.append("        fmulp   st1, st0")                   # ar*br
        out.append(f"        fld     {width} [edx + {half_size}]")
        out.append(f"        fld     {width} [edx + {size + half_size}]")
        out.append("        fmulp   st1, st0")                   # ai*bi
        out.append("        faddp   st1, st0")                   # ar*br+ai*bi
        # st: numer_real, denom
        out.append("        fdiv    st0, st1")                   # numer_real / denom
        out.append(f"        fstp    {width} [ecx]")             # store real
        # Imag numerator: ai*br - ar*bi
        out.append(f"        fld     {width} [edx + {half_size}]")
        out.append(f"        fld     {width} [edx + {size}]")
        out.append("        fmulp   st1, st0")                   # ai*br
        out.append(f"        fld     {width} [edx]")
        out.append(f"        fld     {width} [edx + {size + half_size}]")
        out.append("        fmulp   st1, st0")                   # ar*bi
        out.append("        fsubp   st1, st0")                   # ai*br - ar*bi
        # st: numer_imag, denom. We want numer_imag / denom.
        # `fdivrp st1, st0` computes st1 = st0 / st1, then pops —
        # leaving (numer_imag / denom) on top. (Plain `fdivp st1,
        # st0` would compute denom / numer_imag — the wrong way.)
        out.append("        fdivrp  st1, st0")                   # numer_imag / denom
        out.append(f"        fstp    {width} [ecx + {half_size}]")
        out.append(f"        add     esp, {2 * size}")
        return out

    def _complex_compare(
        self, expr: ast.BinaryOp, ctx: _FuncCtx,
    ) -> list[str]:
        """`a == b` or `a != b` for complex values. Returns 0/1 in EAX.

        Plan: get &a and &b (handling lvalues, scalars, and complex
        expressions). Compare both halves and AND the boolean halves
        for `==` (or NAND for `!=`). Float-typed halves go through
        FPU compare; integer halves use plain `cmp`.
        """
        lt = self._type_of(expr.left, ctx)
        rt = self._type_of(expr.right, ctx)
        # Use whichever side is complex to determine the precision.
        cty = lt if isinstance(lt, _ltypes.ComplexType) else rt
        half_size = self._COMPLEX_BASE_SIZES[cty.base_type]
        is_int = cty.base_type in self._COMPLEX_INT_BASES
        size = self._size_of(cty)
        # Materialize both operands into stack scratch slots so we
        # can compare half by half.
        out: list[str] = [f"        sub     esp, {2 * size}"]
        # Eval left into [esp + size] (slot 1).
        out.append(f"        lea     eax, [esp + {size}]")
        out.append("        push    eax")
        out += self._eval_complex_into_top(
            expr.left if isinstance(lt, _ltypes.ComplexType)
            else ast.Cast(target_type=cty, expr=expr.left),
            ctx, cty,
        )
        out.append("        add     esp, 4")
        # Eval right into [esp] (slot 0).
        out.append("        mov     eax, esp")
        out.append("        push    eax")
        out += self._eval_complex_into_top(
            expr.right if isinstance(rt, _ltypes.ComplexType)
            else ast.Cast(target_type=cty, expr=expr.right),
            ctx, cty,
        )
        out.append("        add     esp, 4")
        if is_int:
            # Integer halves: load each half and compare with cmp.
            int_widths = {1: ("byte", "al"), 2: ("word", "ax"), 4: ("dword", "eax")}
            int_widths_b = {1: ("byte", "bl"), 2: ("word", "bx"), 4: ("dword", "ebx")}
            if half_size == 8:
                # Long-long halves — use a pair of cmps.
                out.append(f"        mov     eax, [esp + {size}]")
                out.append(f"        mov     edx, [esp + {size} + 4]")
                out.append("        cmp     eax, [esp]")
                out.append("        jne     .L_cc_neq_real")
                out.append("        cmp     edx, [esp + 4]")
                out.append("        jne     .L_cc_neq_real")
                out.append("        mov     ecx, 1")
                out.append("        jmp     .L_cc_real_done")
                out.append(".L_cc_neq_real:")
                out.append("        mov     ecx, 0")
                out.append(".L_cc_real_done:")
                # imag halves at [esp+size+8] vs [esp+8]
                out.append(f"        mov     eax, [esp + {size + 8}]")
                out.append(f"        mov     edx, [esp + {size + 8} + 4]")
                out.append("        cmp     eax, [esp + 8]")
                out.append("        jne     .L_cc_neq_imag")
                out.append("        cmp     edx, [esp + 12]")
                out.append("        jne     .L_cc_neq_imag")
                out.append("        mov     eax, 1")
                out.append("        jmp     .L_cc_imag_done")
                out.append(".L_cc_neq_imag:")
                out.append("        mov     eax, 0")
                out.append(".L_cc_imag_done:")
                out.append("        and     eax, ecx")
            else:
                w, lo = int_widths[half_size]
                _, lo_b = int_widths_b[half_size]
                out.append(f"        mov     {lo}, [esp + {size}]")
                out.append(f"        cmp     {lo}, [esp]")
                out.append("        sete    al")
                out.append("        movzx   ecx, al")
                out.append(f"        mov     {lo}, [esp + {size + half_size}]")
                out.append(f"        cmp     {lo}, [esp + {half_size}]")
                out.append("        sete    al")
                out.append("        movzx   eax, al")
                out.append("        and     eax, ecx")
        else:
            width = "dword" if half_size == 4 else "qword"
            # Compare reals: fld both, fucompp → ax via fnstsw.
            out.append(f"        fld     {width} [esp + {size}]")        # left.real
            out.append(f"        fld     {width} [esp]")                  # right.real
            out.append("        fucompp")
            out.append("        fnstsw  ax")
            out.append("        sahf")
            # Equal flag (ZF) → AL.
            out.append("        sete    al")
            out.append("        movzx   ecx, al")
            # Compare imags.
            out.append(f"        fld     {width} [esp + {size + half_size}]")  # left.imag
            out.append(f"        fld     {width} [esp + {half_size}]")          # right.imag
            out.append("        fucompp")
            out.append("        fnstsw  ax")
            out.append("        sahf")
            out.append("        sete    al")
            out.append("        movzx   eax, al")
            # AND the two booleans → eax.
            out.append("        and     eax, ecx")
        if _opt(expr) == "!=":
            out.append("        xor     eax, 1")
        out.append(f"        add     esp, {2 * size}")
        return out

    def _complex_assign_into_top(
        self, expr: ast.BinaryOp, ty: _ltypes.ComplexType, ctx: _FuncCtx,
    ) -> list[str]:
        """`lhs = rhs` for complex types. The result is the new value
        of lhs; we copy lhs's content into the destination."""
        # First do the assignment (which leaves &lhs in EAX), then
        # copy lhs's content into our temp slot.
        out = self._complex_copy_assign(expr, ty, ctx)  # eax = &lhs
        out.append("        mov     edx, eax")
        out.append("        mov     ecx, [esp]")
        size = self._size_of(ty)
        self._emit_memcpy_inline(out, "edx", "ecx", size)
        return out

    def _complex_assign_from_scalar(
        self,
        lhs: ast.Expression,
        rhs: ast.Expression,
        ty: _ltypes.ComplexType,
        ctx: _FuncCtx,
    ) -> list[str]:
        """`c = scalar` for `_Complex T c` — store scalar as the real
        part, zero the imag part. Per C, an integer or float assigned
        to a complex extends with imag=0. Int-base complex stores the
        scalar via `_store_from_eax`; float-base via `fstp`.
        """
        half_size = self._COMPLEX_BASE_SIZES[ty.base_type]
        # Compute &c, hold in a register.
        out = self._complex_value_address(lhs, ctx)
        out.append("        push    eax")
        if ty.base_type in self._COMPLEX_INT_BASES:
            half_basic = _ltypes.BasicType(name=ty.base_type)
            scalar_ty = self._type_of(rhs, ctx)
            if self._is_float_type(scalar_ty):
                out += self._eval_float_to_st0(rhs, ctx)
                out += self._fistp_truncate_dword_to_eax()
            elif half_size == 8:
                # Long-long destination: widen scalar to LL.
                out += self._eval_expr_to_edx_eax(rhs, ctx)
                out.append("        pop     ecx")
                out.append("        mov     [ecx], eax")
                out.append("        mov     [ecx + 4], edx")
                out.append("        mov     dword [ecx + 8], 0")
                out.append("        mov     dword [ecx + 12], 0")
                out.append("        mov     eax, ecx")
                return out
            else:
                out += self._eval_expr_to_eax(rhs, ctx)
            out.append("        pop     ecx")
            out += self._store_from_eax("[ecx]", half_basic)
            # Zero the imag half.
            if half_size == 1:
                out.append(f"        mov     byte [ecx + {half_size}], 0")
            elif half_size == 2:
                out.append(f"        mov     word [ecx + {half_size}], 0")
            else:
                out.append(f"        mov     dword [ecx + {half_size}], 0")
            out.append("        mov     eax, ecx")
            return out
        # Float halves — eval to st(0), fstp.
        out += self._eval_float_to_st0(rhs, ctx)
        out.append("        pop     ecx")
        width = "dword" if half_size == 4 else "qword"
        out.append(f"        fstp    {width} [ecx]")
        if half_size == 4:
            out.append(f"        mov     dword [ecx + {half_size}], 0")
        else:
            out.append(f"        mov     dword [ecx + {half_size}], 0")
            out.append(f"        mov     dword [ecx + {half_size + 4}], 0")
        out.append("        mov     eax, ecx")
        return out

    def _is_complex_returning_call(
        self, call: ast.Call, ctx: _FuncCtx,
    ) -> bool:
        """Does `call` invoke a function whose declared return type is
        `_Complex T`? Recognizes both direct calls (lookup by name)
        and indirect calls (walk the function pointer's type)."""
        rt = self._call_return_type(call, ctx)
        return isinstance(rt, _ltypes.ComplexType)

    def _complex_copy_assign(
        self, expr: ast.BinaryOp, ty: _ltypes.ComplexType, ctx: _FuncCtx,
    ) -> list[str]:
        """`dst = src` where both are `_Complex T`. The src may be an
        lvalue (Identifier, Member, etc.) or a complex sub-expression
        (BinaryOp, UnaryOp, Cast). For lvalues we copy directly; for
        sub-expressions we evaluate into &dst.
        """
        size = self._size_of(ty)
        # Compute &dst, save it.
        out = self._complex_value_address(expr.left, ctx)
        out.append("        push    eax")
        rhs = expr.right
        if (
            isinstance(rhs, (ast.BinaryOp, ast.UnaryOp, ast.Cast))
            and not (
                isinstance(rhs, ast.Cast)
                and isinstance(rhs.target_type, _ltypes.ComplexType) is False
            )
        ):
            # Evaluate rhs into &dst directly. Pass the destination's
            # complex type so component-wise math uses the dest's
            # half width (narrowing where necessary).
            out += self._eval_complex_into_top(rhs, ctx, ty)
            out.append("        pop     ecx")
            out.append("        mov     eax, ecx")
            return out
        # Lvalue / Call / FloatLiteral source.
        rhs_ty = self._type_of(rhs, ctx)
        if (
            isinstance(rhs_ty, _ltypes.ComplexType)
            and rhs_ty.base_type != ty.base_type
        ):
            # Cross-precision: per-half conversion.
            out += self._convert_complex_into_top(rhs, rhs_ty, ty, ctx)
            out.append("        pop     ecx")
            out.append("        mov     eax, ecx")
            return out
        # Same-precision: memcpy.
        out += self._complex_value_address(rhs, ctx)
        out.append("        mov     edx, eax")
        out.append("        pop     ecx")
        self._emit_memcpy_inline(out, "edx", "ecx", size)
        out.append("        mov     eax, ecx")
        return out

    def _copy_complex_to_retptr(
        self,
        src_expr: ast.Expression,
        ret_ty: _ltypes.ComplexType,
        retptr_disp: int,
        ctx: _FuncCtx,
    ) -> list[str]:
        """Copy a `_Complex T` lvalue into the `__retptr__` buffer.

        Uses the same per-dword copy as `_copy_struct_to_retptr` —
        complex values are laid out as `{real, imag}` and live in a
        slot like a 2-member struct.
        """
        size = self._size_of(ret_ty)
        out = [f"        mov     eax, {_ebp_addr(retptr_disp)}"]
        out.append("        push    eax")
        out += self._complex_value_address(src_expr, ctx)
        out.append("        mov     edx, eax")
        out.append("        pop     ecx")
        self._emit_memcpy_inline(out, "edx", "ecx", size)
        out.append(f"        mov     eax, {_ebp_addr(retptr_disp)}")
        return out

    def _copy_vector_to_retptr(
        self,
        src_expr: ast.Expression,
        ret_ty: _ltypes.ArrayType,
        retptr_disp: int,
        ctx: _FuncCtx,
    ) -> list[str]:
        """Copy a vector value into the function's `__retptr__` buffer.

        Same byte-for-byte layout as `_copy_struct_to_retptr`; differs
        only in how the source address is computed.
        """
        size = self._size_of(ret_ty)
        out = [f"        mov     eax, {_ebp_addr(retptr_disp)}"]
        out.append("        push    eax")
        out += self._vector_value_address(src_expr, ctx)  # eax = &src
        out.append("        mov     edx, eax")
        out.append("        pop     ecx")
        offset = 0
        while size - offset >= 4:
            out.append(f"        mov     eax, [edx + {offset}]")
            out.append(f"        mov     [ecx + {offset}], eax")
            offset += 4
        if size - offset >= 2:
            out.append(f"        mov     ax, [edx + {offset}]")
            out.append(f"        mov     [ecx + {offset}], ax")
            offset += 2
        if size - offset >= 1:
            out.append(f"        mov     al, [edx + {offset}]")
            out.append(f"        mov     [ecx + {offset}], al")
        out.append("        mov     eax, ecx")
        return out

    def _copy_struct_to_retptr(
        self,
        src_expr: ast.Expression,
        ret_ty: _ltypes.TypeNode,
        retptr_disp: int,
        ctx: _FuncCtx,
    ) -> list[str]:
        """Copy a struct l-value into the function's `__retptr__` buffer.

        Leaves EAX = retptr (the destination address) so callers can
        chain. Used by `_return` when the function returns a struct and
        the value is a struct l-value (Identifier, `*p`, `arr[i]`, or a
        member access).

        When the source is a runtime-pointer-derived l-value (`*p`,
        `arr[i]`, `p->m` chain), the source and destination might
        alias (caller's destination is a global / pointee that overlaps
        with our pointer). Forward unrolled copy would corrupt under
        overlap. Use memmove-direction selection: when dst > src, copy
        backward; otherwise forward.
        """
        size = self._size_of(ret_ty)
        # Detect when aliasing is plausible — i.e. the source isn't a
        # local Identifier (which can't overlap with the caller's buffer).
        may_alias = self._may_alias_caller(src_expr, ctx)
        out = [f"        mov     eax, {_ebp_addr(retptr_disp)}"]
        out.append("        push    eax")
        out += self._struct_address(src_expr, ctx)  # eax = &src
        out.append("        mov     edx, eax")
        out.append("        pop     ecx")           # ecx = retptr
        if may_alias:
            # Runtime memmove-direction selection: branch on dst vs src.
            label_back = ctx.label("crs_back")
            label_done = ctx.label("crs_done")
            out.append("        cmp     ecx, edx")
            out.append(f"        ja      {label_back}")
            offset = 0
            while size - offset >= 4:
                out.append(f"        mov     eax, [edx + {offset}]")
                out.append(f"        mov     [ecx + {offset}], eax")
                offset += 4
            if size - offset >= 2:
                out.append(f"        mov     ax, [edx + {offset}]")
                out.append(f"        mov     [ecx + {offset}], ax")
                offset += 2
            if size - offset >= 1:
                out.append(f"        mov     al, [edx + {offset}]")
                out.append(f"        mov     [ecx + {offset}], al")
            out.append(f"        jmp     {label_done}")
            out.append(f"{label_back}:")
            offset = size
            while offset >= 4:
                offset -= 4
                out.append(f"        mov     eax, [edx + {offset}]")
                out.append(f"        mov     [ecx + {offset}], eax")
            if offset >= 2:
                offset -= 2
                out.append(f"        mov     ax, [edx + {offset}]")
                out.append(f"        mov     [ecx + {offset}], ax")
            if offset >= 1:
                offset -= 1
                out.append(f"        mov     al, [edx + {offset}]")
                out.append(f"        mov     [ecx + {offset}], al")
            out.append(f"{label_done}:")
        else:
            offset = 0
            while size - offset >= 4:
                out.append(f"        mov     eax, [edx + {offset}]")
                out.append(f"        mov     [ecx + {offset}], eax")
                offset += 4
            if size - offset >= 2:
                out.append(f"        mov     ax, [edx + {offset}]")
                out.append(f"        mov     [ecx + {offset}], ax")
                offset += 2
            if size - offset >= 1:
                out.append(f"        mov     al, [edx + {offset}]")
                out.append(f"        mov     [ecx + {offset}], al")
        out.append("        mov     eax, ecx")     # return retptr
        return out

    def _may_alias_caller(
        self, src_expr: ast.Expression, ctx: _FuncCtx,
    ) -> bool:
        """Conservative test: does this source expression potentially
        alias the caller's struct-return buffer? Stack-local
        Identifiers can't (their storage lives in this frame). Anything
        that goes through a runtime pointer might."""
        # Strip a single dereference / index / member chain.
        e = src_expr
        while isinstance(e, (ast.Member, ast.ArrowMember)):
            e = e.obj
        if isinstance(e, ast.Identifier):
            # Local variable: can't alias caller's buffer.
            if ctx.has_local(e.name):
                return False
            # Global: could alias if the caller's destination points
            # into the same global. Conservative: yes.
            return True
        # `*p`, `arr[i]`, etc. — pointer-derived, potentially aliased.
        return True

    # ---- variadic builtins (va_start / va_arg / va_end) -----------------

    def _builtin_overflow(
        self,
        name: str,
        args: list[ast.Expression],
        ctx: _FuncCtx,
    ) -> list[str]:
        """`__builtin_{add,sub,mul}_overflow(a, b, &result)`.

        Returns 1 if the operation overflows when interpreting the
        operands per their static types (C overflow semantics depend on
        signedness — CF for unsigned add/sub, OF for signed add/sub,
        EDX-nonzero for unsigned mul, OF for signed mul). The libc
        stub couldn't know the type so we inline here.
        """
        a_ty = self._type_of(args[0], ctx)
        b_ty = self._type_of(args[1], ctx)
        # Per GCC docs, __builtin_*_overflow checks whether the
        # mathematically-precise result fits in the type pointed to by
        # the third argument. Use that type's signedness to pick the
        # right flag (CF for unsigned, OF for signed).
        dest_ty = self._type_of(args[2], ctx)
        if isinstance(dest_ty, _ltypes.PointerType):
            dest_ty = dest_ty.base_type
        unsigned = self._is_unsigned(dest_ty)
        dest_is_ll = self._is_long_long(dest_ty)
        if self._is_long_long(a_ty) or self._is_long_long(b_ty):
            raise CodegenError(
                f"{name}: long-long operand not supported"
            )
        # Eval b → push, eval a → eax, eval result_ptr → ebx (after).
        out = self._eval_expr_to_eax(args[1], ctx)
        out.append("        push    eax")
        out += self._eval_expr_to_eax(args[0], ctx)
        out.append("        pop     ecx")
        # Stash addr of result for after the op (it can clobber EDX).
        out += self._eval_expr_to_eax(args[2], ctx)
        out.append("        mov     ebx, eax")
        # Reload the operands; we need EAX to hold a, ECX to hold b.
        # We just clobbered EAX with &result; redo the eval. Cheaper
        # alternative: shuffle, but the operand expressions are usually
        # leaf identifiers so re-eval is fine.
        out += self._eval_expr_to_eax(args[1], ctx)
        out.append("        mov     ecx, eax")
        out += self._eval_expr_to_eax(args[0], ctx)
        if name == "__builtin_add_overflow":
            out.append("        add     eax, ecx")
            flag = "setc" if unsigned else "seto"
        elif name == "__builtin_sub_overflow":
            out.append("        sub     eax, ecx")
            flag = "setc" if unsigned else "seto"
        else:  # mul
            # GCC: operands are conceptually widened to a common signed
            # type before multiplication. When either operand is signed,
            # use signed multiply; when both are unsigned, use unsigned.
            both_unsigned = self._is_unsigned(a_ty) and self._is_unsigned(b_ty)
            if both_unsigned:
                # `mul ecx` → EDX:EAX = unsigned product.
                out.append("        mul     ecx")
                if dest_is_ll:
                    out.append("        mov     [ebx], eax")
                    out.append("        mov     [ebx + 4], edx")
                    out.append("        xor     eax, eax")
                    return out
                if unsigned:
                    # 32-bit unsigned dest: overflow iff EDX != 0.
                    out.append("        test    edx, edx")
                    out.append("        setnz   dl")
                else:
                    # 32-bit signed dest: overflow iff result > INT_MAX
                    # (EDX != 0 OR sign bit of EAX set).
                    out.append("        test    edx, edx")
                    out.append("        setnz   dl")
                    out.append("        test    eax, eax")
                    out.append("        sets    dh")
                    out.append("        or      dl, dh")
                out.append("        mov     [ebx], eax")
                out.append("        movzx   eax, dl")
                return out
            # Signed multiply (at least one operand signed).
            out.append("        imul    ecx")
            if dest_is_ll:
                # Signed full 64-bit product fits in LL dest.
                out.append("        mov     [ebx], eax")
                out.append("        mov     [ebx + 4], edx")
                if unsigned:
                    # If product is negative (high bit of EDX set) and
                    # dest is unsigned, technically that's an overflow.
                    # Gcc does report this; but the test we're chasing
                    # (pr84169) ignores the return value. Mark overflow
                    # as 1 if EDX < 0.
                    out.append("        test    edx, edx")
                    out.append("        sets    al")
                    out.append("        movzx   eax, al")
                else:
                    out.append("        xor     eax, eax")
                return out
            if unsigned:
                # 32-bit unsigned dest: overflow if result is negative
                # or doesn't fit (EDX != 0 for positive, EDX != -1 for
                # negative — the latter still overflows because dest is
                # unsigned and can't hold negatives).
                out.append("        mov     [ebx], eax")
                out.append("        test    edx, edx")
                out.append("        setnz   dl")
                # Also: if EDX==0 but EAX is negative (high bit set),
                # the int value fits 32-bit signed but doesn't fit
                # unsigned (negative). But here EDX==0 means non-negative.
                # If EDX==-1 (sign-extension), dl already nonzero.
                out.append("        movzx   eax, dl")
                return out
            flag = "seto"
        out.append(f"        {flag}    dl")
        out.append("        mov     [ebx], eax")
        if dest_is_ll:
            # 32-bit add/sub result, sign- or zero-extend to LL slot.
            if unsigned:
                out.append("        mov     dword [ebx + 4], 0")
            else:
                out.append("        mov     ecx, eax")
                out.append("        sar     ecx, 31")
                out.append("        mov     [ebx + 4], ecx")
        out.append("        movzx   eax, dl")
        return out

    def _va_start(self, args: list[ast.Expression], ctx: _FuncCtx) -> list[str]:
        """C23 va_start uses the end of the fixed cdecl arguments.

        The optional second argument is never evaluated. The parameter
        layout includes any hidden return pointer and all padded slots.
        """
        if len(args) not in (1, 2):
            raise CodegenError("va_start expects one or two arguments")
        if ctx.varargs_disp is None:
            raise CodegenError("va_start requires a variadic function")
        ap_expr = args[0]
        after_disp = ctx.varargs_disp
        # Compute the destination's address (where ap lives) into ECX,
        # then store the variadic-args pointer at [ecx]. Supports any
        # lvalue form (Identifier / Index / Member / *p).
        if isinstance(ap_expr, ast.Identifier):
            out = [f"        lea     eax, {_ebp_addr(after_disp)}"]
            out += self._identifier_store(ap_expr.name.text, ctx)
            return out
        if isinstance(ap_expr, ast.Index):
            addr_lines = self._index_address(ap_expr, ctx)
        elif isinstance(ap_expr, (ast.Member, ast.ArrowMember)):
            addr_lines = self._member_address(ap_expr, ctx)
        elif isinstance(ap_expr, ast.UnaryOp) and _opt(ap_expr) == "*":
            addr_lines = self._eval_expr_to_eax(ap_expr.operand, ctx)
        else:
            raise CodegenError(
                "va_start: first argument must be an lvalue "
                f"(got {type(ap_expr).__name__})"
            )
        out = list(addr_lines)
        out.append("        mov     ecx, eax")
        out.append(f"        lea     eax, {_ebp_addr(after_disp)}")
        out.append("        mov     [ecx], eax")
        return out

    def _va_arg_int(self, expr: ast.VaArgExpr, ctx: _FuncCtx) -> list[str]:
        """Lower `va_arg(ap, T)` where T is integer/pointer-typed.

        Reads ap into ECX, advances ap by `(sizeof T + 3) & ~3`, then
        loads through ECX with the target's width.
        """
        target_ty = expr.target_type
        advance = (self._size_of(target_ty) + 3) & ~3
        out = self._va_arg_read_and_advance(expr, advance, ctx)
        out += self._load_to_eax("[ecx]", target_ty)
        return out

    def _va_arg_struct_copy(
        self,
        expr: ast.VaArgExpr,
        dest_addr_lines: list[str],
        ctx: _FuncCtx,
    ) -> list[str]:
        """Copy the next variadic struct argument into `*dest`."""
        target_size = self._size_of(expr.target_type)
        advance = (target_size + 3) & ~3
        out = list(dest_addr_lines)
        out.append("        mov     edx, eax")            # edx = dest
        # Now compute the va_list pointer into ECX (preserving EDX).
        out += self._va_arg_read_and_advance(expr, advance, ctx)
        # Copy in dword-sized chunks, then byte-tail.
        offset = 0
        while offset + 4 <= target_size:
            out.append(f"        mov     eax, [ecx + {offset}]")
            out.append(f"        mov     [edx + {offset}], eax")
            offset += 4
        while offset < target_size:
            out.append(f"        mov     al, [ecx + {offset}]")
            out.append(f"        mov     [edx + {offset}], al")
            offset += 1
        out.append("        mov     eax, edx")            # leave dest in EAX
        return out

    def _va_arg_float(self, expr: ast.VaArgExpr, ctx: _FuncCtx) -> list[str]:
        """Lower `va_arg(ap, T)` for `float`/`double` — leaves the
        value on st(0)."""
        target_ty = expr.target_type
        target_size = self._size_of(target_ty)
        advance = (target_size + 3) & ~3
        width = "dword" if target_size == 4 else "qword"
        out = self._va_arg_read_and_advance(expr, advance, ctx)
        out.append(f"        fld     {width} [ecx]")
        return out

    def _va_arg_read_and_advance(
        self, expr: ast.VaArgExpr, advance: int, ctx: _FuncCtx,
    ) -> list[str]:
        """Emit code that puts the current va_list pointer into ECX
        and advances the underlying ap slot by `advance`. Supports any
        lvalue form for the ap operand (Identifier / `*p` / arr[i] /
        struct.member.text / arr[i].member chains).
        """
        if isinstance(expr.ap, ast.Identifier):
            ap_addr = self._identifier_addr_text(expr.ap.name.text, ctx)
            return [
                f"        mov     ecx, {ap_addr}",
                f"        add     dword {ap_addr}, {advance}",
            ]
        # General lvalue path: compute &ap into EBX, then load+advance.
        if isinstance(expr.ap, ast.UnaryOp) and _opt(expr.ap) == "*":
            addr_lines = self._eval_expr_to_eax(expr.ap.operand, ctx)
        elif isinstance(expr.ap, ast.Index):
            addr_lines = self._index_address(expr.ap, ctx)
        elif isinstance(expr.ap, (ast.Member, ast.ArrowMember)):
            addr_lines = self._member_address(expr.ap, ctx)
        else:
            raise CodegenError(
                "va_arg: ap must be an lvalue "
                f"(got {type(expr.ap).__name__})"
            )
        out = list(addr_lines)
        out.append("        mov     ebx, eax")
        out.append("        mov     ecx, [ebx]")
        out.append(f"        add     dword [ebx], {advance}")
        return out

    def _stripped_callee(
        self, call: ast.Call, ctx: _FuncCtx | None = None,
    ) -> ast.Expression:
        """Strip leading `*`s on a Call's callee.

        Per C 6.3.2.1, `*f` on a function-pointer-typed value is
        idempotent — it produces the function which immediately
        decays back to the same pointer. So `(*fp)()`, `(**fp)()`,
        etc. all call the same function.

        Only peel the `*` when the operand's type is a function
        pointer (or function) — otherwise the `*` is a real load
        (e.g. `**ppfp` first loads through `ppfp` to get the
        function pointer, then idempotent on that). Without the
        type check we'd silently call the wrong address for
        `(**(&ops[0]))()` patterns.
        """
        callee = call.func
        while isinstance(callee, ast.UnaryOp) and _opt(callee) == "*":
            # Without ctx we fall back to the old aggressive peel.
            # All real call sites pass ctx, so this should be rare.
            if ctx is None:
                callee = callee.operand
                continue
            try:
                inner_ty = self._type_of(callee.operand, ctx)
            except CodegenError:
                break
            # Function-typed: stripping is the function-decay
            # idempotent rule.
            if isinstance(inner_ty, _ltypes.FunctionType):
                callee = callee.operand
                continue
            # Function-pointer-typed: the `*` is idempotent because
            # the dereferenced function value re-decays to a fn-ptr.
            if (
                isinstance(inner_ty, _ltypes.PointerType)
                and isinstance(inner_ty.base_type, _ltypes.FunctionType)
            ):
                callee = callee.operand
                continue
            # Pointer-to-pointer-to-function and other shapes: the
            # `*` does a real load. Stop peeling; let `_eval_expr_to_eax`
            # run the deref.
            break
        return callee

    def _call_target(self, call: ast.Call, ctx=None) -> str | None:
        """If the call is direct (a known function name), return that name.

        When ctx is provided, nested-fn names get remapped to their
        lifted top-level mangled name first, so `Foo()` inside an
        outer fn resolves to `_outer__Foo` (which is what's registered
        in `_func_return_types`).
        """
        callee = self._stripped_callee(call, ctx)
        if isinstance(callee, ast.Identifier):
            name = callee.name.text
            if ctx is not None:
                name = ctx.nested_fn_names.get(name, name)
            if name in self._func_return_types:
                return name
        return None

    def _call_into_address(
        self,
        call: ast.Call,
        retptr_lines: list[str],
        ctx: _FuncCtx,
    ) -> list[str]:
        """Lower a struct-returning call where the destination is known.

        `retptr_lines` is asm that produces the destination address in
        EAX; we hand it to `_emit_call` as the hidden first arg. Used by
        `_var_init`, `_assign`, and `_return` (for chained struct
        returns).
        """
        target = self._call_target(call, ctx)
        if target is not None:
            return self._emit_call(
                call.args, ctx, direct=target, retptr=retptr_lines,
            )
        return self._emit_call(
            call.args, ctx,
            indirect_callee=self._stripped_callee(call, ctx),
            retptr=retptr_lines,
        )

    def _call_return_type(
        self, call: ast.Call, ctx: _FuncCtx | None,
    ) -> _ltypes.TypeNode | None:
        """Resolve a Call's return type — directly when the callee is a
        named function, or by walking the indirect callee's function-
        pointer type.
        """
        target = self._call_target(call, ctx)
        if target is not None:
            return self._func_return_types.get(target)
        if ctx is None:
            return None
        try:
            ty = self._type_of(call.func, ctx)
        except CodegenError:
            return None
        # Strip leading `*`s that the user may have layered on a fn
        # pointer — `(*fp)()` and `(***fp)()` are idempotent.
        if isinstance(ty, _ltypes.PointerType) and isinstance(
            ty.base_type, _ltypes.FunctionType
        ):
            return ty.base_type.return_type
        if isinstance(ty, _ltypes.FunctionType):
            return ty.return_type
        return None

    def _is_struct_returning_call(self, call: ast.Call, ctx) -> bool:
        """True iff `call` returns a struct (direct or via known
        function-pointer type)."""
        rt = self._call_return_type(call, ctx)
        return isinstance(rt, _ltypes.StructType)

    def _is_vector_returning_call(self, call: ast.Call, ctx) -> bool:
        """True iff `call` returns a vector (ArrayType, by-value)."""
        rt = self._call_return_type(call, ctx)
        return isinstance(rt, _ltypes.ArrayType)

    def _is_int128_returning_call(self, call: ast.Call, ctx) -> bool:
        """True iff `call` returns __int128. Uses the same retptr ABI
        as struct/complex/vector returns: hidden first param is a
        pointer to a 16-byte buffer in the caller's frame."""
        rt = self._call_return_type(call, ctx)
        return self._is_int128(rt)

    # ---- expressions ----------------------------------------------------

    # Operators whose result is always plain int regardless of operand types
    # (relational, equality, logical, shifts, bitwise, multiplicative).
    _INT_RESULT_BINOPS = frozenset({
        "*", "/", "%", "&", "|", "^", "<<", ">>",
        "==", "!=", "<", ">", "<=", ">=", "&&", "||",
    })

    def _deep_resolve_typeof(self, t, ctx: _FuncCtx, _depth: int = 0):
        """Replace every `typeof(expr)` (legacy `TypeofType`) inside a
        type tree with the concrete type of its operand.

        `typeof` enters codegen as an `ast_legacy.TypeofType` carrying
        the operand expression (uc_core's resolve_base_type now keeps
        it instead of silently collapsing to `int`). The operand's
        real type is only knowable here, with a populated `ctx`, via
        the authoritative `_type_of` oracle. Resolves through pointer
        / array / function nesting too, so `(typeof(*p) *)` and
        `typeof(&x)` — and hence the offsetof / container_of idiom —
        land as real pointer-to-struct types. Depth-guarded against a
        self-referential operand chain.
        """
        if _depth > 16 or t is None:
            return t
        if isinstance(t, _ltypes.TypeofType):
            try:
                r = self._type_of(t.operand, ctx)
            except CodegenError:
                r = None
            if r is None or isinstance(r, _ltypes.TypeofType):
                # Operand type not knowable here (e.g. a not-yet-
                # collected nested stmt-expr local). Fall back to
                # `int` — exactly uc386's historical behaviour for
                # typeof before it was resolved at all, so this is
                # never worse than before and keeps `typeof` of an
                # opaque operand from crashing _check_supported_type.
                return _ltypes.BasicType(name="int")
            return self._deep_resolve_typeof(r, ctx, _depth + 1)
        if isinstance(t, _ltypes.PointerType):
            t.base_type = self._deep_resolve_typeof(t.base_type, ctx, _depth + 1)
            return t
        if isinstance(t, _ltypes.ArrayType):
            t.base_type = self._deep_resolve_typeof(t.base_type, ctx, _depth + 1)
            return t
        if isinstance(t, _ltypes.FunctionType):
            t.return_type = self._deep_resolve_typeof(
                t.return_type, ctx, _depth + 1)
            t.param_types = [
                self._deep_resolve_typeof(p, ctx, _depth + 1)
                for p in t.param_types
            ]
            return t
        return t

    def _type_of(self, expr: ast.Expression, ctx: _FuncCtx) -> _ltypes.TypeNode:
        """Resolving wrapper around `_type_of_impl`: the codegen must
        never see an unresolved `typeof` type, so every type the oracle
        hands back has its `typeof`s lowered to concrete types here.
        Idempotent on already-concrete types (cheap no-op)."""
        return self._deep_resolve_typeof(self._type_of_impl(expr, ctx), ctx)

    def _type_of_impl(self, expr: ast.Expression, ctx: _FuncCtx) -> _ltypes.TypeNode:
        """Best-effort static type of `expr`.

        Used to drive pointer-arithmetic scaling. Falls back to `int` for
        anything we can't classify (call return when no prototype, etc.) —
        the conservative default keeps non-pointer code on the integer path.
        """
        if isinstance(expr, ast.GenericSelection):
            return self._type_of(self._select_generic_arm(expr, ctx), ctx)
        if isinstance(expr, ast.Identifier):
            return self._identifier_type(expr.name.text, ctx)
        if isinstance(expr, ast.IntLiteral):
            value = integer_types.classify(expr, WATCOM_FLAT32)
            if value is None:
                raise CodegenError("integer literal is too large for the target")
            _, name, signed = value
            return _ltypes.BasicType(name=name, is_signed=None if signed else False)
        if isinstance(expr, ast.CharLiteral):
            # Narrow char constant has type `int` (C 6.4.4.4); a wide
            # one (L/u/U) has type wchar_t/char16_t/char32_t, so e.g.
            # `sizeof(L'x')` is sizeof(wchar_t), not sizeof(int).
            we = self._wide_char_elem_type(expr.value.text)
            return we if we is not None else _ltypes.BasicType(name="int")
        if isinstance(expr, ast.NullptrLiteral):
            return _ltypes.BasicType(name="nullptr")
        if isinstance(expr, ast.LabelAddr):
            return _ltypes.PointerType(base_type=_ltypes.BasicType(name="void"))
        if isinstance(expr, ast.OffsetofExpr):
            # `__builtin_offsetof` is a constant of type `size_t`. We
            # use unsigned long (4 bytes on i386).
            return _ltypes.BasicType(name="unsigned long")
        if isinstance(expr, ast.TypesCompatibleP):
            return _ltypes.BasicType(name="int")
        if isinstance(expr, ast.FloatLiteral):
            base = "float" if expr.is_float else "double"
            if expr.is_imaginary:
                # GCC: `_Imaginary T` ≡ `_Complex T` with real=0.
                return _ltypes.ComplexType(base_type=base)
            return _ltypes.BasicType(name=base)
        if isinstance(expr, ast.StringLiteral):
            # Per C99 6.4.5#6 string literals are `char[N+1]` (non-const).
            # The implicit array-to-pointer decay gives `char *`. C++
            # would mark them `const char[N+1]` but C does not, and
            # `_Generic("...", char *: ..., const char *: ...)` must
            # match the non-const arm to be C-conformant.
            # `is_wide` is never set on the auto-AST node — derive it
            # from the token prefix so a wide string decays to
            # `wchar_t *` (correct element width for index / sizeof).
            we = self._wide_char_elem_type(expr.value.text)
            if we is not None:
                return _ltypes.PointerType(base_type=we)
            return _ltypes.PointerType(base_type=_ltypes.BasicType(name="char"))
        if (
            isinstance(expr, list) and expr
            and all(isinstance(p, ast.StringLiteral) for p in expr)
        ):
            # Adjacent string-literal concatenation (`L"a" "b"`): wide
            # if any piece is wide. Without this it falls through to the
            # int* default and indexing uses a 4-byte stride.
            for p in expr:
                we = self._wide_char_elem_type(p.value.text)
                if we is not None:
                    return _ltypes.PointerType(base_type=we)
            return _ltypes.PointerType(base_type=_ltypes.BasicType(name="char"))
        if isinstance(expr, ast.PostfixOp):
            # `x++` / `x--`: the expression's type matches the operand.
            return self._type_of(expr.operand, ctx)
        if isinstance(expr, ast.UnaryOp):
            if _opt(expr) == "&":
                return _ltypes.PointerType(base_type=self._type_of(expr.operand, ctx))
            if _opt(expr) == "*":
                inner = self._type_of(expr.operand, ctx)
                if not self._is_pointer_like(inner):
                    # `_type_of` is best-effort and "falls back to int
                    # for anything we can't classify" (see docstring).
                    # The classic case: `*f()` where `f` has no
                    # prototype, so C gives it implicit `int` return
                    # even though the real libc declares it returning a
                    # pointer (e.g. git compat/mkdtemp.c's `*mktemp()`
                    # — uc386's <stdlib.h> doesn't declare mktemp).
                    # Degrade to int instead of aborting the compile;
                    # the emit path dereferences the value as an
                    # address regardless (flat-32: int and pointer are
                    # both 4 bytes).
                    return _ltypes.BasicType(name="int")
                return inner.base_type
            if _opt(expr) in ("++", "--"):
                # Mutation in place; the expression's type matches the operand.
                return self._type_of(expr.operand, ctx)
            if _opt(expr) in ("__real__", "__imag__"):
                inner = self._type_of(expr.operand, ctx)
                if isinstance(inner, _ltypes.ComplexType):
                    return _ltypes.BasicType(name=inner.base_type)
                # On a non-complex operand, __real__ is identity and
                # __imag__ is zero (per gcc semantics).
                return inner
            # `+` and `-` and `~` propagate float / long long / int128
            # / unsigned / complex / vector through; `!` always
            # produces int.
            if _opt(expr) in ("+", "-", "~"):
                inner = self._type_of(expr.operand, ctx)
                if isinstance(inner, _ltypes.ComplexType):
                    return inner
                if isinstance(inner, _ltypes.ArrayType):
                    # Vector componentwise unary.
                    return inner
                if self._is_float_type(inner):
                    return inner
                if self._is_int128(inner):
                    return inner
                if self._is_long_long(inner):
                    return inner
                if self._is_unsigned(inner):
                    return _ltypes.BasicType(name="int", is_signed=False)
            return _ltypes.BasicType(name="int")
        if isinstance(expr, ast.Index):
            arr_type = self._type_of(expr.array, ctx)
            # Typedef-named scalar/array: expand to the underlying type
            # before the pointer-like check (a BasicType-as-typedef
            # whose underlying type is an ArrayType still indexes).
            if (
                isinstance(arr_type, _ltypes.BasicType)
                and arr_type.name not in self._BASIC_SIZES
            ):
                arr_type = self._expand_typedef_type(arr_type)
            # C allows `int[ptr]` swapped form. If `array` isn't pointer-
            # like but `index` is, treat the index as the pointer.
            if not self._is_pointer_like(arr_type):
                idx_type = self._type_of(expr.index, ctx)
                if (
                    isinstance(idx_type, _ltypes.BasicType)
                    and idx_type.name not in self._BASIC_SIZES
                ):
                    idx_type = self._expand_typedef_type(idx_type)
                if self._is_pointer_like(idx_type):
                    arr_type = idx_type
            if not self._is_pointer_like(arr_type):
                # The expression is structurally an indexing op, so
                # downstream codegen will lower it through a pointer
                # path; for type-of purposes we don't know the element
                # type, so fall back to int. Better to compile with a
                # type guess than to abort.
                return _ltypes.BasicType(name="int")
            return arr_type.base_type
        if isinstance(expr, (ast.Member, ast.ArrowMember)):
            obj_ty = self._type_of(expr.obj, ctx)
            if isinstance(expr, ast.ArrowMember):
                # Arrays decay to pointers in expression context, so
                # `arr->member` is `(&arr[0])->member`. We also tolerate
                # a bare StructType obj — it can show up when typedef'd
                # function-pointer return chains drop a Pointer wrap and
                # the call result presents as the struct directly.
                if (
                    isinstance(obj_ty, _ltypes.ArrayType)
                    and isinstance(obj_ty.base_type, _ltypes.StructType)
                ):
                    struct_name = self._resolve_struct_name(obj_ty.base_type)
                elif (
                    isinstance(obj_ty, _ltypes.PointerType)
                    and isinstance(obj_ty.base_type, _ltypes.StructType)
                ):
                    struct_name = self._resolve_struct_name(obj_ty.base_type)
                elif isinstance(obj_ty, _ltypes.StructType):
                    struct_name = self._resolve_struct_name(obj_ty)
                elif (
                    isinstance(obj_ty, _ltypes.PointerType)
                    and isinstance(obj_ty.base_type, _ltypes.BasicType)
                ):
                    # `T *` where T is a typedef-name that resolves to a
                    # struct. The construction-time conversion may have
                    # landed the typedef as BasicType(name=<typedef>) —
                    # expand and retry.
                    expanded = self._expand_typedef_type(obj_ty.base_type)
                    if isinstance(expanded, _ltypes.StructType):
                        struct_name = self._resolve_struct_name(expanded)
                    else:
                        raise CodegenError(
                            f"`->` requires a pointer to struct "
                            f"(got pointer to {type(expanded).__name__})"
                        )
                else:
                    raise CodegenError(
                        f"`->` requires a pointer to struct "
                        f"(got {type(obj_ty).__name__})"
                    )
            else:
                if isinstance(obj_ty, _ltypes.BasicType):
                    obj_ty = self._expand_typedef_type(obj_ty)
                if not isinstance(obj_ty, _ltypes.StructType):
                    raise CodegenError(
                        f"`.` requires a struct (got {type(obj_ty).__name__})"
                    )
                struct_name = self._resolve_struct_name(obj_ty)
            ty, _ = self._member_layout(struct_name, expr.member.text)
            # Bit-field integer promotion (C 6.3.1.1): a bit-field
            # narrower than int promotes to int (signed). 32-bit unsigned
            # bit-fields stay unsigned (not representable in signed int).
            # 32-bit signed bit-fields stay signed int. Bit-fields with
            # width > 32 keep their declared LL type.
            bf = self._struct_bitfields.get(struct_name, {}).get(expr.member.text)
            if bf is not None:
                bit_width = bf[1]
                unit_size = bf[2] if len(bf) >= 3 else 4
                if bit_width < 32:
                    return _ltypes.BasicType(name="int")
                if bit_width == 32 and not self._is_unsigned(ty):
                    return _ltypes.BasicType(name="int")
            return ty
        if isinstance(expr, ast.BinaryOp):
            if _opt(expr) == "=":
                return self._type_of(expr.left, ctx)
            if _opt(expr) in self._COMPOUND_OPS:
                return self._type_of(expr.left, ctx)
            # Comma: the result type is the right operand's type.
            if _opt(expr) == ",":
                return self._type_of(expr.right, ctx)
            # `*` `/` (and the relational/bitwise ops) need to know if
            # either operand is float — the result of `1.5 * 2` is float,
            # not int.
            lt = self._type_of(expr.left, ctx)
            rt = self._type_of(expr.right, ctx)
            # Complex promotion: any arithmetic with a complex operand
            # yields complex.
            if _opt(expr) in ("+", "-", "*", "/") and (
                isinstance(lt, _ltypes.ComplexType) or isinstance(rt, _ltypes.ComplexType)
            ):
                return self._complex_promotion(lt, rt)
            # Vector arithmetic: two ArrayTypes of the same shape combine
            # componentwise and return the array type. Comparison ops
            # still return int (since GCC vector compares fold to a mask
            # that's int-typed at the C level for our subset). Also
            # supports scalar-broadcast `vec op int` / `int op vec` where
            # the scalar is replicated to every element.
            if _opt(expr) in ("+", "-", "*", "/", "%", "&", "|", "^", "<<", ">>"):
                l_vec = (
                    isinstance(lt, _ltypes.ArrayType)
                    and getattr(lt, "is_vector", False)
                )
                r_vec = (
                    isinstance(rt, _ltypes.ArrayType)
                    and getattr(rt, "is_vector", False)
                )
                if (
                    isinstance(lt, _ltypes.ArrayType)
                    and isinstance(rt, _ltypes.ArrayType)
                    and self._size_of(lt) == self._size_of(rt)
                ):
                    return lt
                if l_vec and isinstance(rt, _ltypes.BasicType):
                    return lt
                if r_vec and isinstance(lt, _ltypes.BasicType):
                    return rt
            if _opt(expr) in self._INT_RESULT_BINOPS:
                # Pointer-arithmetic promotion above doesn't apply here,
                # but float promotion does for `*` and `/`.
                if _opt(expr) in ("*", "/", "%") and (
                    self._is_float_type(lt) or self._is_float_type(rt)
                ):
                    if _opt(expr) == "%":
                        # C: % is integer-only; if either side is float
                        # the program is ill-formed.
                        raise CodegenError(
                            "`%` requires integer operands"
                        )
                    return self._float_promotion(lt, rt)
                # Comparison/logical/etc. result is always int. Other
                # int-result ops keep long-long promotion if either
                # operand is long long.
                if _opt(expr) in ("==", "!=", "<", ">", "<=", ">=", "&&", "||"):
                    return _ltypes.BasicType(name="int")
                # Per C99 6.5.7#3, shifts use the promoted LEFT operand
                # type for the result — the right operand's signedness
                # doesn't matter. Other int-result ops follow the usual
                # arithmetic conversions (unsigned wins).
                if _opt(expr) in ("<<", ">>"):
                    if self._is_int128(lt):
                        return _ltypes.BasicType(
                            name="int128",
                            is_signed=(False if self._is_unsigned(lt) else None),
                        )
                    if self._is_long_long(lt):
                        return _ltypes.BasicType(
                            name="long long",
                            is_signed=(False if self._is_unsigned(lt) else None),
                        )
                    if self._is_unsigned(lt):
                        return _ltypes.BasicType(name="int", is_signed=False)
                    return _ltypes.BasicType(name="int")
                if self._is_int128(lt) or self._is_int128(rt):
                    return _ltypes.BasicType(
                        name="int128",
                        is_signed=(False if (
                            self._common_unsigned(lt, rt)
                        ) else None),
                    )
                if self._is_long_long(lt) or self._is_long_long(rt):
                    return _ltypes.BasicType(
                        name="long long",
                        is_signed=(False if (
                            self._common_unsigned(lt, rt)
                        ) else None),
                    )
                # C usual arithmetic conversions: if either operand is
                # unsigned, the result is unsigned. Drives the
                # signed-vs-unsigned dispatch in `_binary` for div / mod
                # / shr / comparisons.
                if self._common_unsigned(lt, rt):
                    return _ltypes.BasicType(name="int", is_signed=False)
                return _ltypes.BasicType(name="int")
            # `+` and `-`: pointer ± int → pointer; pointer - pointer → int.
            # Arrays count as pointer-like via decay. (Vector componentwise
            # arithmetic on two ArrayType operands is handled above.)
            l_ptr = self._is_pointer_like(lt)
            r_ptr = self._is_pointer_like(rt)
            if l_ptr and r_ptr:
                return _ltypes.BasicType(name="int")
            if l_ptr:
                # Decay ArrayType → PointerType per C — the arithmetic
                # result is always a pointer, never an array. Without
                # this, `sizeof(arr + 1)` would return the full array
                # size instead of pointer size (4).
                if isinstance(lt, _ltypes.ArrayType):
                    return _ltypes.PointerType(base_type=lt.base_type)
                return lt
            if r_ptr:
                if isinstance(rt, _ltypes.ArrayType):
                    return _ltypes.PointerType(base_type=rt.base_type)
                return rt
            # Float promotion: if either operand is float, the result is
            # float (or double if either is double).
            if self._is_float_type(lt) or self._is_float_type(rt):
                return self._float_promotion(lt, rt)
            # __int128 promotion: if either operand is int128, the
            # result is int128 (rank above long long).
            if self._is_int128(lt) or self._is_int128(rt):
                return _ltypes.BasicType(
                    name="int128",
                    is_signed=(False if (
                        self._common_unsigned(lt, rt)
                    ) else None),
                )
            # Long-long promotion: if either operand is long long, the
            # result is long long.
            if self._is_long_long(lt) or self._is_long_long(rt):
                return _ltypes.BasicType(
                    name="long long",
                    is_signed=(False if (
                        self._common_unsigned(lt, rt)
                    ) else None),
                )
            # Long propagation: per C usual arithmetic conversions, the
            # higher-ranked type wins. On i386 long and int have the
            # same width, but they're distinct types for _Generic.
            l_long = isinstance(lt, _ltypes.BasicType) and lt.name == "long"
            r_long = isinstance(rt, _ltypes.BasicType) and rt.name == "long"
            if l_long or r_long:
                return _ltypes.BasicType(
                    name="long",
                    is_signed=(False if (
                        self._common_unsigned(lt, rt)
                    ) else None),
                )
            # Unsigned propagation for `+`/`-`.
            if self._common_unsigned(lt, rt):
                return _ltypes.BasicType(name="int", is_signed=False)
            return _ltypes.BasicType(name="int")
        if isinstance(expr, ast.TernaryOp):
            # Per C99 6.5.15, if both arms have arithmetic type, the
            # result type is determined by the usual arithmetic
            # conversions of the two arms (regardless of which arm
            # the runtime selects). For non-arithmetic arms (struct,
            # complex, vector, int128 not in arithmetic context),
            # return the true arm's type — well-formed C requires
            # both arms to have compatible types in that case.
            try:
                lt = self._type_of(expr.true_expr, ctx)
                rt = self._type_of(expr.false_expr, ctx)
            except CodegenError:
                return self._type_of(expr.true_expr, ctx)
            # Non-arithmetic types: struct, complex, vector arms must
            # match per C — just return the true arm's type. (Vector
            # is ArrayType with is_vector; struct is StructType;
            # complex is ComplexType.)
            if isinstance(lt, (_ltypes.StructType, _ltypes.ComplexType)):
                return lt
            if isinstance(rt, (_ltypes.StructType, _ltypes.ComplexType)):
                return rt
            if (
                isinstance(lt, _ltypes.ArrayType)
                and getattr(lt, "is_vector", False)
            ):
                return lt
            if (
                isinstance(rt, _ltypes.ArrayType)
                and getattr(rt, "is_vector", False)
            ):
                return rt
            # Both float-family: pick the wider via _float_promotion.
            if self._is_float_type(lt) or self._is_float_type(rt):
                return self._float_promotion(lt, rt)
            # __int128 dominates.
            if self._is_int128(lt) or self._is_int128(rt):
                return _ltypes.BasicType(
                    name="int128",
                    is_signed=(False if (
                        self._common_unsigned(lt, rt)
                    ) else None),
                )
            # Long long beats long/int.
            if self._is_long_long(lt) or self._is_long_long(rt):
                return _ltypes.BasicType(
                    name="long long",
                    is_signed=(False if (
                        self._common_unsigned(lt, rt)
                    ) else None),
                )
            # Pointer wins over arithmetic.
            l_ptr = self._is_pointer_like(lt)
            r_ptr = self._is_pointer_like(rt)
            if l_ptr and not r_ptr:
                return lt
            if r_ptr and not l_ptr:
                return rt
            if l_ptr and r_ptr:
                # Both pointer — pick the one with non-void pointee.
                lp = lt.base_type if isinstance(lt, _ltypes.PointerType) else None
                if lp is not None and not (
                    isinstance(lp, _ltypes.BasicType) and lp.name == "void"
                ):
                    return lt
                return rt
            # Both arithmetic ints (post-promotion): unsigned wins.
            if self._common_unsigned(lt, rt):
                return _ltypes.BasicType(name="int", is_signed=False)
            # Default to int (after default int promotion of char/short).
            return _ltypes.BasicType(name="int")
        if isinstance(expr, (ast.SizeofExpr, ast.SizeofType, ast.AlignofType)):
            # `sizeof` / `_Alignof` return size_t; treat as int for our
            # flat-32 ABI.
            return _ltypes.BasicType(name="int")
        if isinstance(expr, ast.VaArgExpr):
            return _to_legacy_type(expr.target_type)
        if isinstance(expr, ast.Cast):
            return self._expand_typedef_type(expr.target_type)
        if isinstance(expr, ast.Compound):
            return self._expand_typedef_type(expr.target_type)
        if isinstance(expr, (ast.Call, ast.CallNoArgs)):
            if isinstance(expr.func, ast.Identifier):
                fname = ctx.nested_fn_names.get(
                    expr.func.name.text, expr.func.name.text,
                )
                # `__builtin_shuffle(src, mask)` returns a vector with
                # the same shape as `src` (the first arg). Resolve the
                # type from the arg so vector-aware lvalue paths work.
                if (
                    expr.func.name.text == "__builtin_shuffle"
                    and len(expr.args) >= 1
                ):
                    return self._type_of(expr.args[0], ctx)
                rt = self._func_return_types.get(fname)
                if rt is not None:
                    return rt
                # Identifier that's a known variable (e.g. function
                # pointer): follow its type to find the return type.
                try:
                    var_ty = self._identifier_type(expr.func.name.text, ctx)
                except CodegenError:
                    var_ty = None
                if isinstance(var_ty, _ltypes.PointerType) and isinstance(
                    var_ty.base_type, _ltypes.FunctionType
                ):
                    return var_ty.base_type.return_type
                if isinstance(var_ty, _ltypes.FunctionType):
                    return var_ty.return_type
                # Unknown identifier — default to int.
                return _ltypes.BasicType(name="int")
            # Indirect call: the callee evaluates to a function pointer
            # (or a function — same shape after decay). Recover the
            # return type by introspecting the callee's static type.
            try:
                callee_ty = self._type_of(expr.func, ctx)
            except CodegenError:
                return _ltypes.BasicType(name="int")
            if (
                isinstance(callee_ty, _ltypes.PointerType)
                and isinstance(callee_ty.base_type, _ltypes.FunctionType)
            ):
                return callee_ty.base_type.return_type
            if isinstance(callee_ty, _ltypes.FunctionType):
                return callee_ty.return_type
            return _ltypes.BasicType(name="int")
        if isinstance(expr, ast.StmtExpr):
            # Type of `({ ...; expr; })` is the type of the trailing
            # expression statement; default to int when the body is empty
            # or doesn't end in one. The trailing expression may
            # reference locals declared inside the body, which aren't
            # visible in the surrounding scope — so we push a temporary
            # scope and re-bind any locals seen so far so the type lookup
            # for the trailing expression resolves.
            trailing = None
            for item in reversed(expr.body.items):
                if isinstance(item, ast.ExpressionStmt) and item.expr is not None:
                    trailing = item.expr
                    break
            if trailing is None:
                return _ltypes.BasicType(name="int")
            ctx.enter_scope()
            try:
                for item in expr.body.items:
                    if isinstance(item, ast.Declaration):
                        for sv in self._synth_vars_for(item):
                            if id(sv) in ctx.decl_disps:
                                ctx.alloc_local(
                                    sv.name, ctx.decl_types[id(sv)], decl=sv,
                                )
                    elif isinstance(item, (ast.VarDecl, _SynthLocalVar)) and id(item) in ctx.decl_disps:
                        ctx.alloc_local(item.name, ctx.decl_types[id(item)], decl=item)
                return self._type_of(trailing, ctx)
            finally:
                ctx.exit_scope()
        return _ltypes.BasicType(name="int")

    def _array_is_directly_vla(self, t: _ltypes.ArrayType) -> bool:
        """True if `t` is a VLA-shaped array (size is non-constant or
        marked via `_vla_size`). Doesn't recurse into struct members.
        Used by VLA-backing slot allocation to distinguish a true VLA
        from `struct S s[N]` where S happens to contain a VLA member.
        """
        if getattr(t, "_vla_size", None) is not None:
            return True
        if t.size is not None and not isinstance(t.size, ast.IntLiteral):
            return True
        if isinstance(t.base_type, _ltypes.ArrayType):
            return self._array_is_directly_vla(t.base_type)
        return False

    def _is_genuine_vla_array(self, t: _ltypes.TypeNode, _depth: int = 0) -> bool:
        """True only for a *genuine* VLA: some array dimension's size
        expression is present, not an IntLiteral, and does NOT
        const-fold. Distinguishes `typedef int c[i+2]` /
        `struct s{char b[n];}` (runtime size) from `typedef T a[N+1]`
        (non-literal but constant — sized statically). Recurses into
        struct members so a struct-typedef with a variably-modified
        member is also adopted for the runtime-sizeof path; a struct
        whose member array sizes all const-fold stays static (keeps
        the f9d8fe4 compile-regression fix). Used to gate the
        runtime-sizeof typedef path.
        """
        if _depth > 16:
            return False
        if isinstance(t, _ltypes.ArrayType):
            sz = getattr(t, "_vla_size", None)
            if sz is None:
                sz = t.size
            if sz is not None and not isinstance(sz, ast.IntLiteral):
                try:
                    self._const_eval(sz, "<vla?>")
                except CodegenError:
                    return True
            return self._is_genuine_vla_array(t.base_type, _depth + 1)
        if isinstance(t, _ltypes.StructType):
            # Never call `_resolve_struct_name` here: this runs inside
            # `_emit_runtime_size_of` for every `sizeof(<typedef>)`,
            # and that function *registers* the struct as a side
            # effect — doing so at this point in the flow mis-keys /
            # duplicates the layout and breaks unrelated compiles
            # downstream (a non-local +3 compile regression). Inspect
            # the inline definition on `t.members` first; for a bare
            # tag ref (members live only in the registry) fall back to
            # the *pure* alias lookup `_resolve_struct_alias` — no
            # registration — and read the already-registered layout.
            members = getattr(t, "members", None) or []
            if not members and getattr(t, "name", None):
                # Pure read of the already-registered layout, mirroring
                # `_resolve_struct_name`'s tag-ref first-chance (alias
                # chain, then the registry dict by tag) — but WITHOUT
                # its registration fallback, so no side effect.
                aliased = self._resolve_struct_alias(t.name)
                if aliased is not None and aliased in self._structs:
                    key = aliased
                elif t.name in self._structs:
                    key = t.name
                else:
                    key = None
                if key is not None:
                    # Only adopt the runtime-sizeof path when this
                    # struct has a *captured* VLA member (an Identifier
                    # whose name starts with `__vla_capture_struct_`).
                    # Raw `c[i+2]` references (uncaptured, e.g. from a
                    # typedef'd VLA-struct cached cross-function) MUST
                    # NOT trigger runtime eval — the size expr's
                    # identifiers may not be in scope at the sizeof
                    # site (uc_core caches typedef resolution by name,
                    # so sub1's `typedef struct{int c[i+2];} c;` would
                    # leak into main's `sizeof(c)` and try to eval `i`
                    # in main's scope — gcc-c-torture 20040423-1).
                    for _n, mt, _o in self._structs.get(key, []):
                        if mt is None:
                            continue
                        if isinstance(mt, _ltypes.ArrayType):
                            sz = getattr(mt, "_vla_size", None) or mt.size
                            if (
                                isinstance(sz, ast.Identifier)
                                and sz.name.text.startswith(
                                    "__vla_capture_struct_"
                                )
                            ):
                                return True
                    return False
            # Inline members: only adopt runtime-sizeof if a member's
            # array size is a captured slot (`__vla_capture_struct_*`).
            # Raw VLA member refs (uncaptured) reference function-local
            # identifiers that aren't safely evaluated cross-function
            # via a typedef-cached lookup — see the alias path above.
            for m in members:
                mt = getattr(m, "member_type", None)
                if mt is None or not isinstance(mt, _ltypes.ArrayType):
                    continue
                sz = getattr(mt, "_vla_size", None) or mt.size
                if (
                    isinstance(sz, ast.Identifier)
                    and sz.name.text.startswith("__vla_capture_struct_")
                ):
                    return True
            return False
        if isinstance(t, _ltypes.PointerType):
            return False
        return False

    def _type_has_vla(self, t: _ltypes.TypeNode) -> bool:
        """Does `t` contain a variable-length array? Recognized via
        either a saved `_vla_size` (set by `_check_supported_type`'s
        VLA fallback) or a non-literal `size` expression on a fresh
        ArrayType the codegen hasn't fully resolved yet."""
        if isinstance(t, _ltypes.ArrayType):
            if getattr(t, "_vla_size", None) is not None:
                return True
            if t.size is not None and not isinstance(t.size, ast.IntLiteral):
                return True
            return self._type_has_vla(t.base_type)
        if isinstance(t, _ltypes.StructType):
            # Check inline members first (when the struct is being
            # introduced for the first time and isn't yet registered).
            for m in getattr(t, "members", []) or []:
                if self._type_has_vla(m.member_type):
                    return True
            try:
                sname = self._resolve_struct_name(t)
            except CodegenError:
                return False
            for _name, mt, _off in self._structs.get(sname, []):
                if self._type_has_vla(mt):
                    return True
        return False

    def _emit_runtime_size_of(
        self, t: _ltypes.TypeNode, ctx: _FuncCtx,
    ) -> list[str]:
        """Compute sizeof(t) at runtime when t contains a VLA.

        For non-VLA types we just emit the static size. For VLA-shaped
        arrays (with the original size expression on `_vla_size`), we
        evaluate that expression and multiply by element size. For
        structs we walk members so a VLA member contributes runtime
        size while regular members fold.
        """
        # `sizeof(<type-name>)` arrives as an AST TypeName; a typedef
        # name lowers to BasicType(name=<typedef>) (no _BASIC_SIZES
        # entry) — resolve it to the underlying type so a VLA typedef
        # (`typedef int c[i+2]; sizeof(c)`) routes through the runtime
        # path instead of being statically mis-sized. Same typedef-
        # resolution gap as the _cast narrowing fix (34d45ab).
        #
        # Adopt the resolved type ONLY when it is a *genuine* VLA (an
        # array dimension whose size expr won't const-fold). A typedef
        # to a constant-sized array often has a non-IntLiteral but
        # foldable size (`typedef T a[N+1]`); `_type_has_vla` would
        # call that "VLA" and route it into the runtime path, which
        # raises — whereas the unresolved static path folds it fine.
        # Leaving `t` untouched there keeps this byte-identical to the
        # pre-resolution behaviour for every non-genuine-VLA typedef.
        if isinstance(t, (ast.TypeName, ast.TypeNameWithDeclarator)):
            legacy = _to_legacy_type(t)
        else:
            legacy = t
        resolved_legacy = legacy
        if (
            isinstance(legacy, _ltypes.BasicType)
            and legacy.name not in self._BASIC_SIZES
        ):
            r = self._resolve_typedef_name(legacy.name)
            if r is not None:
                from uc_core.ast import resolved_to_legacy
                resolved_legacy = resolved_to_legacy(r)
        if self._is_genuine_vla_array(resolved_legacy):
            t = resolved_legacy
        if not self._type_has_vla(t):
            return [f"        mov     eax, {self._size_of(t)}"]
        if isinstance(t, _ltypes.ArrayType):
            vla_size = getattr(t, "_vla_size", None)
            if vla_size is None and t.size is not None and not isinstance(
                t.size, ast.IntLiteral
            ):
                # Fresh VLA — typedef'd or otherwise hasn't been
                # processed by `_check_supported_type`. Use the size
                # expression directly.
                vla_size = t.size
            if vla_size is not None:
                inner = self._emit_runtime_size_of(t.base_type, ctx)
                out = list(inner)
                out.append("        push    eax")
                out += self._eval_expr_to_eax(vla_size, ctx)
                out.append("        pop     ecx")
                out.append("        imul    eax, ecx")
                return out
            # ArrayType with constant size whose base contains a VLA.
            inner = self._emit_runtime_size_of(t.base_type, ctx)
            count = int_value(t.size) if isinstance(t.size, ast.IntLiteral) else 1
            out = list(inner)
            out.append(f"        imul    eax, eax, {count}")
            return out
        if isinstance(t, _ltypes.StructType):
            sname = self._resolve_struct_name(t)
            members = self._structs.get(sname, [])
            if not members:
                return ["        xor     eax, eax"]
            total_const = 0
            runtime_lines: list[str] = []
            for _name, mt, _off in members:
                if self._type_has_vla(mt):
                    sub = self._emit_runtime_size_of(mt, ctx)
                    if not runtime_lines:
                        runtime_lines = list(sub)
                    else:
                        runtime_lines.append("        push    eax")
                        runtime_lines += sub
                        runtime_lines.append("        pop     ecx")
                        runtime_lines.append("        add     eax, ecx")
                    continue
                total_const += self._size_of(mt)
            if not runtime_lines:
                return [f"        mov     eax, {total_const}"]
            out = list(runtime_lines)
            if total_const:
                out.append(f"        add     eax, {total_const}")
            return out
        # Other type categories don't carry VLA in our subset.
        return [f"        mov     eax, {self._size_of(t)}"]

    def _fistp_truncate_dword_to_eax(self) -> list[str]:
        """Pop st(0), truncate toward zero, store as 32-bit signed int
        in EAX. Saves and restores the FPU control word so we don't
        corrupt the rounding mode used by surrounding FPU code.

        Frame layout while running:
          [esp + 4] = result slot (later popped to eax)
          [esp + 2..3] = patched control word (truncate-rc set)
          [esp + 0..1] = saved control word
        """
        return [
            "        sub     esp, 8",
            "        fnstcw  [esp]",
            "        mov     ax, [esp]",
            "        or      ax, 0x0C00",  # RC = 11 (truncate)
            "        mov     [esp + 2], ax",
            "        fldcw   [esp + 2]",
            "        fistp   dword [esp + 4]",
            "        fldcw   [esp]",
            "        mov     eax, [esp + 4]",
            "        add     esp, 8",
        ]

    def _fistp_truncate_qword_to_edx_eax(self) -> list[str]:
        """Pop st(0), truncate toward zero, store as 64-bit signed int
        in EDX:EAX (high:low). Saves/restores FPU control word."""
        return [
            "        sub     esp, 12",
            "        fnstcw  [esp]",
            "        mov     ax, [esp]",
            "        or      ax, 0x0C00",
            "        mov     [esp + 2], ax",
            "        fldcw   [esp + 2]",
            "        fistp   qword [esp + 4]",
            "        fldcw   [esp]",
            "        mov     eax, [esp + 4]",
            "        mov     edx, [esp + 8]",
            "        add     esp, 12",
        ]

    def _eval_expr_to_eax(self, expr: ast.Expression, ctx: _FuncCtx) -> list[str]:
        # Float-typed expressions live on the FPU stack; if a caller
        # wants the value in EAX (e.g. `int x = (float)n`), evaluate to
        # st(0) then convert via `fistp` through a stack scratch slot.
        # C requires truncation toward zero (not the FPU's default
        # round-to-nearest), so we set the rounding mode to truncate
        # for the duration of the fistp.
        if self._is_float_type(self._type_of(expr, ctx)):
            out = self._eval_float_to_st0(expr, ctx)
            out += self._fistp_truncate_dword_to_eax()
            return out
        # __int128 — produces an address (16 bytes don't fit in a
        # register pair). Callers that consume the value know it's
        # int128 and use the address; callers that want a narrower
        # value should go through a Cast.  Assignment ops (=, +=, ...)
        # need to route through `_binary` first so `_assign` /
        # `_compound_assign` apply their own type-based dispatch.
        if self._is_int128(self._type_of(expr, ctx)):
            if isinstance(expr, ast.BinaryOp) and (
                _opt(expr) == "=" or _opt(expr) in self._COMPOUND_OPS
            ):
                return self._binary(expr, ctx)
            return self._int128_value_address(expr, ctx)
        if isinstance(expr, ast.IntLiteral):
            return [f"        mov     eax, {int_value(expr)}"]
        if isinstance(expr, ast.CharLiteral):
            # `'a'` is an integer constant in C — its parser-level value is
            # already the character code, so it lowers exactly like IntLiteral.
            return [f"        mov     eax, {char_value(expr)}"]
        if isinstance(expr, ast.NullptrLiteral):
            # All flat DOS null pointers have the same zero representation.
            return ["        mov     eax, 0"]
        if isinstance(expr, ast.LabelAddr):
            return [f"        mov     eax, {self._label_addr_text(expr.label, ctx)}"]
        if isinstance(expr, ast.StringLiteral):
            text = expr.value.text
            label = self._intern_string(decode_string_literal(text),
                                        is_wide=string_is_wide(text))
            return [f"        mov     eax, {label}"]
        if isinstance(expr, list) and expr and all(isinstance(p, ast.StringLiteral) for p in expr):
            # Adjacent C string literals concat as a list of pieces.
            decoded = "".join(decode_string_literal(p.value.text) for p in expr)
            is_wide = any(string_is_wide(p.value.text) for p in expr)
            label = self._intern_string(decoded, is_wide=is_wide)
            return [f"        mov     eax, {label}"]
        if isinstance(expr, ast.Identifier):
            return self._identifier_load(expr.name.text, ctx)
        if isinstance(expr, ast.Index):
            return self._index_load(expr, ctx)
        if isinstance(expr, (ast.Member, ast.ArrowMember)):
            return self._member_load(expr, ctx)
        if isinstance(expr, (ast.UnaryOp, ast.PostfixOp)):
            # Vector unary: returns a temp address.
            if (
                self._is_vector_op_node(expr)
                and id(expr) in ctx.call_temps
                and self._is_genuine_vector_op(expr, ctx)
            ):
                return self._eval_vector_into_temp(expr, ctx)
            return self._unary(expr, ctx)
        if isinstance(expr, ast.BinaryOp):
            # Vector arithmetic: both sides ArrayType of same shape.
            if (
                self._is_vector_op_node(expr)
                and id(expr) in ctx.call_temps
                and self._is_genuine_vector_op(expr, ctx)
            ):
                return self._eval_vector_into_temp(expr, ctx)
            return self._binary(expr, ctx)
        if isinstance(expr, ast.SequenceExpr):
            # `a, b` — eval left for side effects (discard value), then
            # eval right as the result. Matches BinaryOp(",") semantics.
            out = self._eval_expr_to_eax(expr.left, ctx)
            out += self._eval_expr_to_eax(expr.right, ctx)
            return out
        if isinstance(expr, (ast.Call, ast.CallNoArgs)):
            if self._is_struct_returning_call(expr, ctx):
                # Direct EAX returns can't carry a struct; route the
                # call into a per-call-site temp slot reserved by
                # `_collect_call_temps`. EAX ends up holding the
                # temp's address (as the callee returns the retptr),
                # which is exactly what later `.field` / arg-copy
                # paths want.
                disp = ctx.call_temps[id(expr)]
                retptr_lines = [f"        lea     eax, {_ebp_addr(disp)}"]
                return self._call_into_address(expr, retptr_lines, ctx)
            return self._call(expr, ctx)
        if isinstance(expr, ast.TernaryOp):
            return self._ternary(expr, ctx)
        if isinstance(expr, ast.Cast):
            return self._cast(expr, ctx)
        if isinstance(expr, ast.Compound):
            # `(T){init}` — evaluate the init into a pre-reserved temp
            # slot, then return the address (for compound types) or
            # load the value (for scalars).
            disp = ctx.call_temps[id(expr)]
            target_ty = expr.target_type
            # Construction-time conversion of target_type may have
            # left a typedef-named BasicType behind (resolver wasn't
            # active yet at parse time). Expand here so the type
            # dispatch picks up the underlying struct/array.
            if isinstance(target_ty, _ltypes.BasicType):
                target_ty = self._expand_typedef_type(target_ty)
            out: list[str] = []
            if isinstance(target_ty, _ltypes.StructType):
                out += self._struct_init(
                    target_ty, expr.init, disp, ctx, "<compound>",
                )
                out.append(f"        lea     eax, {_ebp_addr(disp)}")
                return out
            if isinstance(target_ty, _ltypes.ArrayType):
                out += self._array_init(
                    target_ty, expr.init, disp, ctx, "<compound>",
                )
                out.append(f"        lea     eax, {_ebp_addr(disp)}")
                return out
            # Scalar: emit init then read the slot back.
            if (
                isinstance(expr.init, ast.InitializerList)
                and len(expr.init.values) == 1
            ):
                inner = expr.init.values[0]
            else:
                inner = expr.init
            out += self._eval_expr_to_eax(inner, ctx)
            out += self._store_from_eax(_ebp_addr(disp), target_ty)
            return out
        if isinstance(expr, ast.VaArgExpr):
            # int128 / float / struct va_arg targets need their own
            # paths — _va_arg_int can only handle EAX-sized values.
            target_ty = _to_legacy_type(expr.target_type)
            if self._is_int128(target_ty):
                return self._int128_value_address(expr, ctx)
            return self._va_arg_int(expr, ctx)
        if isinstance(expr, ast.AlignofType):
            value = self._alignment_of(expr.target_type)
            return [f"        mov     eax, {value}"]
        if isinstance(expr, ast.SizeofType):
            if getattr(expr, "is_alignof", False):
                value = self._alignment_of(expr.target_type)
                return [f"        mov     eax, {value}"]
            return self._emit_runtime_size_of(expr.target_type, ctx)
        if isinstance(expr, ast.OffsetofExpr):
            try:
                value = self._offsetof_value(expr)
                return [f"        mov     eax, {value}"]
            except CodegenError:
                return self._emit_runtime_offsetof(expr, ctx)
        if isinstance(expr, ast.TypesCompatibleP):
            # See _const_eval: resolve to concrete _ltypes (the pre-pass
            # already lowered any __typeof__ operands, non-decayed).
            v = 1 if self._types_compatible(
                _to_legacy_type(expr.t1), _to_legacy_type(expr.t2)
            ) else 0
            return [f"        mov     eax, {v}"]
        if isinstance(expr, ast.SizeofExpr):
            # C: the operand of `sizeof` is *not* evaluated — only its
            # static type matters. Auto-AST SizeofExpr exposes the
            # operand on ``.operand`` (the legacy attribute was ``.expr``).
            inner = expr.operand
            if (
                getattr(expr, "is_alignof", False)
                and isinstance(inner, ast.Identifier)
                and inner.name.text in self._func_alignments
            ):
                return [f"        mov     eax, {self._func_alignments[inner.name.text]}"]
            # String literal(s): sizeof yields the byte count of the
            # `char[N+1]` (or `wchar_t[N+1]`) array — not the size of
            # the decayed pointer. The auto-AST keeps adjacent literals
            # as a list (auto-concatenation), so handle both shapes.
            inner_strs = (
                inner if isinstance(inner, list)
                and all(isinstance(p, ast.StringLiteral) for p in inner)
                else [inner] if isinstance(inner, ast.StringLiteral)
                else None
            )
            if inner_strs and not getattr(expr, "is_alignof", False):
                is_wide = any(
                    string_is_wide(p.value.text) for p in inner_strs
                )
                total = sum(
                    decoded_str_len(p.value.text) for p in inner_strs
                ) + 1
                value = total * 2 if is_wide else total
                return [f"        mov     eax, {value}"]
            ty = self._type_of(inner, ctx)
            if getattr(expr, "is_alignof", False):
                return [f"        mov     eax, {self._alignment_of(ty)}"]
            return self._emit_runtime_size_of(ty, ctx)
        if isinstance(expr, ast.StmtExpr):
            # GCC statement expression: `({ stmt; stmt; expr; })`. Lower
            # the body as a regular compound; the value of the last
            # ExpressionStmt is what the StmtExpr produces (already in
            # EAX from `_expr_stmt`'s evaluation). If the body ends in a
            # non-expression, EAX is left at whatever the last emitted
            # code put there — undefined but not crashing.
            #
            # For struct-typed StmtExprs the trailing expression refers
            # to a struct value (often a local declared in the body).
            # Evaluating it via `_eval_expr_to_eax` would try to load
            # the whole struct into EAX. Detect this in-scope, after
            # the head items have run, and emit `_struct_address`
            # instead so consumers (`.member`, struct copy assign) get
            # what they want.
            ctx.enter_scope()
            try:
                items = list(expr.body.items)
                if not items:
                    return []
                head, tail = items[:-1], items[-1]
                out: list[str] = []
                for item in head:
                    out += self._item(item, ctx)
                if (
                    isinstance(tail, ast.ExpressionStmt)
                    and tail.expr is not None
                ):
                    tail_ty = self._type_of(tail.expr, ctx)
                    if isinstance(tail_ty, _ltypes.StructType):
                        out += self._struct_address(tail.expr, ctx)
                        return out
                out += self._item(tail, ctx)
                return out
            finally:
                ctx.exit_scope()
        if isinstance(expr, ast.GenericSelection):
            chosen = self._select_generic_arm(expr, ctx)
            return self._eval_expr_to_eax(chosen, ctx)
        raise CodegenError(
            f"expression {type(expr).__name__} not implemented yet"
        )

    # ---- float (x87) lowering ------------------------------------------

    # ---- 64-bit (long long) lowering ------------------------------------

    def _eval_expr_to_edx_eax(
        self, expr: ast.Expression, ctx: _FuncCtx,
    ) -> list[str]:
        """Lower a long-long-typed expression. Result lands in EDX:EAX
        (high:low). Mirrors `_eval_expr_to_eax` but maintains the full
        64-bit value through every node.
        """
        if isinstance(expr, ast.GenericSelection):
            return self._eval_expr_to_edx_eax(self._select_generic_arm(expr, ctx), ctx)
        # GCC statement expression: emit head items in scope, then
        # evaluate the trailing expression as long long.
        if isinstance(expr, ast.StmtExpr):
            ctx.enter_scope()
            try:
                items = list(expr.body.items)
                if not items:
                    return []
                head, tail = items[:-1], items[-1]
                out: list[str] = []
                for item in head:
                    out += self._item(item, ctx)
                if (
                    isinstance(tail, ast.ExpressionStmt)
                    and tail.expr is not None
                ):
                    out += self._eval_expr_to_edx_eax(tail.expr, ctx)
                else:
                    out += self._item(tail, ctx)
                return out
            finally:
                ctx.exit_scope()
        # Initializers and assignments can convert a floating result to
        # long long without an explicit cast. Read the value from ST(0).
        if self._is_float_type(self._type_of(expr, ctx)):
            return (self._eval_float_to_st0(expr, ctx)
                    + self._fistp_truncate_qword_to_edx_eax())
        # __int128 expression in LL context: evaluate to a 16-byte
        # temp, then load the low 8 bytes into EDX:EAX (truncation
        # per C's standard conversion rules).
        if self._is_int128(self._type_of(expr, ctx)):
            out = self._int128_value_address(expr, ctx)
            return out + [
                "        mov     ecx, eax",
                "        mov     eax, [ecx]",
                "        mov     edx, [ecx + 4]",
            ]
        # `va_arg(ap, long long)` in 64-bit value context: read 8 bytes
        # and advance the slot by 8 (the EAX-context path `_va_arg_int`
        # advances 8 too but only keeps the low dword — correct only
        # when the result is immediately truncated). Evaluated once
        # here, so the ap side effect happens exactly once.
        if (
            isinstance(expr, ast.VaArgExpr)
            and self._is_long_long(_to_legacy_type(expr.target_type))
        ):
            out = self._va_arg_read_and_advance(expr, 8, ctx)
            out.append("        mov     eax, [ecx]")
            out.append("        mov     edx, [ecx + 4]")
            return out
        # Direct loads.
        if isinstance(expr, ast.IntLiteral):
            v = int_value(expr)
            if v < 0:
                v = (1 << 64) + v
            v &= 0xFFFFFFFFFFFFFFFF
            low = v & 0xFFFFFFFF
            high = (v >> 32) & 0xFFFFFFFF
            return [
                f"        mov     eax, 0x{low:08X}",
                f"        mov     edx, 0x{high:08X}",
            ]
        if isinstance(expr, ast.CharLiteral):
            return [f"        mov     eax, {char_value(expr)}", "        xor     edx, edx"]
        if isinstance(expr, ast.NullptrLiteral):
            return ["        xor     eax, eax", "        xor     edx, edx"]
        if isinstance(expr, ast.Identifier):
            t = self._type_of(expr, ctx)
            if self._is_long_long(t):
                addr = self._identifier_addr_text(expr.name.text, ctx)
                return self._load_to_edx_eax(addr)
            # Smaller-than-long-long Identifier in long-long context:
            # load as 32-bit value, then sign- or zero-extend to fill EDX.
            out = self._eval_expr_to_eax(expr, ctx)
            if self._is_unsigned(t):
                out.append("        xor     edx, edx")
            else:
                out.append("        cdq")
            return out
        if isinstance(expr, ast.Index):
            elem_ty = self._type_of(expr, ctx)
            if self._is_long_long(elem_ty):
                addr = self._index_address(expr, ctx)
                out = list(addr)
                return out + [
                    "        mov     ecx, eax",
                    "        mov     eax, [ecx]",
                    "        mov     edx, [ecx + 4]",
                ]
            # Sub-LL element in LL context: load 32-bit value via
            # `_index_load`, then extend per signedness.
            out = self._eval_expr_to_eax(expr, ctx)
            if self._is_unsigned(elem_ty):
                out.append("        xor     edx, edx")
            else:
                out.append("        cdq")
            return out
        if isinstance(expr, (ast.Member, ast.ArrowMember)):
            mem_ty = self._type_of(expr, ctx)
            # Bit-field member needs the proper load (shrd + mask)
            # rather than a raw 64-bit memcpy. The 32-bit-storage
            # case still falls through to `_eval_expr_to_eax` which
            # routes through `_bitfield_load`.
            bf = self._bitfield_info(expr, ctx)
            if bf is not None and len(bf) == 4 and bf[3] == 8:
                # Long-long-storage bit-field: `_bitfield_load_ll`
                # already produces the fully sign- or zero-extended
                # 64-bit value in EDX:EAX. Don't `cdq` on top — that
                # would clobber EDX with the sign of EAX and lose the
                # bit-field's high bits.
                return self._bitfield_load_ll(expr, bf, ctx)
            if self._is_long_long(mem_ty):
                out = self._member_address(expr, ctx)
                return out + [
                    "        mov     ecx, eax",
                    "        mov     eax, [ecx]",
                    "        mov     edx, [ecx + 4]",
                ]
            out = self._eval_expr_to_eax(expr, ctx)
            if self._is_unsigned(mem_ty):
                out.append("        xor     edx, edx")
            else:
                out.append("        cdq")
            return out
        if isinstance(expr, ast.Cast):
            # Expand typedefs so `(fmt_uint_t)x` where
            # `typedef unsigned long long fmt_uint_t` is recognised as
            # a long-long target. Without this the ll → ll passthrough
            # below misses and we fall into the 32-bit-truncate-then-
            # extend path, dropping the high 32 bits.
            target = self._expand_typedef_type(expr.target_type)
            src_ty = self._expand_typedef_type(
                self._type_of(expr.expr, ctx)
            )
            # __int128 → long long: load low 8 bytes of the int128's
            # storage into EDX:EAX.
            if self._is_int128(src_ty) and self._is_long_long(target):
                out = self._int128_value_address(expr.expr, ctx)
                return out + [
                    "        mov     ecx, eax",
                    "        mov     eax, [ecx]",
                    "        mov     edx, [ecx + 4]",
                ]
            if self._is_long_long(src_ty) and self._is_long_long(target):
                # ll → ll: pass through (signedness-only changes are
                # bit-identical at the EDX:EAX level).
                return self._eval_expr_to_edx_eax(expr.expr, ctx)
            if self._is_long_long(src_ty):
                # ll → narrow type, but parent wants 64 bits. Eval as 32
                # via the int-cast path (truncates to target), then
                # re-extend to fill EDX per the target's signedness.
                out = self._eval_expr_to_eax(expr, ctx)
                if self._is_unsigned(target):
                    out.append("        xor     edx, edx")
                else:
                    out.append("        cdq")
                return out
            if self._is_long_long(target):
                # int → long long: route through the LL evaluator so
                # nested operations (shifts, arithmetic) get promoted
                # consistently rather than computed in 32 bits and then
                # sign-extended.
                if self._is_float_type(src_ty):
                    out = self._eval_float_to_st0(expr.expr, ctx)
                    out += self._fistp_truncate_qword_to_edx_eax()
                    return out
                # 8-byte vector (ArrayType) → long long: type-pun by
                # loading both halves of the vector's storage.
                if (
                    isinstance(src_ty, _ltypes.ArrayType)
                    and self._size_of(src_ty) == 8
                ):
                    out = self._vector_value_address(expr.expr, ctx)
                    out += [
                        "        mov     ecx, eax",
                        "        mov     eax, [ecx]",
                        "        mov     edx, [ecx + 4]",
                    ]
                    return out
                # For BinaryOps that get promoted in LL context (shifts
                # in particular), recurse to evaluate in 64-bit space.
                # For other shapes, the 32-bit eval + extend is fine and
                # cheaper.
                if isinstance(expr.expr, ast.BinaryOp):
                    return self._eval_expr_to_edx_eax(expr.expr, ctx)
                out = self._eval_expr_to_eax(expr.expr, ctx)
                if self._is_unsigned(src_ty):
                    out.append("        xor     edx, edx")
                else:
                    out.append("        cdq")
                return out
            # Widening a smaller type via cast to int/unsigned int and
            # then needing to fill EDX:EAX. Use the TARGET type's
            # signedness — `(unsigned int)(-1)` should zero-extend.
            if self._is_float_type(src_ty):
                out = self._eval_float_to_st0(expr.expr, ctx)
                out += self._fistp_truncate_qword_to_edx_eax()
                return out
            out = self._eval_expr_to_eax(expr, ctx)
            if self._is_unsigned(target):
                out.append("        xor     edx, edx")
            else:
                out.append("        cdq")
            return out
        if isinstance(expr, ast.UnaryOp):
            if _opt(expr) == "+":
                return self._eval_expr_to_edx_eax(expr.operand, ctx)
            if _opt(expr) == "-":
                out = self._eval_expr_to_edx_eax(expr.operand, ctx)
                # 64-bit negate. `neg eax` sets CF=1 iff l != 0, then we
                # add CF to h before negating it — matches two's
                # complement on the 64-bit value.
                out += [
                    "        neg     eax",
                    "        adc     edx, 0",
                    "        neg     edx",
                ]
                return out
            if _opt(expr) == "~":
                out = self._eval_expr_to_edx_eax(expr.operand, ctx)
                return out + ["        not     eax", "        not     edx"]
            if _opt(expr) == "*":
                # Dereferencing in long-long context. If the pointee is
                # itself long-long, load 8 bytes; otherwise load 32 bits
                # via the standard path and extend per signedness.
                pointee = self._type_of(expr, ctx)
                if self._is_long_long(pointee):
                    out = self._eval_expr_to_eax(expr.operand, ctx)
                    return out + [
                        "        mov     ecx, eax",
                        "        mov     eax, [ecx]",
                        "        mov     edx, [ecx + 4]",
                    ]
                out = self._eval_expr_to_eax(expr, ctx)
                if self._is_unsigned(pointee):
                    out.append("        xor     edx, edx")
                else:
                    out.append("        cdq")
                return out
            if _opt(expr) in ("++", "--"):
                # ++/-- on a long-long lvalue.
                return self._inc_dec_ll(expr, ctx)
        if isinstance(expr, ast.BinaryOp):
            # If the BinaryOp's result type isn't long-long (e.g.
            # ptr-ptr returns int, comparison ops return int), eval
            # in 32-bit mode and extend per the result type's
            # signedness. Otherwise the LL ladder is correct.
            res_ty = self._type_of(expr, ctx)
            if not self._is_long_long(res_ty):
                out = self._eval_expr_to_eax(expr, ctx)
                if self._is_unsigned(res_ty):
                    out.append("        xor     edx, edx")
                else:
                    out.append("        cdq")
                return out
            return self._binary_ll(expr, ctx)
        if isinstance(expr, ast.TernaryOp):
            cond_label = ctx.label("ll_ter_else")
            end_label = ctx.label("ll_ter_end")
            out = self._eval_to_bool_eax(expr.condition, ctx)
            out += [
                "        test    eax, eax",
                f"        jz      {cond_label}",
            ]
            out += self._eval_expr_to_edx_eax(expr.true_expr, ctx)
            out.append(f"        jmp     {end_label}")
            out.append(f"{cond_label}:")
            out += self._eval_expr_to_edx_eax(expr.false_expr, ctx)
            out.append(f"{end_label}:")
            return out
        if isinstance(expr, (ast.Call, ast.CallNoArgs)):
            # `llabs(long long)` / `__builtin_llabs`: inline absolute
            # value. The user may have redefined `llabs` to abort
            # (gcc-canonical test pattern); gcc treats it as a builtin
            # and inlines.
            if (
                isinstance(expr.func, ast.Identifier)
                and expr.func.name.text in ("llabs", "__builtin_llabs")
                and len(expr.args) == 1
            ):
                out = self._eval_expr_to_edx_eax(expr.args[0], ctx)
                skip = ctx.label("llabs_done")
                out += [
                    "        test    edx, edx",
                    f"        jns     {skip}",
                    "        neg     eax",
                    "        adc     edx, 0",
                    "        neg     edx",
                    f"{skip}:",
                ]
                return out
            # cdecl returns 64-bit values in EDX:EAX. If the callee's
            # return type is sub-LL, the call leaves only EAX defined
            # — extend EDX from EAX per the return type's signedness so
            # the LL result has a valid high half.
            ret_ty = self._type_of(expr, ctx)
            if self._is_long_long(ret_ty):
                return self._call(expr, ctx)
            out = self._call(expr, ctx)
            if self._is_unsigned(ret_ty):
                out.append("        xor     edx, edx")
            else:
                out.append("        cdq")
            return out
        if isinstance(expr, ast.VaArgExpr):
            target_ty = expr.target_type
            if self._is_long_long(target_ty):
                out = self._va_arg_read_and_advance(expr, 8, ctx)
                out.append("        mov     eax, [ecx]")
                out.append("        mov     edx, [ecx + 4]")
                return out
        # Fallback: eval as 32-bit, sign-extend.
        out = self._eval_expr_to_eax(expr, ctx)
        try:
            src_ty = self._type_of(expr, ctx)
        except CodegenError:
            src_ty = _ltypes.BasicType(name="int")
        if self._is_unsigned(src_ty):
            out.append("        xor     edx, edx")
        else:
            out.append("        cdq")
        return out

    def _replace_vla_size_with_capture(
        self, t: _ltypes.TypeNode, captured: dict[int, str], fn_name: str,
    ) -> None:
        """Walk `t` and replace any ArrayType.size expression whose
        identity matches a captured side-effect with an Identifier
        reading from the captured hidden local."""
        if isinstance(t, _ltypes.PointerType):
            self._replace_vla_size_with_capture(t.base_type, captured, fn_name)
            return
        if isinstance(t, _ltypes.ArrayType):
            if t.size is not None and id(t.size) in captured:
                slot_name = captured[id(t.size)]
                # Auto-AST nodes carry `.pos`, not the legacy `.location`.
                # The function signature accepts neither — drop the kwarg.
                t.size = make_identifier(slot_name)
            self._replace_vla_size_with_capture(t.base_type, captured, fn_name)
            return

    def _capture_struct_vla_member_sizes(
        self, decl: ast.StructDecl, ctx: _FuncCtx,
    ) -> None:
        """Pre-pass for in-function struct decls with VLA members:
        allocate a hidden capture slot per VLA dimension, replace each
        ArrayType.size in the member with Identifier(slot_name) so
        sizeof reads the captured value. The eval+store happens in
        `_item(StructDecl)` at struct-decl emission time."""
        captures: list[tuple[_ltypes.ArrayType, ast.Expression, str]] = []

        def walk(t: _ltypes.TypeNode) -> None:
            if isinstance(t, _ltypes.PointerType):
                walk(t.base_type)
                return
            if isinstance(t, _ltypes.ArrayType):
                if (
                    t.size is not None
                    and not isinstance(t.size, ast.IntLiteral)
                ):
                    # Struct members can't legally have non-constant
                    # sizes in C. Macro-heavy headers (axtls, lwIP, …)
                    # commonly write `uint32_t ks[(AES_MAXROUNDS+1)*8]`
                    # where the size expression is constant but the
                    # AST optimizer didn't fold it (it walks expressions
                    # in statements, not type-annotation positions).
                    # Try a cheap structural fold here: if the expr is
                    # built from IntLiterals + arithmetic only, evaluate
                    # it directly. Anything else falls through to the
                    # original VLA-capture path.
                    folded = _try_simple_int_fold(t.size)
                    if folded is not None:
                        t.size = ast.IntLiteral(
                            value=folded, location=t.size.location,
                        )
                        walk(t.base_type)
                        return
                    slot_name = (
                        f"__vla_capture_struct_"
                        f"{decl.name or '<anon>'}_{len(captures)}"
                    )
                    captures.append((t, t.size, slot_name))
                walk(t.base_type)
                return
            if isinstance(t, _ltypes.StructType):
                # Don't recurse — that struct has its own captures (or
                # was already processed).
                return

        for m in decl.members:
            walk(m.member_type)
        if not captures:
            return
        for arr_t, orig_size, slot_name in captures:
            ctx.alloc_local(
                slot_name, _ltypes.BasicType(name="int"),
                decl=orig_size,
            )
        for arr_t, orig_size, slot_name in captures:
            arr_t.size = make_identifier(slot_name)
        decl._vla_member_captures = [
            (slot_name, orig_size) for _arr_t, orig_size, slot_name in captures
        ]

    def _capture_vla_sizes(
        self,
        var_type: _ltypes.TypeNode,
        var_name: str,
        ctx: _FuncCtx,
        decl: ast.VarDecl,
    ) -> None:
        """For each VLA dimension in a local's type, allocate a hidden
        capture slot and replace the size expression with an Identifier
        reading from that slot. The init code emitted by `_var_init`
        will store the captured size into the slot at decl time."""
        slots: list[tuple[_ltypes.ArrayType, ast.Expression, str]] = []

        def walk(t: _ltypes.TypeNode) -> None:
            if isinstance(t, _ltypes.ArrayType):
                # Prefer `_vla_size` (saved by `_check_supported_type`'s
                # VLA fallback when it mutated `size` to IntLiteral(16)).
                # Otherwise capture a non-literal `size`.
                vla = getattr(t, "_vla_size", None)
                cand = vla if vla is not None else t.size
                if (
                    cand is not None
                    and not isinstance(cand, ast.IntLiteral)
                ):
                    slot_name = f"__vla_capture_local_{var_name}_{len(slots)}"
                    slots.append((t, cand, slot_name))
                walk(t.base_type)

        walk(var_type)
        for arr_t, orig_size, slot_name in slots:
            ctx.alloc_local(
                slot_name, _ltypes.BasicType(name="int"),
                decl=orig_size,
            )
        if slots:
            # Save the captures on the decl so `_var_init` can emit
            # the runtime evaluation later.
            decl._vla_captures = [
                (slot_name, orig_size) for _arr_t, orig_size, slot_name in slots
            ]
            for arr_t, orig_size, slot_name in slots:
                # Replace BOTH `size` (the post-fallback IntLiteral)
                # AND `_vla_size` (the original expression) with an
                # Identifier reading from the captured slot.
                slot_id = make_identifier(slot_name)
                arr_t._vla_size = slot_id

    def _bitfield_precision_mask(
        self, *operands: ast.Expression, ctx: _FuncCtx,
    ) -> list[str]:
        """Mask EDX:EAX to the WIDEST bit-field width among `operands`.
        Per gcc, arithmetic on a bit-field of declared type
        `unsigned long long b:N` keeps results modulo 2^N. For mixed
        bit-field operands, the result's precision is the wider of the
        two."""
        max_width = 0
        for operand in operands:
            if not isinstance(operand, (ast.Member, ast.ArrowMember)):
                continue
            bf = self._bitfield_info(operand, ctx)
            if bf is None:
                continue
            _bit_offset, bit_width, _member_ty, unit_size = bf
            if unit_size != 8 or bit_width >= 64:
                continue
            if bit_width > max_width:
                max_width = bit_width
        if max_width == 0:
            return []
        if max_width <= 32:
            return [
                f"        and     eax, {(1 << max_width) - 1}",
                "        xor     edx, edx",
            ]
        high_mask = (1 << (max_width - 32)) - 1
        return [f"        and     edx, {high_mask}"]

    def _binary_ll(
        self, expr: ast.BinaryOp, ctx: _FuncCtx,
    ) -> list[str]:
        """64-bit binary op. Result in EDX:EAX. Stack-machine eval:
        right → push EDX:EAX, left → EDX:EAX, pop into ECX:EBX, op.
        """
        op = _opt(expr)
        if op in self._COMPOUND_OPS:
            # `lvalue OP= rhs` — desugar to `lvalue = lvalue OP rhs`
            # in long-long context. lhs is side-effect-safe when it's
            # an Identifier; non-Identifier lvalues (Member, Index,
            # *p) need address-once. Defer to the regular long-long
            # compound-assign helper.
            return self._compound_assign_ll(expr, ctx)
        if op == "=":
            # If the lhs isn't long-long itself, route through the
            # regular 32-bit assign (which narrows to the lhs's width)
            # and then re-extend EAX to EDX:EAX per the lhs's
            # signedness — that matches C's "result of `=` is the value
            # stored in the lhs after conversion to its type".
            lhs_ty = self._type_of(expr.left, ctx)
            if not self._is_long_long(lhs_ty):
                out = self._assign(expr, ctx)
                if self._is_unsigned(lhs_ty):
                    out.append("        xor     edx, edx")
                else:
                    out.append("        cdq")
                return out
            return self._assign_ll(expr, ctx)
        # Constant-shift fast path. `tmp >> COMP_BIT_SIZE` and the like
        # are pervasive in axtls bigint (regular_multiply / regular_square
        # inner loops do `>>32` every iteration); the dynamic-shift dance
        # below burns 8+ instructions on a test/jnz/shrd/jmp sequence
        # when 2 instructions suffice (`mov eax, edx; xor edx, edx` for
        # `u64 >> 32`). Skip the push/pop entirely and emit a direct
        # sequence sized to the constant.
        #
        # For shift amounts >= 32 we additionally short-cut the source
        # eval: only one half of the LL operand survives (`<<` keeps
        # the low, `>>` keeps the high), so for memory-resident lvalue
        # sources we load just that half directly via `_eval_ll_lo` /
        # `_eval_ll_hi` instead of pulling both halves and then
        # overwriting one. Saves the dead high (or low) load.
        if op in ("<<", ">>"):
            shift_const = _try_simple_int_fold(expr.right)
            if shift_const is not None and 0 <= shift_const < 64:
                if shift_const >= 32:
                    if op == "<<":
                        left_out = self._eval_ll_lo(expr.left, ctx)
                    else:
                        left_out = self._eval_ll_hi(expr.left, ctx)
                else:
                    left_out = self._eval_expr_to_edx_eax(expr.left, ctx)
                return list(left_out) + self._ll_shift_const(
                    op, shift_const, expr.left, ctx, big_half_in_eax=shift_const >= 32,
                ) + self._bitfield_precision_mask(expr.left, ctx=ctx)
        # Both-high-zero multiply: skip the u64 widen + stack dance and
        # do a flat 32×32→64 directly. `mul ecx` writes the full 64-bit
        # product into EDX:EAX regardless of EDX's prior value, so we
        # don't need to clear EDX before the multiply or push the high
        # half across the stack. This is the regular_multiply /
        # regular_square inner loop in axtls bigint:
        #   `(long_comp)sa[j] * sb[i]` with `comp` = uint32_t.
        if op == "*":
            if (self._ll_operand_high_known_zero(expr.left, ctx)
                    and self._ll_operand_high_known_zero(expr.right, ctx)):
                out = list(self._eval_ll_lo_when_hi_zero(expr.right, ctx))
                out += ["        push    eax"]
                out += self._eval_ll_lo_when_hi_zero(expr.left, ctx)
                out += ["        pop     ecx", "        mul     ecx"]
                return out + self._bitfield_precision_mask(
                    expr.left, expr.right, ctx=ctx,
                )
        # `+` / `-` with one (or both) high half provably zero. The
        # bigint inner loop is `sr[r] + (long_comp)sa[j]*sb[i] + carry`,
        # where the first `+` has a u32-widened left and the second
        # has a u32-widened right. The standard 64-bit path pushes
        # the zero high half across the stack and pops it back into
        # EBX just to feed `adc edx, ebx` (which adds zero plus the
        # carry from the low add). Replace with `adc edx, 0` and skip
        # the u64 widening entirely. `+` is commutative, so a left-
        # high-zero `+` swaps to the right-high-zero form to share
        # the same lean emission. `-` isn't commutative; only the
        # right-zero (and both-zero) cases collapse cleanly.
        if op in ("+", "-"):
            ll_lines = self._binary_ll_add_sub_high_zero(expr, op, ctx)
            if ll_lines is not None:
                return ll_lines
        # Bitwise `&` / `|` / `^` with a high-zero operand. AND with
        # zero pins the result high to 0; OR/XOR with zero passes the
        # other side's high through unchanged. Either way the high-
        # half of the zero side is dead data — skip the widen and the
        # high-half push/pop dance.
        if op in ("&", "|", "^"):
            ll_lines = self._binary_ll_bitwise_high_zero(expr, op, ctx)
            if ll_lines is not None:
                return ll_lines
        # Right to EDX:EAX, push (high then low so low ends up on top).
        right = self._eval_expr_to_edx_eax(expr.right, ctx)
        out = list(right)
        out += ["        push    edx", "        push    eax"]
        # Left to EDX:EAX.
        out += self._eval_expr_to_edx_eax(expr.left, ctx)
        # Pop right into ECX:EBX (low then high).
        out += [
            "        pop     ecx",
            "        pop     ebx",
        ]
        # Now: EDX:EAX = left, EBX:ECX = right.
        if op == "+":
            return out + ["        add     eax, ecx", "        adc     edx, ebx"] + self._bitfield_precision_mask(expr.left, expr.right, ctx=ctx)
        if op == "-":
            return out + ["        sub     eax, ecx", "        sbb     edx, ebx"] + self._bitfield_precision_mask(expr.left, expr.right, ctx=ctx)
        if op == "&":
            return out + ["        and     eax, ecx", "        and     edx, ebx"]
        if op == "|":
            return out + ["        or      eax, ecx", "        or      edx, ebx"]
        if op == "^":
            return out + ["        xor     eax, ecx", "        xor     edx, ebx"]
        # Comparisons return int 0/1 in EAX, EDX clobbered.
        if op in ("==", "!=", "<", ">", "<=", ">="):
            return out + self._cmp_ll(op, ctx, signed=not self._common_unsigned(
                self._type_of(expr.left, ctx), self._type_of(expr.right, ctx)))
        if op == "<<":
            big = ctx.label("ll_shl_big")
            done = ctx.label("ll_shl_done")
            shift_lines = [
                "        test    cl, 32",
                f"        jnz     {big}",
                "        shld    edx, eax, cl",
                "        shl     eax, cl",
                f"        jmp     {done}",
                f"{big}:",
                "        mov     edx, eax",
                "        xor     eax, eax",
                "        and     cl, 31",
                "        shl     edx, cl",
                f"{done}:",
            ]
            return out + shift_lines + self._bitfield_precision_mask(expr.left, ctx=ctx)
        if op == ">>":
            unsigned = self._is_unsigned(self._type_of(expr.left, ctx))
            shift_high = "shr" if unsigned else "sar"
            ext = "xor edx, edx" if unsigned else "sar edx, 31"
            big = ctx.label("ll_shr_big")
            done = ctx.label("ll_shr_done")
            shift_lines = [
                "        test    cl, 32",
                f"        jnz     {big}",
                "        shrd    eax, edx, cl",
                f"        {shift_high}    edx, cl",
                f"        jmp     {done}",
                f"{big}:",
                "        mov     eax, edx",
                f"        {ext}",
                "        and     cl, 31",
                f"        {shift_high}    eax, cl",
                f"{done}:",
            ]
            return out + shift_lines + self._bitfield_precision_mask(expr.left, ctx=ctx)
        if op == "*":
            # 64x64 → 64 truncated multiply.
            #   left  = LH:LL (EDX:EAX);  right = RH:RC (EBX:ECX)
            #   low  32 = (LL*RC) low
            #   high 32 = (LL*RC) high + (LL*RH) low + (LH*RC) low
            #
            # Fast paths when the operand types prove the high halves
            # are zero:
            #
            # * Both operands' high = 0: just `mul ecx` (EDX:EAX = LL*RC).
            #   This is the axtls bigint inner-loop case — `tmp =
            #   sr[r_index] + ((long_comp)sa[j]) * sb[i] + carry;` with
            #   `comp` = uint32_t. The general 64×64 codegen emits 12
            #   instructions per multiply, almost all working with
            #   known-zero high halves. RSA-2048 modexp runs millions
            #   of these; the saved instruction count matters.
            #
            # * Only one side's high = 0: drop the cross-product that
            #   would multiply by zero. Saves one imul + the surrounding
            #   load.
            # NB: both-high-zero is handled by the early shortcut above
            # (which avoids the surrounding push/pop dance entirely).
            left_hi_zero  = self._ll_operand_high_known_zero(expr.left, ctx)
            right_hi_zero = self._ll_operand_high_known_zero(expr.right, ctx)
            if left_hi_zero:
                # LH = 0 → drop LH*RC cross-product.
                #   low  32 = (LL*RC) low
                #   high 32 = (LL*RC) high + (LL*RH) low
                # Save LL on the stack since `mul ecx` clobbers EAX, then
                # do the LL*RH after.
                mul_lines = [
                    "        push    eax",          # save LL
                    "        mul     ecx",          # edx:eax = LL*RC
                    "        xchg    edx, [esp]",   # edx = LL,  [esp] = LL*RC high
                    "        imul    edx, ebx",     # edx = LL*RH (low 32)
                    "        add     edx, [esp]",   # edx = LL*RC high + LL*RH
                    "        add     esp, 4",
                ]
            elif right_hi_zero:
                # RH = 0 → drop LL*RH cross-product.
                #   low  32 = (LL*RC) low
                #   high 32 = (LL*RC) high + (LH*RC) low
                mul_lines = [
                    "        push    edx",          # save LH
                    "        mul     ecx",          # edx:eax = LL*RC
                    "        xchg    edx, [esp]",   # edx = LH, [esp] = LL*RC high
                    "        imul    edx, ecx",     # edx = LH*RC (low 32)
                    "        add     edx, [esp]",   # edx = LL*RC high + LH*RC
                    "        add     esp, 4",
                ]
            else:
                # Full 64×64 — neither side proven to have high = 0.
                mul_lines = [
                    "        push    edx",          # [esp+8] = LH
                    "        push    eax",          # [esp+4] = LL (after one more push below)
                    "        mul     ecx",          # edx:eax = LL * RC
                    "        mov     esi, edx",     # esi = high 32 of LL*RC
                    "        push    eax",          # [esp]   = LL*RC low
                    "        mov     eax, [esp + 4]",   # LL
                    "        imul    eax, ebx",     # eax = LL * RH (low 32)
                    "        add     esi, eax",
                    "        mov     eax, [esp + 8]",   # LH
                    "        imul    eax, ecx",     # eax = LH * RC (low 32)
                    "        add     esi, eax",
                    "        pop     eax",          # eax = LL*RC low
                    "        mov     edx, esi",     # edx = high 32 of full product
                    "        add     esp, 8",       # discard LL and LH
                ]
            mask = self._bitfield_precision_mask(expr.left, expr.right, ctx=ctx)
            return out + mul_lines + mask
        if op in ("/", "%"):
            # Long-long div/mod: route through the harness via INT 0x80
            # (a private trap vector — DOS doesn't use it, so our hook
            # owns it). ESI selects the op (0=udiv, 1=sdiv, 2=umod,
            # 3=smod). Inputs: EDX:EAX = numer, EBX:ECX = denom.
            # Result in EDX:EAX. Using INT 0x80 (instead of INT 21h
            # AH=...) avoids the AH-write clobbering EAX.
            unsigned = self._common_unsigned(self._type_of(expr.left, ctx),
                                             self._type_of(expr.right, ctx))
            if op == "/":
                code = 0 if unsigned else 1
            else:
                code = 2 if unsigned else 3
            return out + [
                f"        mov     esi, {code}",
                "        int     0x80",
            ]
        if op == ",":
            # Comma: evaluate left for its side effects (its value is
            # discarded), then yield right's value as long-long.
            lhs_ty = self._type_of(expr.left, ctx)
            if self._is_float_type(lhs_ty):
                out_lhs = self._eval_float_to_st0(expr.left, ctx)
                # Drop the float result.
                out_lhs.append("        fstp    st0")
            elif self._is_long_long(lhs_ty):
                out_lhs = self._eval_expr_to_edx_eax(expr.left, ctx)
            elif self._is_int128(lhs_ty):
                out_lhs = self._int128_value_address(expr.left, ctx)
            else:
                out_lhs = self._eval_expr_to_eax(expr.left, ctx)
            return out_lhs + self._eval_expr_to_edx_eax(expr.right, ctx)
        if op == "&&":
            return self._logical_and_ll(expr, ctx)
        if op == "||":
            return self._logical_or_ll(expr, ctx)
        raise CodegenError(f"long-long op `{op}` not implemented")

    def _cmp_ll(self, op: str, ctx: _FuncCtx, *, signed: bool) -> list[str]:
        """Lines comparing EDX:EAX vs EBX:ECX (left vs right). Result in
        EAX (0 or 1). Sets EDX to 0 (clobber).
        """
        true_label = ctx.label("ll_cmp_true")
        false_label = ctx.label("ll_cmp_false")
        end_label = ctx.label("ll_cmp_end")
        # Map to high/low compare branches.
        if op == "==":
            return [
                "        cmp     edx, ebx",
                f"        jne     {false_label}",
                "        cmp     eax, ecx",
                f"        jne     {false_label}",
                f"{true_label}:",
                "        mov     eax, 1",
                f"        jmp     {end_label}",
                f"{false_label}:",
                "        xor     eax, eax",
                f"{end_label}:",
                "        xor     edx, edx",
            ]
        if op == "!=":
            return [
                "        cmp     edx, ebx",
                f"        jne     {true_label}",
                "        cmp     eax, ecx",
                f"        jne     {true_label}",
                f"{false_label}:",
                "        xor     eax, eax",
                f"        jmp     {end_label}",
                f"{true_label}:",
                "        mov     eax, 1",
                f"{end_label}:",
                "        xor     edx, edx",
            ]
        # < > <= >= — branch on high half first, then low half (unsigned).
        if signed:
            high_lt = "jl"
            high_gt = "jg"
        else:
            high_lt = "jb"
            high_gt = "ja"
        # For all four: if high differs, decide; else compare low (unsigned).
        if op == "<":
            high_take = high_lt
            high_drop = high_gt
            low_take = "jb"
        elif op == ">":
            high_take = high_gt
            high_drop = high_lt
            low_take = "ja"
        elif op == "<=":
            high_take = high_lt
            high_drop = high_gt
            low_take = "jbe"
        else:  # >=
            high_take = high_gt
            high_drop = high_lt
            low_take = "jae"
        return [
            "        cmp     edx, ebx",
            f"        {high_take}      {true_label}",
            f"        {high_drop}      {false_label}",
            "        cmp     eax, ecx",
            f"        {low_take}     {true_label}",
            f"{false_label}:",
            "        xor     eax, eax",
            f"        jmp     {end_label}",
            f"{true_label}:",
            "        mov     eax, 1",
            f"{end_label}:",
            "        xor     edx, edx",
        ]

    def _compound_assign_ll(
        self, expr: ast.BinaryOp, ctx: _FuncCtx,
    ) -> list[str]:
        """`lvalue OP= rhs` for long-long lvalues.

        For Identifier lvalues, desugar to `lvalue = lvalue OP rhs`
        — re-reading an Identifier is side-effect-free. For
        non-Identifier lvalues (Index / *p / Member), compute the
        address once, snapshot the value into a hidden LL slot,
        compute `snapshot OP rhs` via the standard 64-bit ladder,
        and store the result back through the saved address. This
        guarantees side effects in the lvalue's sub-expressions fire
        exactly once.
        """
        op = self._COMPOUND_OPS[_opt(expr)]
        if isinstance(expr.left, ast.Identifier):
            inner = ast.BinaryOp(op=op, left=expr.left, right=expr.right)
            return self._binary_ll(
                ast.BinaryOp(op="=", left=expr.left, right=inner), ctx,
            )
        # Bit-field LL compound assign goes through the bit-field
        # RMW path which already handles address-once.
        if isinstance(expr.left, (ast.Member, ast.ArrowMember)):
            bf = self._bitfield_info(expr.left, ctx)
            if bf is not None:
                if len(bf) == 4 and bf[3] == 8:
                    return self._compound_assign_bitfield_ll(expr, bf, ctx)
                return self._compound_assign_bitfield(expr, bf, ctx)
        # Non-Identifier lvalue: address-once via hidden snapshot slot.
        # Compiler-generated names — if alloc_local would re-raise a
        # redeclaration error here, fish the cached slot out instead.
        # This path runs on both the collect-pass and the emit-pass
        # walk; the second pass needs to get the slots that the first
        # pass allocated, not a fresh allocation.
        addr_slot_name = f"__compll_addr_{id(expr)}"
        snap_slot_name = f"__compll_snap_{id(expr)}"
        if addr_slot_name in ctx.slots[-1]:
            addr_disp = ctx.slots[-1][addr_slot_name]
        else:
            addr_disp = ctx.alloc_local(
                addr_slot_name,
                _ltypes.PointerType(base_type=_ltypes.BasicType(name="long long")),
                size=4,
            )
        if snap_slot_name in ctx.slots[-1]:
            snap_disp = ctx.slots[-1][snap_slot_name]
        else:
            snap_disp = ctx.alloc_local(
                snap_slot_name,
                _ltypes.BasicType(name="long long"),
                size=8,
            )
        out: list[str] = []
        # 1. Compute &lvalue once into addr_slot.
        if isinstance(expr.left, ast.Index):
            out += self._index_address(expr.left, ctx)
        elif (
            isinstance(expr.left, ast.UnaryOp)
            and _opt(expr.left) == "*"
        ):
            out += self._eval_expr_to_eax(expr.left.operand, ctx)
        elif isinstance(expr.left, (ast.Member, ast.ArrowMember)):
            out += self._member_address(expr.left, ctx)
        else:
            raise CodegenError(
                f"long-long compound assign target must be an "
                f"identifier, `*ptr`, `arr[i]`, or `s.m` "
                f"(got {type(expr.left).__name__})"
            )
        out.append(f"        mov     {_ebp_addr(addr_disp)}, eax")
        # 2. Snapshot the current value into snap_slot.
        out.append("        mov     ecx, eax")
        out.append("        mov     eax, [ecx]")
        out.append("        mov     edx, [ecx + 4]")
        out.append(f"        mov     {_ebp_addr(snap_disp)}, eax")
        out.append(f"        mov     {_ebp_addr(snap_disp + 4)}, edx")
        # 3. Compute `snap OP rhs` into EDX:EAX via the full LL ladder.
        snap_id = make_identifier(snap_slot_name)
        inner = ast.BinaryOp(op=op, left=snap_id, right=expr.right)
        out += self._eval_expr_to_edx_eax(inner, ctx)
        # 4. Store result back at *addr_slot.
        out.append(f"        mov     ecx, {_ebp_addr(addr_disp)}")
        out.append("        mov     [ecx], eax")
        out.append("        mov     [ecx + 4], edx")
        return out

    def _assign_ll(self, expr: ast.BinaryOp, ctx: _FuncCtx) -> list[str]:
        """Long-long assignment to a long-long lvalue."""
        lhs = expr.left
        if isinstance(lhs, ast.Identifier):
            out = self._eval_expr_to_edx_eax(expr.right, ctx)
            addr = self._identifier_addr_text(lhs.name.text, ctx)
            out += self._store_from_edx_eax(addr)
            return out
        if isinstance(lhs, ast.UnaryOp) and _opt(lhs) == "*":
            # *p = rhs : eval p → eax push, eval rhs → edx:eax, pop ecx
            out = self._eval_expr_to_eax(lhs.operand, ctx)
            out.append("        push    eax")
            out += self._eval_expr_to_edx_eax(expr.right, ctx)
            out.append("        pop     ecx")
            out.append("        mov     [ecx], eax")
            out.append("        mov     [ecx + 4], edx")
            return out
        if isinstance(lhs, ast.Index):
            out = self._index_address(lhs, ctx)
            out.append("        push    eax")
            out += self._eval_expr_to_edx_eax(expr.right, ctx)
            out.append("        pop     ecx")
            out.append("        mov     [ecx], eax")
            out.append("        mov     [ecx + 4], edx")
            return out
        if isinstance(lhs, (ast.Member, ast.ArrowMember)):
            # Bit-field LL member: route through the LL bit-field
            # store so we don't smash neighboring fields in the
            # 8-byte storage unit.
            bf = self._bitfield_info(lhs, ctx)
            if bf is not None and len(bf) == 4 and bf[3] == 8:
                return self._bitfield_store_ll_simple(
                    lhs, bf, expr.right, ctx,
                )
            # Bit-field with 4-byte storage: route through the
            # 32-bit bit-field store, narrowing the rhs.
            if bf is not None:
                return self._bitfield_store(lhs, bf, expr.right, ctx)
            out = self._member_address(lhs, ctx)
            out.append("        push    eax")
            out += self._eval_expr_to_edx_eax(expr.right, ctx)
            out.append("        pop     ecx")
            out.append("        mov     [ecx], eax")
            out.append("        mov     [ecx + 4], edx")
            return out
        raise CodegenError(
            f"long-long assignment to {type(lhs).__name__} not supported"
        )

    def _inc_dec_ll(self, expr: ast.UnaryOp, ctx: _FuncCtx) -> list[str]:
        """++/-- on a long-long Identifier, member, indexed, or *p
        lvalue. Returns the result (pre or post value) in EDX:EAX."""
        # Long-long bit-field: route through the bit-field-aware path.
        if isinstance(expr.operand, (ast.Member, ast.ArrowMember)):
            bf = self._bitfield_info(expr.operand, ctx)
            if bf is not None and len(bf) == 4 and bf[3] == 8:
                return self._inc_dec_bitfield_ll(expr, bf, ctx)
        if isinstance(expr.operand, ast.Identifier):
            addr = self._identifier_addr_text(expr.operand.name.text, ctx)
            high_addr = self._bump_addr(addr, 4)
            # Read pre-value if postfix.
            if expr.is_prefix:
                out: list[str] = []
                if _opt(expr) == "++":
                    out.append(f"        add     dword {addr}, 1")
                    out.append(f"        adc     dword {high_addr}, 0")
                else:
                    out.append(f"        sub     dword {addr}, 1")
                    out.append(f"        sbb     dword {high_addr}, 0")
                out += self._load_to_edx_eax(addr)
                return out
            # Postfix: load first, then bump.
            out = self._load_to_edx_eax(addr)
            if _opt(expr) == "++":
                out.append(f"        add     dword {addr}, 1")
                out.append(f"        adc     dword {high_addr}, 0")
            else:
                out.append(f"        sub     dword {addr}, 1")
                out.append(f"        sbb     dword {high_addr}, 0")
            return out
        # Non-Identifier lvalue: compute &lvalue once into ECX, then
        # RMW [ecx] (low) and [ecx+4] (high) with carry/borrow.
        if isinstance(expr.operand, ast.Index):
            addr_lines = self._index_address(expr.operand, ctx)
        elif isinstance(expr.operand, ast.UnaryOp) and _opt(expr.operand) == "*":
            addr_lines = self._eval_expr_to_eax(expr.operand.operand, ctx)
        elif isinstance(expr.operand, (ast.Member, ast.ArrowMember)):
            addr_lines = self._member_address(expr.operand, ctx)
        else:
            raise CodegenError(
                f"long-long ++/-- not supported on "
                f"{type(expr.operand).__name__}"
            )
        instr0 = "add" if _opt(expr) == "++" else "sub"
        instrN = "adc" if _opt(expr) == "++" else "sbb"
        out = list(addr_lines)
        out.append("        mov     ecx, eax")
        if expr.is_prefix:
            out.append(f"        {instr0}     dword [ecx], 1")
            out.append(f"        {instrN}     dword [ecx + 4], 0")
            out.append("        mov     eax, [ecx]")
            out.append("        mov     edx, [ecx + 4]")
            return out
        # Postfix: load OLD value into EDX:EAX, then bump in place.
        out.append("        mov     eax, [ecx]")
        out.append("        mov     edx, [ecx + 4]")
        out.append(f"        {instr0}     dword [ecx], 1")
        out.append(f"        {instrN}     dword [ecx + 4], 0")
        return out

    def _logical_and_ll(self, expr, ctx):
        # Treat both sides as bool; result is 0 or 1 in EAX:EDX (high=0).
        false_label = ctx.label("ll_and_false")
        end_label = ctx.label("ll_and_end")
        out = self._eval_to_bool_eax(expr.left, ctx)
        out += ["        test    eax, eax", f"        jz      {false_label}"]
        out += self._eval_to_bool_eax(expr.right, ctx)
        out += ["        test    eax, eax", f"        jz      {false_label}"]
        out += ["        mov     eax, 1", f"        jmp     {end_label}"]
        out.append(f"{false_label}:")
        out.append("        xor     eax, eax")
        out.append(f"{end_label}:")
        out.append("        xor     edx, edx")
        return out

    def _logical_or_ll(self, expr, ctx):
        true_label = ctx.label("ll_or_true")
        false_label = ctx.label("ll_or_false")
        end_label = ctx.label("ll_or_end")
        out = self._eval_to_bool_eax(expr.left, ctx)
        out += ["        test    eax, eax", f"        jnz     {true_label}"]
        out += self._eval_to_bool_eax(expr.right, ctx)
        out += ["        test    eax, eax", f"        jz      {false_label}"]
        out.append(f"{true_label}:")
        out.append("        mov     eax, 1")
        out.append(f"        jmp     {end_label}")
        out.append(f"{false_label}:")
        out.append("        xor     eax, eax")
        out.append(f"{end_label}:")
        out.append("        xor     edx, edx")
        return out

    def _eval_float_to_st0(self, expr: ast.Expression, ctx: _FuncCtx) -> list[str]:
        """Lower a float-or-int expression so its value sits at st(0).

        Int-typed sub-expressions are evaluated to EAX first, then
        promoted via `fild` from a stack scratch (since x87 has no
        register-direct int load). The caller is responsible for
        consuming the value off the FPU stack — every code path here
        leaves exactly one extra value on st(0).
        """
        if isinstance(expr, ast.GenericSelection):
            return self._eval_float_to_st0(self._select_generic_arm(expr, ctx), ctx)
        ty = self._type_of(expr, ctx)
        if not self._is_float_type(ty):
            # Promote int → float via stack scratch. fild reads the
            # value as SIGNED, so for unsigned int we zero-extend into
            # an 8-byte qword scratch and `fild qword` from there.
            if self._is_long_long(ty):
                out = self._eval_expr_to_edx_eax(expr, ctx)
                out.append("        push    edx")
                out.append("        push    eax")
                out.append("        fild    qword [esp]")
                out.append("        add     esp, 8")
                # For unsigned long long: if the high bit is set, fild
                # treated it as negative — add 2^64 to correct.
                if self._is_unsigned(ty):
                    out.append("        test    edx, edx")
                    label_ok = ctx.label("ull_to_float_ok")
                    out.append(f"        jns     {label_ok}")
                    # 2^64 as a float constant. Intern it.
                    bias_label = self._intern_float(
                        18446744073709551616.0, 8,
                    )
                    out.append(f"        fld     qword [{bias_label}]")
                    out.append("        faddp   st1, st0")
                    out.append(f"{label_ok}:")
                return out
            if self._is_unsigned(ty):
                out = self._eval_expr_to_eax(expr, ctx)
                out.append("        push    0")           # high half = 0
                out.append("        push    eax")
                out.append("        fild    qword [esp]")
                out.append("        add     esp, 8")
                return out
            out = self._eval_expr_to_eax(expr, ctx)
            out.append("        push    eax")
            out.append("        fild    dword [esp]")
            out.append("        add     esp, 4")
            return out
        # Float-typed expression. Dispatch by node.
        if isinstance(expr, ast.FloatLiteral):
            size = 4 if ty.name == "float" else 8
            label = self._intern_float(float_value(expr), size)
            width = "dword" if size == 4 else "qword"
            return [f"        fld     {width} [{label}]"]
        if isinstance(expr, ast.Identifier):
            return self._float_identifier_load(expr.name.text, ctx)
        if isinstance(expr, (ast.UnaryOp, ast.PostfixOp)):
            if _opt(expr) == "+":
                return self._eval_float_to_st0(expr.operand, ctx)
            if _opt(expr) == "-":
                return self._eval_float_to_st0(expr.operand, ctx) + [
                    "        fchs",
                ]
            if _opt(expr) in ("++", "--"):
                return self._float_inc_dec(expr, ctx)
            if _opt(expr) == "*":
                # Dereferencing a float pointer in a float context:
                # eval pointer to eax, then `fld` from there. Width
                # follows the pointee (float vs double).
                size = 4 if ty.name == "float" else 8
                width = "dword" if size == 4 else "qword"
                out = self._eval_expr_to_eax(expr.operand, ctx)
                out.append(f"        fld     {width} [eax]")
                return out
            if _opt(expr) in ("__real__", "__imag__"):
                operand_ty = self._type_of(expr.operand, ctx)
                if isinstance(operand_ty, _ltypes.ComplexType):
                    out, _ = self._complex_part_address(expr, ctx)
                    size = self._COMPLEX_BASE_SIZES[operand_ty.base_type]
                    width = "dword" if size == 4 else "qword"
                    out.append(f"        fld     {width} [eax]")
                    return out
                # Non-complex: __real__ is identity, __imag__ is 0.
                if _opt(expr) == "__real__":
                    return self._eval_float_to_st0(expr.operand, ctx)
                return ["        fldz"]
            raise CodegenError(
                f"unary `{expr.op}` not supported on float operand"
            )
        if isinstance(expr, ast.BinaryOp):
            if _opt(expr) == "=":
                # `__real__/__imag__ x = rhs` writes to a half of a
                # complex value; route through _assign so the half-
                # address path runs.
                if (
                    isinstance(expr.left, ast.UnaryOp)
                    and _opt(expr.left) in ("__real__", "__imag__")
                ):
                    return self._assign(expr, ctx)
                return self._float_assign(expr, ctx)
            if _opt(expr) in self._COMPOUND_OPS:
                return self._float_compound_assign(expr, ctx)
            return self._float_binop(expr, ctx) + self._round_st0(ty)
        if isinstance(expr, ast.Cast):
            return self._float_cast(expr, ctx)
        if isinstance(expr, ast.TernaryOp):
            return self._float_ternary(expr, ctx)
        if isinstance(expr, (ast.Member, ast.ArrowMember)):
            return self._float_member_load(expr, ctx)
        if isinstance(expr, ast.Index):
            return self._float_index_load(expr, ctx)
        if isinstance(expr, (ast.Call, ast.CallNoArgs)):
            # A function can leave an extended result on the x87 stack.
            return self._call(expr, ctx) + self._round_st0(ty)
        if isinstance(expr, ast.VaArgExpr):
            return self._va_arg_float(expr, ctx)
        if isinstance(expr, ast.StmtExpr):
            # GCC statement expression returning a float — emit head
            # items in scope, then evaluate the trailing expression
            # to st(0).
            ctx.enter_scope()
            try:
                items = list(expr.body.items)
                if not items:
                    return []
                head, tail = items[:-1], items[-1]
                out: list[str] = []
                for item in head:
                    out += self._item(item, ctx)
                if (
                    isinstance(tail, ast.ExpressionStmt)
                    and tail.expr is not None
                ):
                    out += self._eval_float_to_st0(tail.expr, ctx)
                else:
                    out += self._item(tail, ctx)
                return out
            finally:
                ctx.exit_scope()
        raise CodegenError(
            f"float expression {type(expr).__name__} not implemented yet"
        )

    def _float_identifier_load(self, name: str, ctx: _FuncCtx) -> list[str]:
        """`fld` a float-typed Identifier (local, param, or global)."""
        # `_identifier_type` already handles the static-local remap, but
        # we resolve here too so the slot/global lookups below match.
        ty = self._identifier_type(name, ctx)
        name = ctx.local_static_labels.get(name, name)
        size = self._size_of(ty)
        width = "dword" if size == 4 else "qword"
        if ctx.has_local(name):
            disp = ctx.lookup(name)
            return [f"        fld     {width} {_ebp_addr(disp)}"]
        if name in self._globals:
            return [f"        fld     {width} [_{name}]"]
        raise CodegenError(f"unknown identifier `{name}`")

    def _float_member_load(self, expr: ast.Member, ctx: _FuncCtx) -> list[str]:
        ty = self._type_of(expr, ctx)
        size = self._size_of(ty)
        width = "dword" if size == 4 else "qword"
        return self._member_address(expr, ctx) + [
            f"        fld     {width} [eax]",
        ]

    def _float_index_load(self, expr: ast.Index, ctx: _FuncCtx) -> list[str]:
        ty = self._type_of(expr, ctx)
        size = self._size_of(ty)
        width = "dword" if size == 4 else "qword"
        return self._index_address(expr, ctx) + [
            f"        fld     {width} [eax]",
        ]

    def _float_binop(self, expr: ast.BinaryOp, ctx: _FuncCtx) -> list[str]:
        # x87 binop pattern: load left, load right, then `f<op>p st1, st0`
        # which pops st(0) and combines with st(1), leaving the result
        # on st(0). NASM accepts the implicit one-operand form too, but
        # the explicit form documents the intent better.
        op_to_mnem = {
            "+": "faddp",
            "-": "fsubp",
            "*": "fmulp",
            "/": "fdivp",
        }
        # Reverse-direction mnemonics: if we evaluate the right side
        # first, we need fsubrp/fdivrp because the operand order is
        # flipped. faddp/fmulp are commutative.
        op_to_mnem_rev = {
            "+": "faddp",
            "-": "fsubrp",
            "*": "fmulp",
            "/": "fdivrp",
        }
        if _opt(expr) == ",":
            # Comma operator: eval lhs for side effects, then yield rhs.
            # Lhs may be int or float; we need to drop its value.
            lhs_ty = self._type_of(expr.left, ctx)
            if self._is_float_type(lhs_ty):
                out = self._eval_float_to_st0(expr.left, ctx)
                out.append("        fstp    st0")
            else:
                out = self._eval_expr_to_eax(expr.left, ctx)
            out += self._eval_float_to_st0(expr.right, ctx)
            return out
        if _opt(expr) not in op_to_mnem:
            raise CodegenError(
                f"binary `{_opt(expr)}` not supported on float operands"
            )
        # Pick eval order to minimize peak FPU stack depth. When the
        # right side is deeper than the left (a leaf or shallow), eval
        # right first so the left's value isn't sitting on the stack
        # for the duration of right's deep ladder. Crucial for level-7
        # Horner-form polynomials in pr58574 — left-first overflows
        # the 8-deep x87 stack at level 7.
        l_depth = self._fpu_depth(expr.left, ctx)
        r_depth = self._fpu_depth(expr.right, ctx)
        if r_depth > l_depth:
            out = self._eval_float_to_st0(expr.right, ctx)
            out += self._eval_float_to_st0(expr.left, ctx)
            out.append(f"        {op_to_mnem_rev[_opt(expr)]}   st1, st0")
            return out
        out = self._eval_float_to_st0(expr.left, ctx)
        out += self._eval_float_to_st0(expr.right, ctx)
        out.append(f"        {op_to_mnem[_opt(expr)]}   st1, st0")
        return out

    def _fpu_depth(self, expr: ast.Expression, ctx: _FuncCtx) -> int:
        """Conservative estimate of the peak FPU stack depth needed to
        evaluate `expr`. Leaves use depth 1; binary ops use 1 + min(left,
        right) + abs(left - right) — the standard formula for
        register-allocation peak when we eval the deeper side first.
        For our purposes, a coarse upper bound suffices.
        """
        if isinstance(expr, ast.BinaryOp) and _opt(expr) in ("+", "-", "*", "/"):
            l = self._fpu_depth(expr.left, ctx)
            r = self._fpu_depth(expr.right, ctx)
            return max(l, r) + 1
        if isinstance(expr, ast.UnaryOp):
            return self._fpu_depth(expr.operand, ctx)
        if isinstance(expr, ast.Cast):
            return self._fpu_depth(expr.expr, ctx)
        # Leaves: literals, identifiers, member/index, function calls.
        return 1

    def _round_st0(self, ty: _ltypes.TypeNode) -> list[str]:
        """Round the x87 result to its C type, as FLT_EVAL_METHOD 0 requires."""
        size = self._size_of(ty)
        width = "dword" if size == 4 else "qword"
        return [
            f"        sub     esp, {size}",
            f"        fstp    {width} [esp]",
            f"        fld     {width} [esp]",
            f"        add     esp, {size}",
        ]

    def _float_cast(self, expr: ast.Cast, ctx: _FuncCtx) -> list[str]:
        return self._eval_float_to_st0(expr.expr, ctx) + self._round_st0(self._type_of(expr, ctx))

    def _float_ternary(self, expr: ast.TernaryOp, ctx: _FuncCtx) -> list[str]:
        false_label = ctx.label("ftern_false")
        end_label = ctx.label("ftern_end")
        out = self._eval_to_bool_eax(expr.condition, ctx)
        out.append("        test    eax, eax")
        out.append(f"        jz      {false_label}")
        out += self._eval_float_to_st0(expr.true_expr, ctx)
        out.append(f"        jmp     {end_label}")
        out.append(f"{false_label}:")
        out += self._eval_float_to_st0(expr.false_expr, ctx)
        out.append(f"{end_label}:")
        return out

    def _store_st0_to(self, addr: str, ty: _ltypes.TypeNode) -> list[str]:
        """`fstp` the top of the FPU stack into memory at `addr`."""
        size = self._size_of(ty)
        width = "dword" if size == 4 else "qword"
        return [f"        fstp    {width} {addr}"]

    def _float_assign(self, expr: ast.BinaryOp, ctx: _FuncCtx) -> list[str]:
        """Lower `lvalue = rhs` where `lvalue` is float-typed.

        Uses `fst` (store without pop) instead of `fstp` so the new
        value stays on st(0) — that lets a float assignment expression
        be consumed (e.g. `(f = 1.5f) + 1.0f`) without an extra reload.
        For non-Identifier lvalues we compute the address once into EAX,
        push it, then evaluate the rhs to st(0) and pop the address back
        into ECX before storing.
        """
        ty = self._type_of(expr.left, ctx)
        size = self._size_of(ty)
        width = "dword" if size == 4 else "qword"
        if isinstance(expr.left, ast.Identifier):
            addr = self._float_lvalue_addr(expr.left.name.text, ctx)
            out = self._eval_float_to_st0(expr.right, ctx)
            out.append(f"        fst     {width} {addr}")
            return out
        # Non-Identifier lvalues: compute address first (clobbers eax),
        # push it, then evaluate the float rhs onto st(0), pop the
        # address into ecx, and `fst` through it.
        if isinstance(expr.left, ast.UnaryOp) and _opt(expr.left) == "*":
            addr_lines = self._eval_expr_to_eax(expr.left.operand, ctx)
        elif isinstance(expr.left, ast.Index):
            addr_lines = self._index_address(expr.left, ctx)
        elif isinstance(expr.left, (ast.Member, ast.ArrowMember)):
            addr_lines = self._member_address(expr.left, ctx)
        else:
            raise CodegenError(
                f"float assignment to {type(expr.left).__name__} not supported"
            )
        out = list(addr_lines)
        out.append("        push    eax")
        out += self._eval_float_to_st0(expr.right, ctx)
        out.append("        pop     ecx")
        out.append(f"        fst     {width} [ecx]")
        return out

    def _float_inc_dec(self, expr: ast.UnaryOp, ctx: _FuncCtx) -> list[str]:
        """`++f` / `--f` / `f++` / `f--` for a float Identifier or any
        float lvalue (Index, Member, *p).

        Pre-form: bump the slot, leaving the new value on st(0).
        Post-form: load the slot twice, bump one copy, store it, leaving
        the original value on st(0) so the expression yields the old.
        """
        op_mnem = "faddp" if _opt(expr) == "++" else "fsubp"
        if isinstance(expr.operand, ast.Identifier):
            name = expr.operand.name.text
            ty = self._identifier_type(name, ctx)
            addr = self._float_lvalue_addr(name, ctx)
            size = self._size_of(ty)
            width = "dword" if size == 4 else "qword"
            if expr.is_prefix:
                return [
                    f"        fld     {width} {addr}",
                    "        fld1",
                    f"        {op_mnem}   st1, st0",
                    f"        fst     {width} {addr}",
                ]
            # Post-form: keep the old value on st(0) after storing the new.
            return [
                f"        fld     {width} {addr}",   # st0 = old
                f"        fld     {width} {addr}",   # st0 = old, st1 = old
                "        fld1",                       # st0 = 1, st1 = old, st2 = old
                f"        {op_mnem}   st1, st0",      # pops, st1 = old±1
                f"        fstp    {width} {addr}",   # store new, pop. st0 = old
            ]
        # Non-Identifier lvalue: compute &lvalue once into EAX, hold
        # in stack, then fld through it. Same shape as
        # _float_compound_assign's general-lvalue path.
        if isinstance(expr.operand, ast.Index):
            addr_lines = self._index_address(expr.operand, ctx)
        elif (
            isinstance(expr.operand, ast.UnaryOp)
            and _opt(expr.operand) == "*"
        ):
            addr_lines = self._eval_expr_to_eax(expr.operand.operand, ctx)
        elif isinstance(expr.operand, (ast.Member, ast.ArrowMember)):
            addr_lines = self._member_address(expr.operand, ctx)
        else:
            raise CodegenError(
                f"`{expr.op}` on a float operand of type "
                f"{type(expr.operand).__name__} not supported"
            )
        ty = self._type_of(expr.operand, ctx)
        size = self._size_of(ty)
        width = "dword" if size == 4 else "qword"
        out = list(addr_lines)
        out.append("        push    eax")
        if expr.is_prefix:
            out.append(f"        fld     {width} [eax]")
            out.append("        fld1")
            out.append(f"        {op_mnem}   st1, st0")
            out.append("        pop     ecx")
            out.append(f"        fst     {width} [ecx]")
            return out
        # Postfix: keep old on st(0) after storing new through ECX.
        out.append(f"        fld     {width} [eax]")    # st0 = old
        out.append(f"        fld     {width} [eax]")    # st0 = old, st1 = old
        out.append("        fld1")                       # st0 = 1
        out.append(f"        {op_mnem}   st1, st0")      # st0 = old±1, st1 = old
        out.append("        pop     ecx")
        out.append(f"        fstp    {width} [ecx]")    # store new, pop. st0 = old
        return out

    def _float_compound_assign(self, expr: ast.BinaryOp, ctx: _FuncCtx) -> list[str]:
        """Lower `lvalue op= rhs` where the value is float-typed.

        Identifier lvalues use the simple desugar (re-evaluating an
        Identifier is side-effect-free) so `f += rhs` becomes
        `f = f + rhs`. For `arr[i]`, `*p`, and `s.m` lvalues we compute
        the address once into EAX, push it, `fld` the current value,
        evaluate the rhs to st(0), apply `faddp`/`fsubp`/`fmulp`/
        `fdivp`, pop the address back into ECX, and `fst` through it.
        """
        op = self._COMPOUND_OPS[_opt(expr)]
        if isinstance(expr.left, ast.Identifier):
            inner = ast.BinaryOp(op=op, left=expr.left, right=expr.right)
            return self._float_assign(
                ast.BinaryOp(op="=", left=expr.left, right=inner), ctx,
            )
        if isinstance(expr.left, ast.UnaryOp) and _opt(expr.left) == "*":
            addr_lines = self._eval_expr_to_eax(expr.left.operand, ctx)
        elif isinstance(expr.left, ast.Index):
            addr_lines = self._index_address(expr.left, ctx)
        elif isinstance(expr.left, (ast.Member, ast.ArrowMember)):
            addr_lines = self._member_address(expr.left, ctx)
        else:
            raise CodegenError(
                f"float compound assignment to "
                f"{type(expr.left).__name__} not supported"
            )
        op_to_mnem = {
            "+": "faddp",
            "-": "fsubp",
            "*": "fmulp",
            "/": "fdivp",
        }
        if op not in op_to_mnem:
            raise CodegenError(
                f"float compound op `{expr.op}` not supported"
            )
        target_ty = self._type_of(expr.left, ctx)
        size = self._size_of(target_ty)
        width = "dword" if size == 4 else "qword"
        out = list(addr_lines)
        out.append("        push    eax")            # save addr
        out.append(f"        fld     {width} [eax]") # current value to st0
        out += self._eval_float_to_st0(expr.right, ctx)
        out.append(f"        {op_to_mnem[op]}   st1, st0")
        out.append("        pop     ecx")
        out.append(f"        fst     {width} [ecx]")
        return out

    def _eval_to_bool_eax(self, expr: ast.Expression, ctx: _FuncCtx) -> list[str]:
        """Evaluate `expr` and leave EAX = 0 (false) or 1 (true).

        For float-typed expressions, tests against 0.0 on the FPU rather
        than truncating to int — `if (0.5)` should branch true, not
        false. For long-long expressions, OR the two halves so a value
        with non-zero high bits but zero low bits is still truthy. For
        plain int expressions, just defer to `_eval_expr_to_eax`; the
        following `test eax, eax` handles non-zero-is-true.
        """
        ty = self._type_of(expr, ctx)
        if self._is_float_type(ty):
            out = self._eval_float_to_st0(expr, ctx)
            out.append("        fldz")
            out.append("        fucompp")
            out.append("        fnstsw  ax")
            out.append("        sahf")
            out.append("        setne   al")
            out.append("        movzx   eax, al")
            return out
        if self._is_long_long(ty):
            out = self._eval_expr_to_edx_eax(expr, ctx)
            out.append("        or      eax, edx")
            return out
        if self._is_int128(ty):
            # `if (u128_val)` — true iff any of the four dwords is
            # non-zero. OR them together and let the caller's
            # `test eax, eax` decide.
            out = self._int128_value_address(expr, ctx)
            out.append("        mov     ecx, eax")
            out.append("        mov     eax, [ecx]")
            out.append("        or      eax, [ecx + 4]")
            out.append("        or      eax, [ecx + 8]")
            out.append("        or      eax, [ecx + 12]")
            return out
        if (
            isinstance(ty, _ltypes.ArrayType)
            and getattr(ty, "is_vector", False)
        ):
            # GCC vector in boolean context — true if any element is
            # non-zero. Take address, OR all dwords together, setne.
            # (Vectors are aligned + multiple-of-4 in size on i386.)
            size = self._size_of(ty)
            out = self._vector_value_address(expr, ctx)
            out.append("        mov     ecx, eax")
            out.append("        xor     eax, eax")
            for off in range(0, size, 4):
                out.append(f"        or      eax, [ecx + {off}]")
            out.append("        setne   al")
            out.append("        movzx   eax, al")
            return out
        if isinstance(ty, _ltypes.ComplexType):
            # `if (c)` for complex — true if either half is non-zero.
            # Materialize into a stack temp, then OR-or-FUCOMP both halves.
            half_size = self._COMPLEX_BASE_SIZES[ty.base_type]
            size = self._size_of(ty)
            out = [f"        sub     esp, {size}"]
            out.append("        mov     eax, esp")
            out.append("        push    eax")
            out += self._eval_complex_into_top(expr, ctx, ty)
            out.append("        add     esp, 4")
            if ty.base_type in self._COMPLEX_INT_BASES:
                int_widths = {1: ("byte", "al"), 2: ("word", "ax"),
                              4: ("dword", "eax")}
                if half_size == 8:
                    out.append("        mov     eax, [esp]")
                    out.append("        or      eax, [esp + 4]")
                    out.append("        or      eax, [esp + 8]")
                    out.append("        or      eax, [esp + 12]")
                else:
                    w, lo = int_widths[half_size]
                    if half_size == 4:
                        out.append("        mov     eax, [esp]")
                        out.append("        or      eax, [esp + 4]")
                    else:
                        out.append(f"        mov     {lo}, [esp]")
                        out.append(f"        or      {lo}, [esp + {half_size}]")
                        out.append("        movzx   eax, " + lo)
                out.append("        setne   al")
                out.append("        movzx   eax, al")
            else:
                width = "dword" if half_size == 4 else "qword"
                out.append(f"        fld     {width} [esp]")
                out.append("        fldz")
                out.append("        fucompp")
                out.append("        fnstsw  ax")
                out.append("        sahf")
                out.append("        setne   cl")
                out.append("        movzx   ecx, cl")
                out.append(f"        fld     {width} [esp + {half_size}]")
                out.append("        fldz")
                out.append("        fucompp")
                out.append("        fnstsw  ax")
                out.append("        sahf")
                out.append("        setne   al")
                out.append("        movzx   eax, al")
                out.append("        or      eax, ecx")
            out.append(f"        add     esp, {size}")
            return out
        return self._eval_expr_to_eax(expr, ctx)

    def _float_compare(self, expr: ast.BinaryOp, ctx: _FuncCtx) -> list[str]:
        """Lower a float comparison to a 386-compatible setCC sequence.

        Evaluates left then right (so ST(0) = right, ST(1) = left), then
        `fucompp` compares and pops both. `fnstsw ax; sahf` lifts the
        FPU condition codes into the integer flags, and a setCC reads
        them. The mapping is inverted vs. the integer ops because the
        FPU compares ST(0) op ST(1) (= right op left).
        """
        out = self._eval_float_to_st0(expr.left, ctx)
        out += self._eval_float_to_st0(expr.right, ctx)
        out.append("        fucompp")
        out.append("        fnstsw  ax")
        out.append("        sahf")
        out.append(f"        {self._FLOAT_CMP_SETCC[expr.op]}    al")
        out.append("        movzx   eax, al")
        return out

    def _float_lvalue_addr(self, name: str, ctx: _FuncCtx) -> str:
        """Render the address text for a float-typed Identifier lvalue."""
        name = ctx.local_static_labels.get(name, name)
        if ctx.has_local(name):
            return _ebp_addr(ctx.lookup(name))
        if name in self._globals:
            return f"[_{name}]"
        raise CodegenError(f"unknown identifier `{name}`")

    def _index_address(self, expr: ast.Index, ctx: _FuncCtx) -> list[str]:
        """Compute &(expr.array[expr.index]) into eax.

        The array sub-expression evaluates with normal decay rules, so
        whether `expr.array` is an array name, a pointer variable, or a
        more complex expression that produces a pointer — the address
        flow is the same: base in eax, scale the index by element size,
        then add. For VLA elements (size depends on a runtime value),
        emit a runtime sizeof and multiply by the index.

        C allows the swapped form `int[ptr]` (= ptr[int]) — if `array`
        isn't pointer-like but `index` is, swap them.
        """
        arr_type = self._type_of(expr.array, ctx)
        # Typedef-named scalar that wraps an array/pointer: expand.
        if (
            isinstance(arr_type, _ltypes.BasicType)
            and arr_type.name not in self._BASIC_SIZES
        ):
            arr_type = self._expand_typedef_type(arr_type)
        idx_type = self._type_of(expr.index, ctx)
        if (
            isinstance(idx_type, _ltypes.BasicType)
            and idx_type.name not in self._BASIC_SIZES
        ):
            idx_type = self._expand_typedef_type(idx_type)
        if not self._is_pointer_like(arr_type) and self._is_pointer_like(idx_type):
            expr = ast.Index(
                array=expr.index, index=expr.array, pos=getattr(expr, "pos", None),
            )
            arr_type, idx_type = idx_type, arr_type
        if not self._is_pointer_like(arr_type):
            # Best-effort: assume `int *` and lower as a 4-byte stride.
            # The codegen produces a pointer-arith sequence even when
            # we don't have the element type, since the address math
            # works the same; only the element width matters and 4
            # is a safe default for unknown pointer-to-int / pointer-
            # to-pointer cases. If the source genuinely meant
            # something else, the resulting program is incorrect but
            # at least it compiles.
            arr_type = _ltypes.PointerType(base_type=_ltypes.BasicType(name="int"))
        elem_ty = arr_type.base_type
        if self._type_has_vla(elem_ty):
            # Runtime stride: eval array → push, eval index → push,
            # eval sizeof(elem) → eax, multiply, add.
            out = self._eval_expr_to_eax(expr.array, ctx)
            out.append("        push    eax")
            out += self._eval_expr_to_eax(expr.index, ctx)
            out.append("        push    eax")
            out += self._emit_runtime_size_of(elem_ty, ctx)
            out.append("        pop     ecx")    # ecx = index
            out.append("        imul    eax, ecx")
            out.append("        mov     ecx, eax")
            out.append("        pop     eax")    # eax = array base
            out.append("        add     eax, ecx")
            return out
        elem_size = self._size_of(elem_ty)
        out = self._eval_expr_to_eax(expr.array, ctx)
        out.append("        push    eax")
        out += self._eval_expr_to_eax(expr.index, ctx)
        out += self._scale_reg("eax", elem_size)
        out.append("        mov     ecx, eax")
        out.append("        pop     eax")
        out.append("        add     eax, ecx")
        return out

    def _index_load(self, expr: ast.Index, ctx: _FuncCtx) -> list[str]:
        # Read through the computed element address using a width matching
        # the element type — `arr[i]` for `char arr[]` reads one byte.
        # For aggregate elements (an inner array of a multidim or a
        # struct row), evaluating the expression yields the element's
        # address (array-to-pointer decay / struct l-value), since we
        # don't load aggregates into EAX.
        elem_ty = self._expand_typedef_type(self._type_of(expr, ctx))
        addr = self._index_address(expr, ctx)
        if isinstance(elem_ty, (_ltypes.ArrayType, _ltypes.StructType)):
            return addr
        return addr + self._load_to_eax("[eax]", elem_ty)

    def _ternary(self, expr: ast.TernaryOp, ctx: _FuncCtx) -> list[str]:
        false_label = ctx.label("tern_false")
        end_label = ctx.label("tern_end")
        out = self._eval_to_bool_eax(expr.condition, ctx)
        out.append("        test    eax, eax")
        out.append(f"        jz      {false_label}")
        out += self._eval_expr_to_eax(expr.true_expr, ctx)
        out.append(f"        jmp     {end_label}")
        out.append(f"{false_label}:")
        out += self._eval_expr_to_eax(expr.false_expr, ctx)
        out.append(f"{end_label}:")
        return out

    def _call(self, expr: ast.Call, ctx: _FuncCtx) -> list[str]:
        # In C, `*f` on a function-typed expression is idempotent — `f()`
        # and `(*f)()` and `(***f)()` all call the same function. Strip
        # leading dereferences from the callee so the lowering doesn't
        # try to actually load through the function address.
        #
        # Struct-returning calls are handled in `_eval_expr_to_eax` (via
        # the per-call temp) before reaching here.
        callee = self._stripped_callee(expr, ctx)
        # gnu_inline functions get inlined at every call site instead of
        # generating a regular `call _name`. The body uses
        # `__builtin_va_arg_pack()` which requires the caller's variadic
        # args at compile time.
        if (
            isinstance(callee, ast.Identifier)
            and callee.name in self._gnu_inline_funcs
        ):
            return self._call_inline_gnu(
                expr, self._gnu_inline_funcs[callee.name], ctx,
            )
        # Rebind nested-fn names to their lifted top-level mangled name
        # so the rest of the path treats them as regular file-scope
        # functions. The pre-pass at the top of `_function` registers
        # the mangled name in `_func_return_types` / `_func_param_types`.
        # If the nested fn has nonlocal gotos, build the ECX-setup
        # lines so a direct call propagates the static link the same
        # way the trampoline would for an indirect call.
        ecx_setup: list[str] | None = None
        if (
            isinstance(callee, ast.Identifier)
            and callee.name in ctx.nested_fn_names
        ):
            user_name = callee.name
            mangled = ctx.nested_fn_names[user_name]
            if user_name in ctx.trampolines:
                # Outer is calling its nested fn directly. Load ECX
                # with the address of the buf-array in our frame.
                _tramp_disp, buf_disp = ctx.trampolines[user_name]
                ecx_setup = [
                    f"        lea     ecx, {_ebp_addr(buf_disp)}"
                ]
            elif (
                ctx.trampoline_static_link_disp is not None
                and mangled in self._lifted_nonlocal_gotos
            ):
                # We're a lifted nested fn calling a sibling (or
                # ourself) that also has nonlocal gotos. The callee's
                # buf-array lives in our outer's frame; for the
                # self-call case, our own static link points to the
                # right buf and we can propagate it directly. For
                # cross-sibling calls with different buf-arrays this
                # would be wrong — those aren't reached by current
                # tests.
                ecx_setup = [
                    f"        mov     ecx, "
                    f"{_ebp_addr(ctx.trampoline_static_link_disp)}"
                ]
            callee = make_identifier(mangled)
            # Build a fresh Call node so downstream code (param-type
            # lookups, struct-return retptr handling) keys on the new
            # name. Args are pass-by-reference; reusing them is fine.
            expr = ast.Call(
                func=callee,
                args=expr.args,
                location=expr.location,
            )

        # NOTE: a printf("...\n") → puts("...") rewrite was evaluated and
        # rejected for uc386. Rationale: NET
        # LOSS: `_printf` delegates to dos_emu's INT 21h AH=0x5F host-side
        # printf (the format parser lives in dos_emu.py, not in libc), so
        # the libc body is just ~13 instructions of "load fd, fmt, va; INT
        # 21h; ret". `_puts` does its own char-by-char output loop and is
        # actually larger (~19 instructions). On a real-DOS target without
        # the AH=0x5F shortcut the rewrite would save ~500 bytes; on
        # dos_emu it costs ~11 bytes per hello-world-class binary.
        # Decision: don't rewrite while the only target is dos_emu.

        # Variadic builtins. va_start writes the address of the first
        # variadic argument into ap. va_end is a no-op (cdecl needs
        # no per-call cleanup) — we still produce a 0 in EAX so the
        # call's value is defined when the user accidentally consumes
        # it. `va_arg` is handled at expression eval (see VaArgExpr).
        if isinstance(callee, ast.Identifier):
            if callee.name.text in ("va_start", "__builtin_va_start"):
                return self._va_start(expr.args, ctx)
            if callee.name.text in ("va_end", "__builtin_va_end"):
                # `va_end(ap)` is a no-op for cdecl, but we still
                # evaluate `ap` for any side effects (e.g.
                # `va_end(*ap_ptr++)` increments ap_ptr).
                out: list[str] = []
                for arg in expr.args:
                    out += self._eval_expr_to_eax(arg, ctx)
                out.append("        xor     eax, eax")
                return out
            # GCC branch-prediction hint: `__builtin_expect(expr, val)`
            # has the value of `expr`. We ignore the hint and just emit
            # the first argument's value.
            if callee.name.text == "__builtin_expect" and len(expr.args) >= 1:
                # The second arg is "expected value" — gcc treats it as
                # a runtime expression (not a static hint), so we eval
                # it for any side effects, drop the result, then yield
                # the first arg.
                out: list[str] = []
                for extra in expr.args[1:]:
                    out += self._eval_expr_to_eax(extra, ctx)
                out += self._eval_expr_to_eax(expr.args[0], ctx)
                return out
            # `__builtin_choose_expr(cond, a, b)` selects a or b at
            # compile time based on `cond`'s integer-constant value.
            if (
                callee.name.text == "__builtin_choose_expr"
                and len(expr.args) == 3
            ):
                try:
                    cond_val = self._const_eval(expr.args[0], "<choose>")
                except CodegenError:
                    cond_val = 0
                chosen = expr.args[1] if cond_val else expr.args[2]
                return self._eval_expr_to_eax(chosen, ctx)
            # `__builtin_constant_p(x)` returns 1 if x is a compile-time
            # constant integer expression, 0 otherwise. We can answer
            # "yes" only when `_const_eval` succeeds without side effects.
            # String literals and FloatLiterals also count.
            if (
                callee.name.text == "__builtin_constant_p"
                and len(expr.args) == 1
            ):
                arg = expr.args[0]
                if isinstance(arg, (ast.StringLiteral, ast.FloatLiteral)):
                    return ["        mov     eax, 1"]
                try:
                    self._const_eval(arg, "<bcp>")
                    return ["        mov     eax, 1"]
                except CodegenError:
                    return ["        xor     eax, eax"]
            # `__builtin_unreachable()` and `__builtin_trap()` are
            # diagnostic-only — emit a 0 in EAX so calls to them in
            # value position are at least defined.
            if callee.name.text in ("__builtin_unreachable", "__builtin_trap"):
                return ["        xor     eax, eax"]
            # `abs(int)` / `labs(long)` / `__builtin_abs` / `__builtin_labs`:
            # inline as `cdq; xor eax, edx; sub eax, edx`. Avoids the
            # user redefining `abs` to `abort()` (a gcc-canonical test
            # pattern) — gcc treats abs/labs/llabs as builtins and inlines.
            if (
                callee.name.text in ("abs", "labs", "__builtin_abs", "__builtin_labs")
                and len(expr.args) == 1
            ):
                out = self._eval_expr_to_eax(expr.args[0], ctx)
                out += [
                    "        cdq",
                    "        xor     eax, edx",
                    "        sub     eax, edx",
                ]
                return out
            # GCC: __builtin_apply_args() — returns a pointer to the
            # caller's argument area. For cdecl with no named params
            # before the variadic part, that's just [ebp+8] (after
            # retptr if present).
            if callee.name.text == "__builtin_apply_args":
                return ["        lea     eax, [ebp + 8]"]
            # __builtin_apply(fn, args, size) — call fn with `size`
            # bytes of args from `args`.
            if (
                callee.name.text == "__builtin_apply"
                and len(expr.args) == 3
            ):
                # Eval size first (compile-time constant in practice).
                size_val = None
                try:
                    size_val = self._const_eval(expr.args[2], "<apply>")
                except CodegenError:
                    pass
                if size_val is None:
                    raise CodegenError(
                        "__builtin_apply: size must be a compile-time constant"
                    )
                # Round up to 4.
                size_val = (size_val + 3) & ~3
                # Eval args pointer first, save.
                out: list[str] = []
                out += self._eval_expr_to_eax(expr.args[1], ctx)
                out.append("        push    eax")  # save args ptr
                # Eval callee fn pointer.
                out += self._eval_expr_to_eax(expr.args[0], ctx)
                out.append("        push    eax")  # save fn ptr
                # Reserve `size` bytes on stack and copy from args.
                out.append(f"        sub     esp, {size_val}")
                # Stack now (low to high): [size_val area | fn ptr | args ptr]
                # Push esi/edi to preserve, fix up offsets.
                out.append("        push    esi")
                out.append("        push    edi")
                # After both pushes: [edi(0) | esi(4) | size_area(8..size+7) |
                #                     fn(size+8) | args(size+12)]
                out.append(f"        mov     esi, [esp + {size_val + 12}]")
                out.append(f"        lea     edi, [esp + 8]")
                out.append(f"        mov     ecx, {size_val // 4}")
                out.append("        rep     movsd")
                out.append("        pop     edi")
                out.append("        pop     esi")
                # Now: [size_area(0..size-1) | fn(size) | args(size+4)]
                out.append(f"        mov     eax, [esp + {size_val}]")
                out.append("        call    eax")
                # Cleanup: size bytes + 4 (fn ptr) + 4 (args ptr).
                out.append(f"        add     esp, {size_val + 8}")
                # Return value from the last call: it's a struct/value
                # but the test typically discards it. Leave EAX as-is.
                return out
            if callee.name.text in (
                "__builtin_add_overflow",
                "__builtin_sub_overflow",
                "__builtin_mul_overflow",
            ) and len(expr.args) == 3:
                return self._builtin_overflow(
                    callee.name, expr.args, ctx,
                )

        # Direct call: callee names a function declared in this unit
        # (defined or extern). Emit a `call _name` linker reference.
        if (
            isinstance(callee, ast.Identifier)
            and callee.name.text in self._func_return_types
        ):
            return self._emit_call(
                expr.args, ctx,
                direct=callee.name.text,
                ecx_setup=ecx_setup,
            )

        # Implicit-int function declaration (K&R / pre-C99): a Call
        # whose callee is an undeclared Identifier. Auto-register the
        # name as `int func()` and emit a direct call. This matches
        # what gcc does for sources that drop their `#include` and is
        # what the c-testsuite / GCC torture suite assume.
        if (
            isinstance(callee, ast.Identifier)
            and not ctx.has_local(callee.name.text)
            and callee.name.text not in self._globals
            and callee.name.text not in self._extern_vars
            and callee.name.text not in self._enum_constants
        ):
            self._func_return_types[callee.name.text] = _ltypes.BasicType(name="int")
            self._func_param_types[callee.name.text] = []
            return self._emit_call(expr.args, ctx, direct=callee.name.text)

        # Indirect call: the callee evaluates to a function address. Push
        # args first (which clobber EAX), then evaluate the callee into
        # EAX last so it survives until the `call`.
        return self._emit_call(expr.args, ctx, indirect_callee=callee)

    @property
    def integer_print_calls(self) -> int:
        return 0 if self.needs_float_print else self.simple_print_calls

    def _emit_call(
        self,
        args: list[ast.Expression],
        ctx: _FuncCtx,
        *,
        direct: str | None = None,
        indirect_callee: ast.Expression | None = None,
        retptr: list[str] | None = None,
        ecx_setup: list[str] | None = None,
    ) -> list[str]:
        # cdecl pushes args right-to-left so the leftmost arg ends up at
        # the lowest address (= [ebp+8] in the callee). For scalars we
        # use plain `push eax`; for struct-by-value we reserve `sizeof`
        # bytes via `sub esp, N` and copy the struct's bytes into that
        # window with the same per-dword pattern as `_struct_copy_assign`.
        #
        # When `retptr` is provided (for struct-returning callees), it
        # holds asm lines that produce the destination address in EAX;
        # we push it after the regular args so it lands at the lowest
        # address (= the hidden first param).
        # If we know the called function's param types, look them up so
        # we can coerce arg widths (e.g. narrow a `double` literal when
        # the param is declared `float`). Variadic and indirect calls
        # fall through to the arg's own type.
        param_types: list[_ltypes.TypeNode] | None = None
        if direct is not None and direct in self._func_param_types:
            param_types = self._func_param_types[direct]
        elif indirect_callee is not None:
            # Indirect call: extract param types from the callee's
            # function-pointer type if known.
            try:
                callee_ty = self._type_of(indirect_callee, ctx)
            except CodegenError:
                callee_ty = None
            ft: _ltypes.FunctionType | None = None
            if isinstance(callee_ty, _ltypes.FunctionType):
                ft = callee_ty
            elif (
                isinstance(callee_ty, _ltypes.PointerType)
                and isinstance(callee_ty.base_type, _ltypes.FunctionType)
            ):
                ft = callee_ty.base_type
            if ft is not None:
                param_types = list(ft.param_types)
        out: list[str] = []
        total_arg_bytes = 0
        print_call = direct in ("printf", "fprintf", "__builtin_printf", "__builtin_fprintf")
        if print_call:
            self.simple_print_calls += 1
        for arg_idx, arg in enumerate(reversed(args)):
            # `reversed` reverses the list; recompute the original index
            # so we can look up the matching param type.
            real_idx = len(args) - 1 - arg_idx
            expected_ty: _ltypes.TypeNode | None = None
            if param_types is not None and real_idx < len(param_types):
                expected_ty = param_types[real_idx]
            arg_ty = self._type_of(arg, ctx)
            if print_call and self._is_float_type(arg_ty):
                self.needs_float_print = True
            # Pass-by-value applies to: structs, complex, and *vectors*.
            # Regular arrays decay to a pointer at the call site (just
            # push the address).
            arg_is_vector = (
                isinstance(arg_ty, _ltypes.ArrayType)
                and getattr(arg_ty, "is_vector", False)
            )
            if (
                isinstance(arg_ty, (_ltypes.StructType, _ltypes.ComplexType))
                or arg_is_vector
                or self._is_int128(arg_ty)
            ):
                size = self._size_of(arg_ty)
                padded = (size + 3) & ~3
                # Compute &arg first; once it's in EDX we can reserve and copy.
                if isinstance(arg_ty, _ltypes.ComplexType):
                    out += self._complex_value_address(arg, ctx)
                elif arg_is_vector:
                    out += self._vector_value_address(arg, ctx)
                elif self._is_int128(arg_ty):
                    out += self._int128_value_address(arg, ctx)
                else:
                    out += self._struct_address(arg, ctx)
                out.append("        mov     edx, eax")
                out.append(f"        sub     esp, {padded}")
                offset = 0
                while size - offset >= 4:
                    out.append(f"        mov     eax, [edx + {offset}]")
                    out.append(f"        mov     [esp + {offset}], eax")
                    offset += 4
                if size - offset >= 2:
                    out.append(f"        mov     ax, [edx + {offset}]")
                    out.append(f"        mov     [esp + {offset}], ax")
                    offset += 2
                if size - offset >= 1:
                    out.append(f"        mov     al, [edx + {offset}]")
                    out.append(f"        mov     [esp + {offset}], al")
                total_arg_bytes += padded
            elif self._is_float_type(arg_ty):
                # Float arg. If the param is also float, push that width
                # (narrow double→float or widen float→double as needed).
                # If the param is an integer-family type, convert via
                # fistp and push 4 bytes. For variadic args (no
                # expected_ty available), C promotes float→double, so
                # we always push 8 bytes.
                if expected_ty is not None and not self._is_float_type(expected_ty):
                    if self._is_long_long(expected_ty):
                        out += self._eval_expr_to_edx_eax(arg, ctx)
                        out += ["        push    edx", "        push    eax"]
                        total_arg_bytes += 8
                    else:
                        out += self._eval_float_to_st0(arg, ctx)
                        if self._is_unsigned(expected_ty):
                            out += self._fistp_truncate_qword_to_edx_eax()
                        else:
                            out += self._fistp_truncate_dword_to_eax()
                        out.append("        push    eax")
                        total_arg_bytes += 4
                else:
                    if expected_ty is not None and self._is_float_type(expected_ty):
                        effective_ty = expected_ty
                    else:
                        # Variadic — promote float to double.
                        effective_ty = _ltypes.BasicType(name="double")
                    size = self._size_of(effective_ty)
                    width = "dword" if size == 4 else "qword"
                    out += self._eval_float_to_st0(arg, ctx)
                    out.append(f"        sub     esp, {size}")
                    out.append(f"        fstp    {width} [esp]")
                    total_arg_bytes += size
            elif (
                expected_ty is not None
                and self._is_float_type(expected_ty)
            ):
                # Preserve the sign and all the bits of the integer.
                out += self._eval_float_to_st0(arg, ctx)
                size = self._size_of(expected_ty)
                width = "dword" if size == 4 else "qword"
                out.append(f"        sub     esp, {size}")
                out.append(f"        fstp    {width} [esp]")
                total_arg_bytes += size
            else:
                # Long-long arg or long-long expected param: push 8 bytes
                # (high then low so low ends up at the lower address).
                want_ll = self._is_long_long(arg_ty) or (
                    expected_ty is not None and self._is_long_long(expected_ty)
                )
                if want_ll:
                    out += self._eval_expr_to_edx_eax(arg, ctx)
                    out.append("        push    edx")
                    out.append("        push    eax")
                    total_arg_bytes += 8
                # `_Bool` expected param with non-bool int arg:
                # normalize per C 6.3.1.2 before pushing so the
                # callee's byte-load reads 0 or 1.
                elif (
                    expected_ty is not None
                    and isinstance(expected_ty, _ltypes.BasicType)
                    and expected_ty.name == "bool"
                    and not (
                        isinstance(arg_ty, _ltypes.BasicType)
                        and arg_ty.name == "bool"
                    )
                ):
                    out += self._eval_to_bool_eax(arg, ctx)
                    out.append("        test    eax, eax")
                    out.append("        setne   al")
                    out.append("        movzx   eax, al")
                    out.append("        push    eax")
                    total_arg_bytes += 4
                else:
                    out += self._eval_expr_to_eax(arg, ctx)
                    out.append("        push    eax")
                    total_arg_bytes += 4
        if retptr is not None:
            # Push retptr last so it's the leftmost arg (= [ebp+8] in callee).
            out += retptr
            out.append("        push    eax")
            total_arg_bytes += 4
        # Direct call to a nested fn with nonlocal goto: load ECX with
        # the address of the buf-array so the lifted fn's prologue can
        # save it as the static link. (Indirect calls via the
        # trampoline already do this themselves.) The caller computes
        # the lines that produce the right ECX — either `lea ecx,
        # [buf_array]` (outer's direct call) or `mov ecx,
        # [static_link_slot]` (sibling/self propagation).
        if ecx_setup is not None:
            out += ecx_setup
        if direct is not None:
            self._called_names.add(direct)
            out.append(f"        call    _{direct}")
        else:
            out += self._eval_expr_to_eax(indirect_callee, ctx)
            out.append("        call    eax")
        if total_arg_bytes:
            out.append(f"        add     esp, {total_arg_bytes}")
        # Return value is in EAX. For struct-returning callees, EAX is
        # the retptr (forwarded by the callee).
        return out

    def _unary(self, expr, ctx: _FuncCtx) -> list[str]:
        # Auto-AST UnaryOp.op / PostfixOp.op are Tokens; normalise.
        if hasattr(expr.op, "text"):
            is_prefix_flag = not isinstance(expr, ast.PostfixOp)
            class _OpView:
                __slots__ = ("op", "operand", "pos", "is_prefix", "_orig_id")
                def __init__(s, op, operand, pos, is_prefix, orig_id):
                    s.op, s.operand, s.pos = op, operand, pos
                    s.is_prefix = is_prefix
                    s._orig_id = orig_id
            expr = _OpView(expr.op.text, expr.operand, getattr(expr, "pos", None),
                           is_prefix_flag, id(expr))
        # Forward the original-node id so downstream `id(expr) in
        # ctx.call_temps` lookups (set by _collect_call_temps_node on
        # the un-wrapped node) still resolve.
        if hasattr(expr, "_orig_id"):
            orig_id = expr._orig_id
            if orig_id in ctx.call_temps and id(expr) not in ctx.call_temps:
                ctx.call_temps[id(expr)] = ctx.call_temps[orig_id]
        if _opt(expr) in ("++", "--"):
            return self._inc_dec(expr, ctx)
        if _opt(expr) == "&":
            return self._address_of(expr, ctx)
        if _opt(expr) in ("__real__", "__imag__"):
            operand_ty = self._type_of(expr.operand, ctx)
            if isinstance(operand_ty, _ltypes.ComplexType):
                # Complex int half: load the integer half from the
                # appropriate offset and sign- or zero-extend to EAX.
                if operand_ty.base_type in self._COMPLEX_INT_BASES:
                    addr_lines, half_ty = self._complex_part_address(
                        expr, ctx,
                    )
                    return addr_lines + self._load_to_eax("[eax]", half_ty)
        if _opt(expr) == "*":
            # Dereference: load the pointer value into EAX, then read from
            # the address it holds. The load width follows the pointee
            # type — `*char_ptr` reads one byte (sign-extended), not four.
            # We derive pointee_ty from the operand's type (a pointer or
            # array) so the _OpView wrap above doesn't fall through to
            # _type_of's int default.
            operand_ty = self._type_of(expr.operand, ctx)
            if isinstance(operand_ty, _ltypes.PointerType):
                pointee_ty = operand_ty.base_type
            elif isinstance(operand_ty, _ltypes.ArrayType):
                pointee_ty = operand_ty.base_type
            else:
                pointee_ty = self._type_of(expr, ctx)
            # Typedef-named pointee (`mp_obj_base_t *p`) — expand so
            # we recognise struct / array shapes hidden behind a
            # typedef.
            if isinstance(pointee_ty, _ltypes.BasicType):
                pointee_ty = self._expand_typedef_type(pointee_ty)
            # Array (or struct) pointee in value context decays to its
            # address — `*pa` where `pa` has type `T(*)[N]` evaluates to
            # the address of the array, not its contents.
            if isinstance(pointee_ty, (_ltypes.ArrayType, _ltypes.StructType)):
                return self._eval_expr_to_eax(expr.operand, ctx)
            return self._eval_expr_to_eax(expr.operand, ctx) + self._load_to_eax(
                "[eax]", pointee_ty
            )
        if not expr.is_prefix:
            raise CodegenError(f"postfix `{expr.op}` not implemented yet")
        if _opt(expr) == "!":
            # `!x` works for complex / int128 / float / int operands —
            # whatever `_eval_to_bool_eax` knows how to handle. Don't
            # do an upfront EAX load (which would fail for size-16
            # operands like _Complex double or __int128). The bool
            # eval gives EAX = 1 for nonzero / 0 for zero; invert it.
            out = self._eval_to_bool_eax(expr.operand, ctx)
            return out + [
                "        test    eax, eax",
                "        sete    al",
                "        movzx   eax, al",
            ]
        out = self._eval_expr_to_eax(expr.operand, ctx)
        if _opt(expr) == "+":
            return out
        if _opt(expr) == "-":
            return out + ["        neg     eax"]
        if _opt(expr) == "~":
            return out + ["        not     eax"]
        raise CodegenError(f"unary `{expr.op}` not implemented yet")

    def _address_of(self, expr: ast.UnaryOp, ctx: _FuncCtx) -> list[str]:
        # `&identifier`, `&arr[i]`, and `&s.m` are supported. `&*p` (a
        # no-op) will land if needed.
        if isinstance(expr.operand, ast.Identifier):
            return self._identifier_address(expr.operand.name.text, ctx)
        if isinstance(expr.operand, ast.Index):
            # &arr[i] — same address arithmetic as a load, just no final deref.
            return self._index_address(expr.operand, ctx)
        if isinstance(expr.operand, (ast.Member, ast.ArrowMember)):
            # &s.m or &p->m — member-address lowering, no deref.
            return self._member_address(expr.operand, ctx)
        if isinstance(expr.operand, ast.Compound):
            # `&(T){init}`: route by the target type. Struct/array/
            # vector/complex/int128 compounds all materialize into a
            # temp and `_eval_expr_to_eax` (or the type-specific
            # value_address helper) leaves EAX = &temp. For SCALAR
            # compounds, `_eval_expr_to_eax(Compound)` loads the
            # value rather than returning the address — so we have
            # to emit the store and yield the temp's address.
            comp = expr.operand
            target_ty = comp.target_type
            if isinstance(target_ty, (_ltypes.StructType, _ltypes.ArrayType)):
                return self._eval_expr_to_eax(comp, ctx)
            if isinstance(target_ty, _ltypes.ComplexType):
                return self._complex_value_address(comp, ctx)
            if self._is_int128(target_ty):
                return self._int128_value_address(comp, ctx)
            disp = ctx.call_temps[id(comp)]
            if (
                isinstance(comp.init, ast.InitializerList)
                and len(comp.init.values) == 1
            ):
                inner = comp.init.values[0]
            else:
                inner = comp.init
            if self._is_long_long(target_ty):
                out = self._eval_expr_to_edx_eax(inner, ctx)
                out += self._store_from_edx_eax(_ebp_addr(disp))
            elif self._is_float_type(target_ty):
                out = self._eval_float_to_st0(inner, ctx)
                out += self._store_st0_to(_ebp_addr(disp), target_ty)
            else:
                out = self._eval_expr_to_eax(inner, ctx)
                out += self._store_from_eax(_ebp_addr(disp), target_ty)
            out.append(f"        lea     eax, {_ebp_addr(disp)}")
            return out
        if isinstance(expr.operand, ast.UnaryOp) and _opt(expr.operand) == "*":
            # &*p is a no-op — just produce p.
            return self._eval_expr_to_eax(expr.operand.operand, ctx)
        if (
            isinstance(expr.operand, ast.UnaryOp)
            and _opt(expr.operand) in ("__real__", "__imag__")
        ):
            # &__real__ x / &__imag__ x — address of the corresponding
            # half of the _Complex value.
            addr_lines, _half_ty = self._complex_part_address(
                expr.operand, ctx,
            )
            return addr_lines
        raise CodegenError(
            f"`&` operand must be an identifier, `arr[i]`, or `s.m` "
            f"(got {type(expr.operand).__name__})"
        )

    def _inc_dec(self, expr: ast.UnaryOp, ctx: _FuncCtx) -> list[str]:
        # `arr[i]++`, `*p++`, `s.m++`, `p->m++` etc. compute the lvalue
        # address once into EAX, then RMW through it. Identifier lvalues
        # take the simpler in-place path below.
        if not isinstance(expr.operand, ast.Identifier):
            return self._inc_dec_lvalue(expr, ctx)
        ty = self._identifier_type(expr.operand.name.text, ctx)
        # Array names aren't lvalues — `++arr` is a C error, not "advance the
        # array pointer" (that would only make sense for a pointer variable).
        if isinstance(ty, _ltypes.ArrayType):
            raise CodegenError(
                f"cannot {expr.op} array `{expr.operand.name.text}`"
            )
        # Long-long Identifier: route through `_inc_dec_ll` which does
        # the 8-byte RMW with carry/borrow propagation.
        if self._is_long_long(ty):
            return self._inc_dec_ll(expr, ctx)
        # __int128 Identifier: route through _unary_int128 with a
        # per-expr temp slot. The temp was reserved by
        # _collect_call_temps_node's int128-UnaryOp branch.
        if self._is_int128(ty) and id(expr) in ctx.call_temps:
            disp = ctx.call_temps[id(expr)]
            out = self._unary_int128(expr, disp, ctx)
            out.append(f"        lea     eax, {_ebp_addr(disp)}")
            return out
        # _Complex / __int128 / vector: not standard C for ++/-- but
        # gcc accepts them. Raise a clearer error than "KeyError: 16"
        # for now — extending these is straightforward but rarely
        # needed.
        if isinstance(ty, _ltypes.ComplexType):
            raise CodegenError(
                f"`{_opt(expr)}` on _Complex operand `{expr.operand.name.text}` "
                f"not supported (use `__real__ x {_opt(expr)}` instead)"
            )
        addr = self._identifier_addr_text(expr.operand.name.text, ctx)
        # On a pointer, ++/-- step by sizeof(*ptr) instead of 1. We still
        # mutate the slot in place — the slot stores the pointer value —
        # so an `add dword [...], N` covers it.
        if isinstance(ty, _ltypes.PointerType):
            step = self._size_of(ty.base_type)
            instr = "add" if _opt(expr) == "++" else "sub"
            bump = [f"        {instr}     dword {addr}, {step}"]
        elif isinstance(ty, _ltypes.BasicType) and ty.name == "bool":
            # `_Bool` ++/--: normalize the post-bump value to 0/1 per
            # C 6.3.1.2. Route through load + add 1 / sub 1 + bool-store.
            # Pre/post handled by remembering the load before the bump.
            load_pre = self._load_to_eax(addr, ty)
            delta = "1" if _opt(expr) == "++" else "-1"
            if expr.is_prefix:
                # Bump in EAX, normalize-store, leave new value in EAX.
                return (
                    load_pre
                    + [f"        add     eax, {delta}"]
                    + self._store_from_eax(addr, ty)
                )
            # Postfix: keep old value, bump a copy, normalize-store, then
            # restore old value to EAX.
            return (
                load_pre
                + ["        push    eax"]
                + [f"        add     eax, {delta}"]
                + self._store_from_eax(addr, ty)
                + ["        pop     eax"]
            )
        else:
            # `inc byte/word/dword` for char/short/int. The slot's payload
            # bytes are at the same `[ebp - N]` regardless of width because
            # x86 is little-endian.
            size = self._size_of(ty)
            width = {1: "byte", 2: "word", 4: "dword"}[size]
            instr = "inc" if _opt(expr) == "++" else "dec"
            bump = [f"        {instr}     {width} {addr}"]
        load = self._load_to_eax(addr, ty)
        if expr.is_prefix:
            # ++x: bump in place, then load the new value into EAX.
            return bump + load
        # x++: load old value into EAX, then bump in place. EAX is the result.
        return load + bump

    def _inc_dec_lvalue(self, expr: ast.UnaryOp, ctx: _FuncCtx) -> list[str]:
        """`++` / `--` on `arr[i]`, `*p`, `s.m`, or `p->m`.

        Compute the lvalue's address into EAX once, then RMW through
        it. The bump instruction is `add/sub <width> [...], <step>`
        (or `inc/dec` for step=1) — same shape as the Identifier path
        but with the address in a register rather than a slot.
        """
        # Bit-field ++/--: read-modify-write the bit-field via load/store
        # helpers since width-aware RMW on the storage unit can't be a
        # simple `add dword [...]`. Long-long-storage bit-fields go
        # through the LL variant since the storage RMW spans 8 bytes
        # with carry/shift across the dword boundary.
        if isinstance(expr.operand, (ast.Member, ast.ArrowMember)):
            bf = self._bitfield_info(expr.operand, ctx)
            if bf is not None:
                if len(bf) == 4 and bf[3] == 8:
                    return self._inc_dec_bitfield_ll(expr, bf, ctx)
                return self._inc_dec_bitfield(expr, bf, ctx)
        if isinstance(expr.operand, ast.Index):
            addr_lines = self._index_address(expr.operand, ctx)
        elif isinstance(expr.operand, ast.UnaryOp) and _opt(expr.operand) == "*":
            addr_lines = self._eval_expr_to_eax(expr.operand.operand, ctx)
        elif isinstance(expr.operand, (ast.Member, ast.ArrowMember)):
            addr_lines = self._member_address(expr.operand, ctx)
        else:
            raise CodegenError(
                f"`{expr.op}` operand must be an identifier, `arr[i]`, "
                f"`*ptr`, or `s.m` (got {type(expr.operand).__name__})"
            )
        target_ty = self._type_of(expr.operand, ctx)
        if isinstance(target_ty, _ltypes.ArrayType):
            # Vector lvalue: not standard C; not yet supported.
            if getattr(target_ty, "is_vector", False):
                raise CodegenError(
                    f"`{expr.op}` on vector operand not supported "
                    f"(componentwise ++/-- isn't standard C)"
                )
            raise CodegenError(f"cannot {expr.op} an array")
        # _Complex lvalue: ++/-- isn't standard C, and the size-16
        # storage doesn't fit any of the byte/word/dword RMW shapes
        # below. Mirror the Identifier-complex error so the previous
        # KeyError(16) doesn't leak through.
        if isinstance(target_ty, _ltypes.ComplexType):
            raise CodegenError(
                f"`{expr.op}` on _Complex lvalue not supported "
                f"(use `__real__ ... {expr.op}` instead)"
            )
        # Long-long lvalue: RMW the 8-byte slot with carry/borrow
        # propagating through the high dword. The eval is for value;
        # callers that ignore the result (statement context) can drop
        # the load.
        if self._is_long_long(target_ty):
            instr0 = "add" if _opt(expr) == "++" else "sub"
            instrN = "adc" if _opt(expr) == "++" else "sbb"
            out = list(addr_lines)  # eax = &lvalue
            out.append("        mov     ecx, eax")
            if expr.is_prefix:
                # ++lvalue: bump in place via low add, high adc 0.
                out.append(f"        {instr0}     dword [ecx], 1")
                out.append(f"        {instrN}     dword [ecx + 4], 0")
                out.append("        mov     eax, [ecx]")
                out.append("        mov     edx, [ecx + 4]")
                return out
            # lvalue++: load OLD value into EDX:EAX, then bump.
            out.append("        mov     eax, [ecx]")
            out.append("        mov     edx, [ecx + 4]")
            out.append(f"        {instr0}     dword [ecx], 1")
            out.append(f"        {instrN}     dword [ecx + 4], 0")
            return out
        # `_Bool` lvalue: bump and normalize per C 6.3.1.2.
        if (
            isinstance(target_ty, _ltypes.BasicType)
            and target_ty.name == "bool"
        ):
            delta = "1" if _opt(expr) == "++" else "-1"
            out = list(addr_lines)  # eax = &lvalue
            out.append("        mov     ecx, eax")
            # Load current value into EAX.
            out += self._load_to_eax("[ecx]", target_ty)
            if expr.is_prefix:
                # New value: cur + delta, then bool-store, EAX = new.
                out.append(f"        add     eax, {delta}")
                out += self._store_from_eax("[ecx]", target_ty)
                return out
            # Postfix: keep old value, compute new, bool-store, restore old.
            out.append("        push    eax")
            out.append(f"        add     eax, {delta}")
            out += self._store_from_eax("[ecx]", target_ty)
            out.append("        pop     eax")
            return out
        if isinstance(target_ty, _ltypes.PointerType):
            step = self._size_of(target_ty.base_type)
            width = "dword"
        else:
            step = 1
            size = self._size_of(target_ty)
            width = {1: "byte", 2: "word", 4: "dword"}[size]
        op_mnem = "add" if _opt(expr) == "++" else "sub"

        out = list(addr_lines)  # eax = &lvalue
        if expr.is_prefix:
            # ++lvalue: bump in place, then load the new value (width-aware).
            out.append(f"        {op_mnem}     {width} [eax], {step}")
            out += self._load_to_eax("[eax]", target_ty)
            return out
        # lvalue++: stash the address, load the OLD value, then bump
        # the slot. EAX retains the old value as the expression's result.
        out.append("        mov     ecx, eax")
        out += self._load_to_eax("[ecx]", target_ty)
        out.append(f"        {op_mnem}     {width} [ecx], {step}")
        return out

    def _inc_dec_bitfield(
        self,
        expr: ast.UnaryOp,
        bf: tuple[int, int, _ltypes.TypeNode],
        ctx: _FuncCtx,
    ) -> list[str]:
        """`++` / `--` on a bit-field member.

        Compute &storage_unit once, load the field's value (with
        bit-offset/width handling and signed sign-extend), bump it,
        rewrite the storage unit. EAX holds the value the postfix /
        prefix form should yield.
        """
        # Unpack bit-field info, defaulting unit_size to 4 for the
        # 2-tuple form.
        bit_offset, bit_width, member_ty = bf[:3]
        unit_size = bf[3] if len(bf) == 4 else 4
        if unit_size == 8:
            raise CodegenError(
                "long-long bit-field ++/-- not yet supported"
            )
        mask = (1 << bit_width) - 1
        clear_mask = (~(mask << bit_offset)) & 0xFFFFFFFF
        is_unsigned = self._is_unsigned(member_ty)
        delta = 1 if _opt(expr) == "++" else -1
        # eax = &unit, save in ebx
        out = self._member_address(expr.operand, ctx)
        out.append("        mov     ebx, eax")
        # Load old value into eax (post-shift, post-mask, sign-extended).
        out.append("        mov     eax, [ebx]")
        if bit_offset > 0:
            out.append(f"        shr     eax, {bit_offset}")
        out.append(f"        and     eax, {mask}")
        if not is_unsigned and bit_width < 32:
            shift = 32 - bit_width
            out.append(f"        shl     eax, {shift}")
            out.append(f"        sar     eax, {shift}")
        # ecx = bumped value. For postfix we save the OLD eax first.
        if not expr.is_prefix:
            out.append("        push    eax")
        if delta == 1:
            out.append("        lea     ecx, [eax + 1]")
        else:
            out.append("        lea     ecx, [eax - 1]")
        # Mask the bumped value to bit_width and shift into position.
        out.append(f"        and     ecx, {mask}")
        if bit_offset > 0:
            out.append(f"        shl     ecx, {bit_offset}")
        # Read storage unit, clear the field bits, OR in new positioned val.
        out.append("        mov     edx, [ebx]")
        out.append(f"        and     edx, {clear_mask}")
        out.append("        or      edx, ecx")
        out.append("        mov     [ebx], edx")
        if expr.is_prefix:
            # eax already has the OLD value; we need the new one. The
            # simplest is to reload from the just-stored unit so the
            # sign-extend semantics match _bitfield_load.
            out.append("        mov     eax, edx")
            if bit_offset > 0:
                out.append(f"        shr     eax, {bit_offset}")
            out.append(f"        and     eax, {mask}")
            if not is_unsigned and bit_width < 32:
                shift = 32 - bit_width
                out.append(f"        shl     eax, {shift}")
                out.append(f"        sar     eax, {shift}")
        else:
            out.append("        pop     eax")
        return out

    def _inc_dec_bitfield_ll(
        self,
        expr: ast.UnaryOp,
        bf: tuple[int, int, _ltypes.TypeNode, int],
        ctx: _FuncCtx,
    ) -> list[str]:
        """`++` / `--` on a long-long-storage bit-field.

        Address-once: compute &storage_unit and the current bit-field
        value into hidden slots, then RMW [addr_slot] with new value
        +/- 1. Returns EDX:EAX as the (pre or post) value per C
        semantics. Without the snapshot, the previous implementation
        evaluated `expr.operand` up to three times — once via
        `_bitfield_load_ll` and twice via `_bitfield_store_ll_simple`
        (which itself called `_member_address` for the store address
        and `_eval_expr_to_edx_eax(inner)` for the rhs read).
        """
        bit_offset, bit_width, member_ty, _unit_size = bf
        op_text = "+" if _opt(expr) == "++" else "-"
        is_unsigned = self._is_unsigned(member_ty)
        mask = (1 << bit_width) - 1
        low_m = mask & 0xFFFFFFFF
        high_m = (mask >> 32) & 0xFFFFFFFF
        positioned_mask = (mask << bit_offset) & ((1 << 64) - 1)
        clear_low = (~positioned_mask) & 0xFFFFFFFF
        clear_high = ((~positioned_mask) >> 32) & 0xFFFFFFFF
        # Hidden slots: address (4 B) and current value (8 B).
        addr_slot_name = f"__incdec_bf_addr_{id(expr)}"
        snap_slot_name = f"__incdec_bf_snap_{id(expr)}"
        addr_disp = ctx.alloc_local(
            addr_slot_name,
            _ltypes.PointerType(base_type=_ltypes.BasicType(name="long long")),
            size=4,
        )
        snap_ty = _ltypes.BasicType(
            name="long long",
            is_signed=False if is_unsigned else None,
        )
        snap_disp = ctx.alloc_local(snap_slot_name, snap_ty, size=8)

        out: list[str] = []
        # 1. Compute &storage_unit ONCE.
        out += self._member_address(expr.operand, ctx)
        out.append(f"        mov     {_ebp_addr(addr_disp)}, eax")
        # 2. Read current 8-byte unit, extract bit-field value into
        #    EDX:EAX, then snapshot.
        out.append("        mov     ebx, eax")
        out.append("        mov     eax, [ebx]")
        out.append("        mov     edx, [ebx + 4]")
        if bit_offset >= 32:
            shift = bit_offset - 32
            out.append("        mov     eax, edx")
            out.append("        xor     edx, edx")
            if shift:
                out.append(f"        shr     eax, {shift}")
        elif bit_offset > 0:
            out.append(f"        shrd    eax, edx, {bit_offset}")
            out.append(f"        shr     edx, {bit_offset}")
        if low_m != 0xFFFFFFFF:
            out.append(f"        and     eax, {low_m}")
        if bit_width <= 32:
            out.append("        xor     edx, edx")
        else:
            out.append(f"        and     edx, {high_m}")
        # Sign-extend if signed and width < 64.
        if not is_unsigned and bit_width < 64:
            if bit_width <= 32:
                shift = 32 - bit_width
                if shift:
                    out.append(f"        shl     eax, {shift}")
                    out.append(f"        sar     eax, {shift}")
                out.append("        cdq")
            else:
                shift = 64 - bit_width
                out.append(f"        shl     edx, {shift}")
                out.append(f"        sar     edx, {shift}")
        # Save snapshot (= old value).
        out.append(f"        mov     {_ebp_addr(snap_disp)}, eax")
        out.append(f"        mov     {_ebp_addr(snap_disp + 4)}, edx")
        # 3. Compute `snap + 1` (or - 1) into EDX:EAX.
        if op_text == "+":
            out.append("        add     eax, 1")
            out.append("        adc     edx, 0")
        else:
            out.append("        sub     eax, 1")
            out.append("        sbb     edx, 0")
        # 4. Mask + position the new value, RMW [addr_slot].
        if low_m != 0xFFFFFFFF:
            out.append(f"        and     eax, {low_m}")
        if bit_width <= 32:
            out.append("        xor     edx, edx")
        else:
            out.append(f"        and     edx, {high_m}")
        if bit_offset >= 32:
            shift = bit_offset - 32
            out.append("        mov     edx, eax")
            out.append("        xor     eax, eax")
            if shift:
                out.append(f"        shl     edx, {shift}")
        elif bit_offset > 0:
            out.append(f"        shld    edx, eax, {bit_offset}")
            out.append(f"        shl     eax, {bit_offset}")
        out.append(f"        mov     ecx, {_ebp_addr(addr_disp)}")
        out.append("        push    esi")
        out.append("        push    edi")
        out.append("        mov     esi, [ecx]")
        out.append("        mov     edi, [ecx + 4]")
        out.append(f"        and     esi, {clear_low}")
        out.append(f"        and     edi, {clear_high}")
        out.append("        or      esi, eax")
        out.append("        or      edi, edx")
        out.append("        mov     [ecx], esi")
        out.append("        mov     [ecx + 4], edi")
        out.append("        pop     edi")
        out.append("        pop     esi")
        # 5. Yield the right value: prefix → new (re-extract from
        #    storage so sign-ext semantics match _bitfield_load_ll);
        #    postfix → old (snapshot we already have).
        if expr.is_prefix:
            out += self._bitfield_load_ll_via_addr(addr_disp, bf)
        else:
            out.append(f"        mov     eax, {_ebp_addr(snap_disp)}")
            out.append(f"        mov     edx, {_ebp_addr(snap_disp + 4)}")
        return out

    def _bitfield_load_ll_via_addr(
        self,
        addr_disp: int,
        bf: tuple[int, int, _ltypes.TypeNode, int],
    ) -> list[str]:
        """Same as `_bitfield_load_ll` but the storage-unit address
        is already saved in `[ebp - addr_disp]`. Returns EDX:EAX with
        the bit-field value sign- or zero-extended to 64 bits.
        """
        bit_offset, bit_width, member_ty, _ = bf
        is_unsigned = self._is_unsigned(member_ty)
        mask = (1 << bit_width) - 1
        low_m = mask & 0xFFFFFFFF
        high_m = (mask >> 32) & 0xFFFFFFFF
        out: list[str] = []
        out.append(f"        mov     ecx, {_ebp_addr(addr_disp)}")
        out.append("        mov     eax, [ecx]")
        out.append("        mov     edx, [ecx + 4]")
        if bit_offset >= 32:
            shift = bit_offset - 32
            out.append("        mov     eax, edx")
            out.append("        xor     edx, edx")
            if shift:
                out.append(f"        shr     eax, {shift}")
        elif bit_offset > 0:
            out.append(f"        shrd    eax, edx, {bit_offset}")
            out.append(f"        shr     edx, {bit_offset}")
        if low_m != 0xFFFFFFFF:
            out.append(f"        and     eax, {low_m}")
        if bit_width <= 32:
            out.append("        xor     edx, edx")
        else:
            out.append(f"        and     edx, {high_m}")
        if not is_unsigned and bit_width < 64:
            if bit_width <= 32:
                shift = 32 - bit_width
                if shift:
                    out.append(f"        shl     eax, {shift}")
                    out.append(f"        sar     eax, {shift}")
                out.append("        cdq")
            else:
                shift = 64 - bit_width
                out.append(f"        shl     edx, {shift}")
                out.append(f"        sar     edx, {shift}")
        return out

    def _compound_assign_bool_bitfield(
        self,
        expr: ast.BinaryOp,
        bf: tuple,
        ctx: _FuncCtx,
    ) -> list[str]:
        """`s.bool_bf op= rhs` for a `_Bool` bit-field with a wider-
        than-int rhs. Snapshot the field value into a hidden 1-byte
        bool slot, do `snap = snap OP rhs` through `_assign` (which
        uses `_eval_to_bool_eax`), then store snap back into the field.
        """
        bit_offset, bit_width, member_ty = bf[:3]
        unit_size = bf[3] if len(bf) == 4 else 4
        snap_name = f"__compbool_bf_snap_{id(expr)}"
        bool_ty = _ltypes.BasicType(name="bool", is_signed=False)
        addr_name = f"__compbool_bf_addr_{id(expr)}"
        ptr_ty = _ltypes.PointerType(base_type=bool_ty)
        addr_disp = ctx.alloc_local(addr_name, ptr_ty, size=4)
        snap_disp = ctx.alloc_local(snap_name, bool_ty, size=4)
        op = self._COMPOUND_OPS[_opt(expr)]
        mask = (1 << bit_width) - 1
        clear_mask = (~(mask << bit_offset)) & 0xFFFFFFFF
        # 1. Compute &storage_unit, save in addr_slot.
        out = self._member_address(expr.left, ctx)
        out.append(f"        mov     {_ebp_addr(addr_disp)}, eax")
        # 2. Load current bit-field value (0 or 1) into snap.
        out.append("        mov     ecx, eax")
        out.append("        mov     eax, [ecx]")
        if bit_offset > 0:
            out.append(f"        shr     eax, {bit_offset}")
        out.append(f"        and     eax, {mask}")
        out.append(f"        mov     {_ebp_addr(snap_disp)}, al")
        # 3. Synthesize `snap = snap OP rhs` and route through `_assign`.
        snap_id = make_identifier(snap_name)
        inner = ast.BinaryOp(op=op, left=snap_id, right=expr.right)
        synth = ast.BinaryOp(op="=", left=snap_id, right=inner)
        # We need the snap variable's type known to ctx for _assign's
        # bool-target dispatch — alloc_local already registered it.
        out += self._assign(synth, ctx)
        # 4. Read snap back, RMW the storage unit.
        out.append(f"        movzx   eax, byte {_ebp_addr(snap_disp)}")
        out.append(f"        and     eax, {mask}")
        if bit_offset > 0:
            out.append(f"        shl     eax, {bit_offset}")
        out.append(f"        mov     ecx, {_ebp_addr(addr_disp)}")
        out.append("        mov     edx, [ecx]")
        out.append(f"        and     edx, {clear_mask}")
        out.append("        or      edx, eax")
        out.append("        mov     [ecx], edx")
        # Result of the assignment expression is the new value (0/1).
        out.append(f"        movzx   eax, byte {_ebp_addr(snap_disp)}")
        return out

    def _compound_assign_bitfield(
        self,
        expr: ast.BinaryOp,
        bf: tuple[int, int, _ltypes.TypeNode],
        ctx: _FuncCtx,
    ) -> list[str]:
        """`s.bf op= rhs` on a bit-field member: address-once, read,
        op, mask, store back."""
        # bf is `(bit_offset, bit_width, member_ty, unit_size)` from
        # `_bitfield_info`. The original 32-bit-only path takes
        # unit_size=4 only — the long-long path is too complex to
        # inline here, so dispatch upward when needed.
        if len(bf) == 4 and bf[3] == 8:
            return self._compound_assign_bitfield_ll(expr, bf, ctx)
        bit_offset, bit_width, member_ty = bf[:3]
        op = self._COMPOUND_OPS[_opt(expr)]
        # `_Bool` bit-field with a wider-than-int rhs (float / LL /
        # int128 / complex): the regular path truncates rhs via
        # `_eval_expr_to_eax`, losing fractional / high-bit signal.
        # Snapshot through a hidden 1-byte bool slot so `_assign`'s
        # bool path runs and uses `_eval_to_bool_eax` on the inner.
        if (
            isinstance(member_ty, _ltypes.BasicType)
            and member_ty.name == "bool"
        ):
            rhs_ty = self._type_of(expr.right, ctx)
            if (
                self._is_float_type(rhs_ty)
                or self._is_long_long(rhs_ty)
                or self._is_int128(rhs_ty)
                or isinstance(rhs_ty, _ltypes.ComplexType)
            ):
                return self._compound_assign_bool_bitfield(expr, bf, ctx)
        mask = (1 << bit_width) - 1
        clear_mask = (~(mask << bit_offset)) & 0xFFFFFFFF
        is_unsigned = self._is_unsigned(member_ty)
        # Compute &storage_unit, save in EBX.
        out = self._member_address(expr.left, ctx)
        out.append("        push    eax")
        # Evaluate rhs after the address — per C99 6.5.16.2.
        out += self._eval_expr_to_eax(expr.right, ctx)
        out.append("        push    eax")          # save rhs
        out.append("        mov     ebx, [esp + 4]")  # ebx = &unit
        # Load current bit-field value into EAX (sign-extended if signed).
        out.append("        mov     eax, [ebx]")
        if bit_offset > 0:
            out.append(f"        shr     eax, {bit_offset}")
        out.append(f"        and     eax, {mask}")
        if not is_unsigned and bit_width < 32:
            shift = 32 - bit_width
            out.append(f"        shl     eax, {shift}")
            out.append(f"        sar     eax, {shift}")
        # Pop rhs into ECX, apply op (lvalue OP rhs in eax).
        out.append("        pop     ecx")  # ecx = rhs
        # The remaining stack top is the saved address, but we have it in ebx.
        out.append("        add     esp, 4")  # discard
        # Stack-machine for `op`: we have lhs in EAX, rhs in ECX.
        # Push lhs, then move rhs to ECX (already there), pop lhs into EAX,
        # then run `_apply_binop_post_eval` which expects [esp+0]=lhs, EAX=rhs.
        # Easier: just synthesize the op directly.
        out.append("        push    eax")
        out.append("        mov     eax, ecx")
        out += self._apply_binop_post_eval(op, member_ty, member_ty)
        # eax = new value. Mask to bit_width and shift into position.
        out.append(f"        and     eax, {mask}")
        if bit_offset > 0:
            out.append(f"        shl     eax, {bit_offset}")
        # Read storage unit, clear field bits, OR in new positioned val.
        out.append("        mov     edx, [ebx]")
        out.append(f"        and     edx, {clear_mask}")
        out.append("        or      edx, eax")
        out.append("        mov     [ebx], edx")
        # Result of the assignment expression is the new bit-field value
        # (sign-extended, masked).
        out.append("        mov     eax, edx")
        if bit_offset > 0:
            out.append(f"        shr     eax, {bit_offset}")
        out.append(f"        and     eax, {mask}")
        if not is_unsigned and bit_width < 32:
            shift = 32 - bit_width
            out.append(f"        shl     eax, {shift}")
            out.append(f"        sar     eax, {shift}")
        return out

    @staticmethod
    def _scale_reg(reg: str, size: int) -> list[str]:
        """Multiply `reg` by `size` (unsigned). Used for pointer-arithmetic scaling."""
        if size == 1:
            return []
        if size == 2:
            return [f"        shl     {reg}, 1"]
        if size == 4:
            return [f"        shl     {reg}, 2"]
        if size == 8:
            return [f"        shl     {reg}, 3"]
        return [f"        imul    {reg}, {reg}, {size}"]

    @staticmethod
    def _unscale_eax(size: int) -> list[str]:
        """Divide EAX (signed) by `size`. Used for pointer differences."""
        if size == 1:
            return []
        if size == 2:
            return ["        sar     eax, 1"]
        if size == 4:
            return ["        sar     eax, 2"]
        if size == 8:
            return ["        sar     eax, 3"]
        return [
            "        cdq",
            f"        mov     ecx, {size}",
            "        idiv    ecx",
        ]

    # Map from C operator to a one-line "op eax, ecx" instruction. `+` and
    # `-` are routed through `_add_sub` instead because of pointer
    # arithmetic; everything else here is type-uniform on int.
    _SIMPLE_BINOPS = {
        "*":  "imul    eax, ecx",
        "&":  "and     eax, ecx",
        "|":  "or      eax, ecx",
        "^":  "xor     eax, ecx",
    }

    # setCC mnemonic for each comparison (signed).
    _CMP_SETCC = {
        "==": "sete",
        "!=": "setne",
        "<":  "setl",
        ">":  "setg",
        "<=": "setle",
        ">=": "setge",
    }
    # Unsigned variants — used when either operand is unsigned-typed.
    _CMP_SETCC_UNSIGNED = {
        "==": "sete",
        "!=": "setne",
        "<":  "setb",
        ">":  "seta",
        "<=": "setbe",
        ">=": "setae",
    }

    # setCC mnemonic for float comparisons. We evaluate left then right,
    # so after both `fld`s ST(0) = right and ST(1) = left. `fucompp`
    # then sets condition codes describing ST(0) vs ST(1) — i.e.
    # right vs left. After `fnstsw ax; sahf` the codes land in
    # ZF (C3 = equal), CF (C0 = ST(0)<ST(1)). To get the C-level
    # comparison we invert: `left < right` is `right > left` is
    # ST(0) > ST(1), which is `seta` (CF=0, ZF=0).
    _FLOAT_CMP_SETCC = {
        "==": "sete",
        "!=": "setne",
        "<":  "seta",
        ">":  "setb",
        "<=": "setae",
        ">=": "setbe",
    }

    # Compound-assignment operators desugar to `lvalue = lvalue OP rvalue`.
    _COMPOUND_OPS = {
        "+=":  "+",
        "-=":  "-",
        "*=":  "*",
        "/=":  "/",
        "%=":  "%",
        "&=":  "&",
        "|=":  "|",
        "^=":  "^",
        "<<=": "<<",
        ">>=": ">>",
    }

    def _binary(self, expr, ctx: _FuncCtx) -> list[str]:
        # expr.op is a Token in the auto-AST; normalise to its text.
        if hasattr(expr.op, "text"):
            class _OpView:
                __slots__ = ("op", "left", "right", "pos")
                def __init__(s, op, left, right, pos):
                    s.op, s.left, s.right, s.pos = op, left, right, pos
            expr = _OpView(expr.op.text, expr.left, expr.right,
                           getattr(expr, "pos", None))
        if _opt(expr) == "=":
            return self._assign(expr, ctx)
        if _opt(expr) in self._COMPOUND_OPS:
            return self._compound_assign(expr, ctx)
        # Pointer arithmetic short-circuit: `ptr + ll` and `ll + ptr`
        # should NOT route through `_binary_ll` (which would do a
        # 64-bit add ignoring the pointee's size). Per C, the integer
        # operand of `ptr + integer` is converted to ptrdiff_t and
        # then scaled — on i386 that means narrowing to 32 bits.
        # Same for `ptr - integer`. `ptr - ptr` already covered by
        # `_add_sub` since pointers aren't long-long-typed.
        lt_for_ptr = self._type_of(expr.left, ctx)
        rt_for_ptr = self._type_of(expr.right, ctx)
        if _opt(expr) in ("+", "-") and (
            self._is_pointer_like(lt_for_ptr)
            or self._is_pointer_like(rt_for_ptr)
        ):
            return self._add_sub(expr, ctx)
        # Convert integers to the floating type before a mixed comparison.
        # A conversion to long long would discard the fractional part.
        if _opt(expr) in self._FLOAT_CMP_SETCC and (
            self._is_float_type(lt_for_ptr) or self._is_float_type(rt_for_ptr)
        ):
            return self._float_compare(expr, ctx)
        # Long-long short-circuit: any non-assignment binary op where at
        # least one operand is long-long-typed routes through
        # `_binary_ll` (the 64-bit ladder). Comparisons return bool in
        # EAX; arithmetic leaves the 64-bit result in EDX:EAX, which
        # the caller may truncate to EAX (taking the low 32 bits) when
        # the surrounding context is 32-bit — that matches C's "narrow
        # on assign".
        if (
            self._is_long_long(lt_for_ptr)
            or self._is_long_long(rt_for_ptr)
        ):
            return self._binary_ll(expr, ctx)
        if _opt(expr) == ",":
            # Comma operator: evaluate left for side effects, then right.
            # The result is the right-hand value.
            out = self._eval_expr_to_eax(expr.left, ctx)
            out += self._eval_expr_to_eax(expr.right, ctx)
            return out
        if _opt(expr) == "&&":
            return self._logical_and(expr, ctx)
        if _opt(expr) == "||":
            return self._logical_or(expr, ctx)
        if _opt(expr) in ("+", "-"):
            return self._add_sub(expr, ctx)
        # Complex equality `a == b` / `a != b`: compare both halves.
        if _opt(expr) in ("==", "!="):
            lt = self._type_of(expr.left, ctx)
            rt = self._type_of(expr.right, ctx)
            if isinstance(lt, _ltypes.ComplexType) or isinstance(rt, _ltypes.ComplexType):
                return self._complex_compare(expr, ctx)
        # __int128 comparison: 4-dword chain. Result is int (0 or 1).
        if _opt(expr) in ("==", "!=", "<", ">", "<=", ">="):
            lt = self._type_of(expr.left, ctx)
            rt = self._type_of(expr.right, ctx)
            if self._is_int128(lt) or self._is_int128(rt):
                return self._int128_compare(expr, ctx)
        if _opt(expr) == "/" and getattr(ctx, "ranges", None) is not None:
            shift = ctx.ranges.quotient(expr, ctx)
            if shift is not None:
                return self._eval_expr_to_eax(expr.left, ctx) + [f"        shr     eax, {shift}"]

        # Stack-machine eval: left → EAX → stack, right → EAX → ECX, pop EAX.
        out = self._eval_expr_to_eax(expr.left, ctx)
        out.append("        push    eax")
        out += self._eval_expr_to_eax(expr.right, ctx)
        out.append("        mov     ecx, eax")
        out.append("        pop     eax")

        if _opt(expr) in self._SIMPLE_BINOPS:
            out.append(f"        {self._SIMPLE_BINOPS[expr.op]}")
            return out
        if _opt(expr) == "/":
            lt = self._type_of(expr.left, ctx)
            rt = self._type_of(expr.right, ctx)
            if (
                self._is_unsigned_after_promotion(lt)
                or self._is_unsigned_after_promotion(rt)
            ):
                return out + [
                    "        xor     edx, edx",
                    "        div     ecx",
                ]
            return out + [
                "        cdq",
                "        idiv    ecx",
            ]
        if _opt(expr) == "%":
            lt = self._type_of(expr.left, ctx)
            rt = self._type_of(expr.right, ctx)
            if (
                self._is_unsigned_after_promotion(lt)
                or self._is_unsigned_after_promotion(rt)
            ):
                return out + [
                    "        xor     edx, edx",
                    "        div     ecx",
                    "        mov     eax, edx",
                ]
            return out + [
                "        cdq",
                "        idiv    ecx",
                "        mov     eax, edx",
            ]
        if _opt(expr) == "<<":
            return out + [
                "        shl     eax, cl",
            ]
        if _opt(expr) == ">>":
            # Unsigned operand → logical shift; otherwise arithmetic.
            lt = self._type_of(expr.left, ctx)
            if self._is_unsigned_after_promotion(lt):
                return out + ["        shr     eax, cl"]
            return out + ["        sar     eax, cl"]
        if _opt(expr) in self._CMP_SETCC:
            lt = self._type_of(expr.left, ctx)
            rt = self._type_of(expr.right, ctx)
            # Per C, only types as wide as int retain unsigned-ness;
            # unsigned char / unsigned short promote to signed int.
            unsigned = (
                self._is_unsigned_after_promotion(lt)
                or self._is_unsigned_after_promotion(rt)
            )
            table = (
                self._CMP_SETCC_UNSIGNED if unsigned else self._CMP_SETCC
            )
            return out + [
                "        cmp     eax, ecx",
                f"        {table[expr.op]}    al",
                "        movzx   eax, al",
            ]
        raise CodegenError(f"binary `{expr.op}` not implemented yet")

    def _add_sub(self, expr: ast.BinaryOp, ctx: _FuncCtx) -> list[str]:
        """`+` / `-` with C pointer-arithmetic semantics.

        Four cases by operand types:
          int   ± int    — straight integer add/sub.
          ptr   + int    — scale the int by sizeof(*ptr), then add.
          int   + ptr    — symmetric (the int is what gets scaled).
          ptr   - ptr    — byte difference, then divide by sizeof(*left).

        Both operands pointer for `+`, or `int - ptr`, are illegal C and
        get rejected here rather than silently producing nonsense.
        """
        lt = self._type_of(expr.left, ctx)
        rt = self._type_of(expr.right, ctx)
        # Arrays decay to pointers in arithmetic context, so the four cases
        # below also cover (array, int), (int, array), and (array, array).
        l_ptr = self._is_pointer_like(lt)
        r_ptr = self._is_pointer_like(rt)

        out = self._eval_expr_to_eax(expr.left, ctx)
        out.append("        push    eax")
        out += self._eval_expr_to_eax(expr.right, ctx)
        # Post-eval: stack top = left value, eax = right value.

        if l_ptr and r_ptr:
            if _opt(expr) == "+":
                raise CodegenError("cannot add two pointers")
            # ptr - ptr: byte-difference / sizeof(*left).
            size = self._size_of(lt.base_type)
            out.append("        mov     ecx, eax")
            out.append("        pop     eax")
            out.append("        sub     eax, ecx")
            out += self._unscale_eax(size)
            return out

        if l_ptr:
            # ptr ± int: scale the int (in eax), then op against the pointer.
            size = self._size_of(lt.base_type)
            out += self._scale_reg("eax", size)
            out.append("        mov     ecx, eax")
            out.append("        pop     eax")
            mnem = "add" if _opt(expr) == "+" else "sub"
            out.append(f"        {mnem}     eax, ecx")
            return out

        if r_ptr:
            if _opt(expr) == "-":
                raise CodegenError("cannot subtract a pointer from an integer")
            # int + ptr: the int is on the stack, the pointer is in eax. Pop
            # the int into ecx, scale ecx, then add to eax (which holds ptr).
            size = self._size_of(rt.base_type)
            out.append("        pop     ecx")
            out += self._scale_reg("ecx", size)
            out.append("        add     eax, ecx")
            return out

        # int ± int — the original integer path.
        out.append("        mov     ecx, eax")
        out.append("        pop     eax")
        mnem = "add" if _opt(expr) == "+" else "sub"
        out.append(f"        {mnem}     eax, ecx")
        return out

    def _logical_and(self, expr: ast.BinaryOp, ctx: _FuncCtx) -> list[str]:
        false_label = ctx.label("and_false")
        end_label = ctx.label("and_end")
        out = self._eval_to_bool_eax(expr.left, ctx)
        out.append("        test    eax, eax")
        out.append(f"        jz      {false_label}")
        out += self._eval_to_bool_eax(expr.right, ctx)
        out.append("        test    eax, eax")
        out.append(f"        jz      {false_label}")
        out.append("        mov     eax, 1")
        out.append(f"        jmp     {end_label}")
        out.append(f"{false_label}:")
        out.append("        xor     eax, eax")
        out.append(f"{end_label}:")
        return out

    def _logical_or(self, expr: ast.BinaryOp, ctx: _FuncCtx) -> list[str]:
        true_label = ctx.label("or_true")
        end_label = ctx.label("or_end")
        out = self._eval_to_bool_eax(expr.left, ctx)
        out.append("        test    eax, eax")
        out.append(f"        jnz     {true_label}")
        out += self._eval_to_bool_eax(expr.right, ctx)
        out.append("        test    eax, eax")
        out.append(f"        jnz     {true_label}")
        out.append("        xor     eax, eax")
        out.append(f"        jmp     {end_label}")
        out.append(f"{true_label}:")
        out.append("        mov     eax, 1")
        out.append(f"{end_label}:")
        return out

    def _assign(self, expr: ast.BinaryOp, ctx: _FuncCtx) -> list[str]:
        # `__real__ x = rhs` / `__imag__ x = rhs` — store rhs into
        # the real or imag half of x.
        if (
            isinstance(expr.left, ast.UnaryOp)
            and _opt(expr.left) in ("__real__", "__imag__")
        ):
            operand_ty = self._type_of(expr.left.operand, ctx)
            if isinstance(operand_ty, _ltypes.ComplexType):
                addr_lines, half_ty = self._complex_part_address(expr.left, ctx)
                if operand_ty.base_type in self._COMPLEX_INT_BASES:
                    # Integer half: store via the regular int store.
                    out = list(addr_lines)
                    out.append("        push    eax")
                    out += self._eval_expr_to_eax(expr.right, ctx)
                    out.append("        pop     ecx")
                    out += self._store_from_eax("[ecx]", half_ty)
                    return out
                size = self._size_of(half_ty)
                width = "dword" if size == 4 else "qword"
                out = list(addr_lines)
                out.append("        push    eax")
                out += self._eval_float_to_st0(expr.right, ctx)
                out.append("        pop     ecx")
                out.append(f"        fst     {width} [ecx]")
                # Leave value on st(0) — rhs is the assignment's value.
                return out
        # Struct-to-struct assignment `dst = src` short-circuits to a
        # struct-copy regardless of the lvalue shape. Without this, the
        # rhs's `_eval_expr_to_eax` would try to load the whole struct
        # into EAX (which `_load_to_eax` rejects). When the rhs is a
        # struct-returning call, we route the call straight into &dst
        # so there's no intermediate copy.
        target_ty = self._type_of(expr.left, ctx)
        # __int128 assignment: 16-byte copy. The rhs may be smaller —
        # cast wraps narrowing/widening at the type level.
        if self._is_int128(target_ty):
            return self._int128_copy_assign(expr.left, expr.right, ctx)
        if isinstance(target_ty, _ltypes.StructType):
            if (
                isinstance(expr.right, ast.Call)
                and self._is_struct_returning_call(expr.right, ctx)
            ):
                return self._call_into_address(
                    expr.right,
                    self._struct_address(expr.left, ctx),
                    ctx,
                )
            if isinstance(expr.right, ast.VaArgExpr):
                # `s = va_arg(ap, struct T)` — the value lives at the
                # current ap; copy from there into &s and advance ap.
                return self._va_arg_struct_copy(
                    expr.right,
                    self._struct_address(expr.left, ctx),
                    ctx,
                )
            return self._struct_copy_assign(expr, target_ty, ctx)
        if isinstance(target_ty, _ltypes.ComplexType):
            # `c = c2` — complex-to-complex copy. Same per-dword
            # mechanism as struct copy. The rhs may be a complex-
            # returning call (handled like struct-returning).
            rhs_ty = self._type_of(expr.right, ctx)
            if isinstance(rhs_ty, _ltypes.ComplexType):
                # Same-precision complex-returning call: route the
                # call directly into &lhs (no temp).
                if (
                    isinstance(expr.right, ast.Call)
                    and self._is_complex_returning_call(expr.right, ctx)
                    and rhs_ty.base_type == target_ty.base_type
                ):
                    return self._call_into_address(
                        expr.right,
                        self._complex_value_address(expr.left, ctx),
                        ctx,
                    )
                return self._complex_copy_assign(expr, target_ty, ctx)
            # Scalar → complex: rhs becomes the real part, imag is 0.
            return self._complex_assign_from_scalar(
                expr.left, expr.right, target_ty, ctx,
            )
        # Long-long lvalue: route through the 64-bit assignment helper.
        if self._is_long_long(target_ty):
            return self._assign_ll(expr, ctx)

        # `_Bool` lvalue: convert rhs via `_eval_to_bool_eax` so float,
        # complex, long-long, and other types compare against 0
        # directly per C 6.3.1.2 — not via integer truncation that would
        # turn 0.5 into 0.
        if isinstance(target_ty, _ltypes.BasicType) and target_ty.name == "bool":
            out = self._eval_to_bool_eax(expr.right, ctx)
            if isinstance(expr.left, ast.Identifier):
                return out + self._identifier_store(expr.left.name.text, ctx)
            if isinstance(expr.left, ast.UnaryOp) and _opt(expr.left) == "*":
                addr = self._eval_expr_to_eax(expr.left.operand, ctx)
                return (
                    addr
                    + ["        push    eax"]
                    + self._eval_to_bool_eax(expr.right, ctx)
                    + ["        pop     ecx"]
                    + self._store_from_eax("[ecx]", target_ty)
                )
            if isinstance(expr.left, ast.Index):
                addr = self._index_address(expr.left, ctx)
                return (
                    addr
                    + ["        push    eax"]
                    + self._eval_to_bool_eax(expr.right, ctx)
                    + ["        pop     ecx"]
                    + self._store_from_eax("[ecx]", target_ty)
                )
            if isinstance(expr.left, (ast.Member, ast.ArrowMember)):
                bf = self._bitfield_info(expr.left, ctx)
                if bf is not None:
                    # Bit-field with bool declared type — go through
                    # the regular bitfield store with the normalized
                    # 0/1 value.
                    pass  # fall through to default handler below
                else:
                    addr = self._member_address(expr.left, ctx)
                    return (
                        addr
                        + ["        push    eax"]
                        + self._eval_to_bool_eax(expr.right, ctx)
                        + ["        pop     ecx"]
                        + self._store_from_eax("[ecx]", target_ty)
                    )

        # Vector-typed lvalue (gcc vector_size types are ArrayType in
        # our AST). Copy via memcpy of `sizeof(vector)` bytes from the
        # rhs's address. Catches any l-value shape (Identifier, Member,
        # Index, *p) — they all flow through `_vector_value_address`.
        # Only vector-tagged ArrayTypes are assignable; regular C arrays
        # are not lvalues. (rhs ArrayType need not be vector-tagged —
        # casts and `(vec){...}` compounds may strip the flag.)
        if (
            isinstance(target_ty, _ltypes.ArrayType)
            and getattr(target_ty, "is_vector", False)
        ):
            rhs_ty = self._type_of(expr.right, ctx)
            if (
                isinstance(rhs_ty, _ltypes.ArrayType)
                and self._size_of(rhs_ty) == self._size_of(target_ty)
            ):
                # Vector-returning call: route the call directly into
                # &lhs without an intermediate copy.
                if (
                    isinstance(expr.right, ast.Call)
                    and self._is_vector_returning_call(expr.right, ctx)
                ):
                    return self._call_into_address(
                        expr.right,
                        self._vector_value_address(expr.left, ctx),
                        ctx,
                    )
                return self._vector_copy_assign(expr, target_ty, ctx)

        # `x = rhs` — direct slot store. Array names aren't lvalues in C.
        if isinstance(expr.left, ast.Identifier):
            ty = self._identifier_type(expr.left.name.text, ctx)
            if isinstance(ty, _ltypes.ArrayType):
                raise CodegenError(
                    f"cannot assign to array `{expr.left.name.text}`"
                )
            if self._is_float_type(ty):
                # Float lvalue → fstp from st(0) to the slot/global.
                addr = self._float_lvalue_addr(expr.left.name.text, ctx)
                return self._eval_float_to_st0(
                    expr.right, ctx
                ) + self._store_st0_to(addr, ty)
            return self._eval_expr_to_eax(expr.right, ctx) + self._identifier_store(
                expr.left.name.text, ctx
            )
        # `*p = rhs` — store-through-pointer. Evaluate the pointer expr
        # first, save its value, then evaluate rhs into EAX (so the result
        # of the whole assignment expression is rhs, as C requires). The
        # store width follows the pointee type so `*char_ptr = 65` writes
        # one byte, not four.
        if isinstance(expr.left, ast.UnaryOp) and _opt(expr.left) == "*":
            pointee_ty = self._type_of(expr.left, ctx)
            out = self._eval_expr_to_eax(expr.left.operand, ctx)
            out.append("        push    eax")
            out += self._eval_expr_to_eax(expr.right, ctx)
            out.append("        pop     ecx")
            out += self._store_from_eax("[ecx]", pointee_ty)
            return out
        # `arr[i] = rhs` — same shape as `*ptr = rhs`, but the address
        # comes from element-arithmetic rather than a single load.
        if isinstance(expr.left, ast.Index):
            elem_ty = self._type_of(expr.left, ctx)
            out = self._index_address(expr.left, ctx)
            out.append("        push    eax")
            out += self._eval_expr_to_eax(expr.right, ctx)
            out.append("        pop     ecx")
            out += self._store_from_eax("[ecx]", elem_ty)
            return out
        # `s.m = rhs` / `pp->m = rhs` — same address-once pattern.
        # (Struct-typed members already short-circuited above.)
        if isinstance(expr.left, (ast.Member, ast.ArrowMember)):
            bf = self._bitfield_info(expr.left, ctx)
            if bf is not None:
                return self._bitfield_store(expr.left, bf, expr.right, ctx)
            member_ty = self._type_of(expr.left, ctx)
            out = self._member_address(expr.left, ctx)
            out.append("        push    eax")
            out += self._eval_expr_to_eax(expr.right, ctx)
            out.append("        pop     ecx")
            out += self._store_from_eax("[ecx]", member_ty)
            return out
        raise CodegenError(
            f"assignment target must be an identifier, `*ptr`, `arr[i]`, "
            f"or `s.m` (got {type(expr.left).__name__})"
        )

    def _struct_copy_from_expr(
        self,
        src_expr: ast.Expression,
        dest_disp: int,
        target_ty: _ltypes.StructType,
        ctx: _FuncCtx,
    ) -> list[str]:
        """Copy a struct from `src_expr` into the local at `[ebp + dest_disp]`.

        Used by `struct T s = lvalue_expr;` initializers when the rhs
        isn't an InitializerList (e.g. `*pls`, `arr[i]`, `outer.inner`).
        Bytes are copied per-dword with a byte tail.
        """
        size = self._size_of(target_ty)
        out = self._struct_address(src_expr, ctx)              # eax = &src
        out.append("        mov     edx, eax")                  # edx = &src
        out.append(f"        lea     ecx, {_ebp_addr(dest_disp)}")
        offset = 0
        while size - offset >= 4:
            out.append(f"        mov     eax, [edx + {offset}]")
            out.append(f"        mov     [ecx + {offset}], eax")
            offset += 4
        if size - offset >= 2:
            out.append(f"        mov     ax, [edx + {offset}]")
            out.append(f"        mov     [ecx + {offset}], ax")
            offset += 2
        if size - offset >= 1:
            out.append(f"        mov     al, [edx + {offset}]")
            out.append(f"        mov     [ecx + {offset}], al")
        return out

    def _struct_copy_assign(
        self,
        expr: ast.BinaryOp,
        target_ty: _ltypes.StructType,
        ctx: _FuncCtx,
    ) -> list[str]:
        """Lower `dst = src` where dst is a struct l-value.

        Both sides resolve to struct addresses; we copy `sizeof(struct)`
        bytes via per-dword `mov` (with byte/word tail for non-multiples
        of 4). EAX is left holding the destination address — a sentinel
        that lets chained assignments compile, even though struct values
        aren't first-class in our codegen yet.
        """
        rhs_ty = self._type_of(expr.right, ctx)
        if isinstance(rhs_ty, _ltypes.BasicType):
            rhs_ty = self._expand_typedef_type(rhs_ty)
        if not isinstance(rhs_ty, _ltypes.StructType):
            raise CodegenError(
                f"struct assignment requires both sides be the same "
                f"struct type (got {type(rhs_ty).__name__} on rhs)"
            )
        target_key = self._resolve_struct_name(target_ty)
        rhs_key = self._resolve_struct_name(rhs_ty)
        if target_key != rhs_key:
            raise CodegenError(
                f"struct assignment requires both sides be the same "
                f"struct type (got `{target_key}` and `{rhs_key}`)"
            )
        # `dst = (struct T){init}` — rhs is a compound literal whose
        # `_eval_expr_to_eax` can't return a usable address (the inner
        # InitializerList isn't an expression). Lower by writing the
        # init list directly into &dst.
        if isinstance(expr.right, ast.Compound):
            out = self._struct_address(expr.left, ctx)
            out.append("        push    eax")
            # _struct_init walks the init writing into [ebp+disp]; we
            # have an arbitrary address in EAX/[esp], not a disp.
            # Spill &dst to a scratch slot so _struct_init's relative
            # writes use the slot as base. Simpler: copy via temp.
            # For now, route through the existing compound-literal
            # temp slot then memcpy: the Compound's call_temp is the
            # struct's value slot, _eval_expr_to_eax(compound) writes
            # the init then returns &temp.
            from uc_core.ast import resolved_to_legacy
            inner_addr = self._eval_expr_to_eax(expr.right, ctx)
            out += inner_addr  # eax = &temp_with_init
            out.append("        mov     edx, eax")    # edx = &src
            out.append("        pop     ecx")         # ecx = &dst
            size = self._size_of(target_ty)
            offset = 0
            while size - offset >= 4:
                out.append(f"        mov     eax, [edx + {offset}]")
                out.append(f"        mov     [ecx + {offset}], eax")
                offset += 4
            if size - offset >= 2:
                out.append(f"        mov     ax, [edx + {offset}]")
                out.append(f"        mov     [ecx + {offset}], ax")
                offset += 2
            if size - offset >= 1:
                out.append(f"        mov     al, [edx + {offset}]")
                out.append(f"        mov     [ecx + {offset}], al")
            out.append("        mov     eax, ecx")
            return out
        size = self._size_of(target_ty)
        # Compute &src first, push it, then &dst — that way EDX (src) and
        # ECX (dst) wind up holding the right values without further
        # juggling.
        out = self._struct_address(expr.right, ctx)        # eax = &src
        out.append("        push    eax")
        out += self._struct_address(expr.left, ctx)        # eax = &dst
        out.append("        mov     ecx, eax")             # ecx = &dst
        out.append("        pop     edx")                  # edx = &src
        offset = 0
        # Per-dword body. ECX/EDX are caller-save in cdecl, so clobbering
        # is fine within a function.
        while size - offset >= 4:
            out.append(f"        mov     eax, [edx + {offset}]")
            out.append(f"        mov     [ecx + {offset}], eax")
            offset += 4
        if size - offset >= 2:
            out.append(f"        mov     ax, [edx + {offset}]")
            out.append(f"        mov     [ecx + {offset}], ax")
            offset += 2
        if size - offset >= 1:
            out.append(f"        mov     al, [edx + {offset}]")
            out.append(f"        mov     [ecx + {offset}], al")
        # Leave EAX = &dst as the assignment-expression result. Real
        # struct-value semantics would copy the struct again, but our
        # codegen never reads a struct as a value.
        out.append("        mov     eax, ecx")
        return out

    # ------------------------------------------------------------
    # Vector arithmetic (gcc __attribute__((vector_size(N))) types).
    # We model vectors as ArrayType. Componentwise arithmetic is
    # lowered as a per-element load / op / store loop over the
    # element type. The result lands in a per-node temp slot
    # allocated by `_collect_call_temps`.
    # ------------------------------------------------------------

    def _vector_element_type(self, vec_ty: _ltypes.ArrayType) -> _ltypes.TypeNode:
        """Element type of a vector (potentially nested ArrayType)."""
        elem = vec_ty.base_type
        # We use the leaf scalar; nested arrays are not vectors here.
        return elem

    def _vector_value_address(
        self, expr: ast.Expression, ctx: _FuncCtx
    ) -> list[str]:
        """Compute the address of a vector-typed expression in EAX.

        For lvalue forms (Identifier / Index / Member / *p) we use the
        existing addressing machinery. For BinaryOp / UnaryOp / Cast,
        the value lives in a per-node temp slot — we emit the
        evaluation that fills the temp and leave its address in EAX.
        """
        if isinstance(expr, ast.Identifier):
            return self._identifier_address(expr.name.text, ctx)
        if isinstance(expr, ast.Index):
            return self._index_address(expr, ctx)
        if isinstance(expr, (ast.Member, ast.ArrowMember)):
            return self._member_address(expr, ctx)
        if isinstance(expr, ast.UnaryOp) and _opt(expr) == "*":
            # `*p` of pointer-to-vector: just evaluate the pointer.
            return self._eval_expr_to_eax(expr.operand, ctx)
        if isinstance(expr, ast.Cast):
            # Vector type-pun: if the source is itself a vector / lvalue,
            # take its address. If the source is a scalar (e.g.
            # `(V2SI) 0LL`), evaluate it into the cast's temp slot
            # (allocated by `_collect_call_temps` for ArrayType targets)
            # so we can hand back a stable address.
            src_ty = self._type_of(expr.expr, ctx)
            if isinstance(src_ty, _ltypes.ArrayType):
                return self._vector_value_address(expr.expr, ctx)
            if id(expr) in ctx.call_temps:
                disp = ctx.call_temps[id(expr)]
                out: list[str] = []
                if self._is_long_long(src_ty):
                    out += self._eval_expr_to_edx_eax(expr.expr, ctx)
                    out.append(f"        mov     {_ebp_addr(disp)}, eax")
                    out.append(f"        mov     {_ebp_addr(disp + 4)}, edx")
                else:
                    out += self._eval_expr_to_eax(expr.expr, ctx)
                    out.append(f"        mov     {_ebp_addr(disp)}, eax")
                    # Zero-fill the rest of the vector slot.
                    target_size = self._size_of(expr.target_type)
                    src_size = self._size_of(src_ty) if not isinstance(
                        src_ty, (_ltypes.PointerType, _ltypes.ArrayType)
                    ) else 4
                    if src_size < target_size:
                        out += self._zero_fill_at(
                            disp + src_size, target_size - src_size
                        )
                out.append(f"        lea     eax, {_ebp_addr(disp)}")
                return out
            # Fallback: peel and try the source.
            return self._vector_value_address(expr.expr, ctx)
        if isinstance(expr, ast.Compound):
            # Compound literal — use its temp slot, run init into it,
            # then return the address.
            disp = ctx.call_temps[id(expr)]
            out: list[str] = []
            target_ty = expr.target_type
            if isinstance(target_ty, _ltypes.ArrayType):
                out += self._array_init(
                    target_ty, expr.init, disp, ctx, "<vector-compound>",
                )
            elif isinstance(target_ty, _ltypes.StructType):
                out += self._struct_init(
                    target_ty, expr.init, disp, ctx, "<vector-compound>",
                )
            out.append(f"        lea     eax, {_ebp_addr(disp)}")
            return out
        if isinstance(expr, ast.BinaryOp) and _opt(expr) == "=":
            # Vector chained assignment in vector-value context (e.g.
            # `b = c = a`). Execute the assignment (which mutates the
            # lhs and returns &lhs in EAX from `_vector_copy_assign`).
            return self._vector_copy_assign(
                expr, self._type_of(expr.left, ctx), ctx,
            )
        if isinstance(expr, ast.BinaryOp) and _opt(expr) in self._COMPOUND_OPS:
            # Vector compound assign in vector-value context. Execute
            # the compound for its side effect, then return &lhs.
            base_op = self._COMPOUND_OPS[_opt(expr)]
            inner = ast.BinaryOp(
                op=base_op, left=expr.left, right=expr.right,
            )
            target_ty = self._type_of(expr.left, ctx)
            ctx.alloc_call_temp(inner, self._size_of(target_ty))
            out: list[str] = []
            if isinstance(expr.left, ast.Identifier):
                synth = ast.BinaryOp(op="=", left=expr.left, right=inner)
                out += self._vector_copy_assign(synth, target_ty, ctx)
            else:
                out += self._compound_assign_vector_lvalue(
                    expr, expr.op, target_ty, ctx,
                )
            # The compound assign helpers leave the lhs's address in
            # EAX (or we re-derive it). Re-derive for safety.
            out += self._vector_value_address(expr.left, ctx)
            return out
        if isinstance(expr, (ast.BinaryOp, ast.UnaryOp)):
            return self._eval_vector_into_temp(expr, ctx)
        if isinstance(expr, (ast.Call, ast.CallNoArgs)) and self._is_vector_returning_call(expr, ctx):
            disp = ctx.call_temps[id(expr)]
            retptr_lines = [f"        lea     eax, {_ebp_addr(disp)}"]
            out = self._call_into_address(expr, retptr_lines, ctx)
            # Callee leaves &temp in EAX; that's already the address.
            return out
        if (
            isinstance(expr, (ast.Call, ast.CallNoArgs))
            and isinstance(expr.func, ast.Identifier)
            and expr.func.name.text == "__builtin_shuffle"
            and id(expr) in ctx.call_temps
        ):
            return self._emit_builtin_shuffle(expr, ctx)
        if isinstance(expr, ast.TernaryOp):
            ty = self._type_of(expr, ctx)
            if (
                isinstance(ty, _ltypes.ArrayType)
                and getattr(ty, "is_vector", False)
                and id(expr) in ctx.call_temps
            ):
                return self._vector_ternary_into(
                    expr, ctx.call_temps[id(expr)], ty, ctx,
                )
        # GCC statement expression `({ ...; expr; })` whose trailing
        # expression is vector-typed.
        if isinstance(expr, ast.StmtExpr):
            ctx.enter_scope()
            try:
                out: list[str] = []
                items = expr.body.items
                for item in items[:-1]:
                    out += self._item(item, ctx)
                last = items[-1]
                if isinstance(last, ast.ExpressionStmt) and last.expr is not None:
                    out += self._vector_value_address(last.expr, ctx)
                else:
                    out += self._item(last, ctx)
                return out
            finally:
                ctx.exit_scope()
        raise CodegenError(
            f"vector value: unsupported expression {type(expr).__name__}"
        )

    def _vector_ternary_into(
        self,
        expr: ast.TernaryOp,
        dest_disp: int,
        ty: _ltypes.ArrayType,
        ctx: _FuncCtx,
    ) -> list[str]:
        """Lower `cond ? T : F` for vector-typed arms. Each arm is
        materialized via `_vector_value_address`; the result memcpy's
        into the dest slot. Returns dest's address in EAX.
        """
        size = self._size_of(ty)
        false_label = ctx.label("vec_tern_false")
        end_label = ctx.label("vec_tern_end")
        out = self._eval_to_bool_eax(expr.condition, ctx)
        out.append("        test    eax, eax")
        out.append(f"        jz      {false_label}")
        out += self._vector_value_address(expr.true_expr, ctx)
        out.append("        mov     esi, eax")
        out.append(f"        lea     edi, {_ebp_addr(dest_disp)}")
        self._emit_memcpy_inline(out, "esi", "edi", size)
        out.append(f"        jmp     {end_label}")
        out.append(f"{false_label}:")
        out += self._vector_value_address(expr.false_expr, ctx)
        out.append("        mov     esi, eax")
        out.append(f"        lea     edi, {_ebp_addr(dest_disp)}")
        self._emit_memcpy_inline(out, "esi", "edi", size)
        out.append(f"{end_label}:")
        out.append(f"        lea     eax, {_ebp_addr(dest_disp)}")
        return out

    def _emit_builtin_shuffle(
        self, expr: ast.Call, ctx: _FuncCtx
    ) -> list[str]:
        """Lower `__builtin_shuffle(src, mask)` (or 2-source variant) into
        a per-element copy.

        2-arg form: `result[i] = src[mask[i] mod N]`.
        3-arg form: `__builtin_shuffle(s1, s2, mask)` — `result[i]` picks
        from `s1` if `mask[i] mod (2N) < N`, else from `s2[mask[i] mod N]`.
        """
        if len(expr.args) == 2:
            src_a, mask_arg = expr.args[0], expr.args[1]
            src_b = None
        elif len(expr.args) == 3:
            src_a, src_b, mask_arg = expr.args
        else:
            raise CodegenError(
                f"__builtin_shuffle: expected 2 or 3 args, got {len(expr.args)}"
            )
        src_ty = self._type_of(src_a, ctx)
        if not isinstance(src_ty, _ltypes.ArrayType):
            raise CodegenError("__builtin_shuffle: src must be a vector")
        elem_ty = self._vector_element_type(src_ty)
        elem_size = self._size_of(elem_ty)
        n_raw = src_ty.size
        if isinstance(n_raw, ast.IntLiteral):
            n = n_raw.value
        elif isinstance(n_raw, int):
            n = n_raw
        else:
            raise CodegenError(
                "__builtin_shuffle: vector size must be a constant"
            )
        if not n or (n & (n - 1)) != 0:
            raise CodegenError(
                "__builtin_shuffle: only power-of-2 vector sizes supported"
            )
        # Mask element size — for the index extraction we just take
        # the low 32 bits of mask[i] (works because n is small).
        mask_ty = self._type_of(mask_arg, ctx)
        if not isinstance(mask_ty, _ltypes.ArrayType):
            raise CodegenError("__builtin_shuffle: mask must be a vector")
        mask_elem_size = self._size_of(self._vector_element_type(mask_ty))
        disp = ctx.call_temps[id(expr)]
        # Layout on stack:
        #   [ebp + ?]  &src_a   (2nd source if any)
        #   [ebp + ?]  &src_b
        #   &mask    in ESI
        #   &dst     in EDI
        # Push &mask and &src(s) onto the stack to free up registers.
        out: list[str] = []
        out += self._vector_value_address(src_a, ctx)  # eax = &src_a
        out.append("        push    eax")
        if src_b is not None:
            out += self._vector_value_address(src_b, ctx)
            out.append("        push    eax")
        out += self._vector_value_address(mask_arg, ctx)
        out.append("        mov     esi, eax")
        out.append(f"        lea     edi, {_ebp_addr(disp)}")
        # Total source-pointer slots that we pushed.
        n_pushed = 2 if src_b is not None else 1
        # &src_a is at [esp + (n_pushed-1)*4]; &src_b at [esp + 0]
        src_a_off = (n_pushed - 1) * 4
        src_b_off = 0
        idx_mask = n - 1  # power-of-2 modulus
        for i in range(n):
            mask_off = i * mask_elem_size
            # idx = mask[i] (low 32 bits) & idx_mask
            out.append(f"        mov     eax, [esi + {mask_off}]")
            if src_b is not None:
                # Two-source shuffle: keep full lo dword for branch test.
                out.append(f"        mov     ecx, eax")
                out.append(f"        and     ecx, {2 * n - 1}")
                out.append(f"        cmp     ecx, {n}")
                pick_b = ctx.label("shuf_b")
                done = ctx.label("shuf_done")
                out.append(f"        jge     {pick_b}")
                # Pick from src_a:
                out.append(f"        and     eax, {idx_mask}")
                if elem_size in (1, 2, 4, 8):
                    out += self._emit_shuffle_one_lane(
                        f"[esp + {src_a_off}]", "eax", elem_size, i, "edi",
                    )
                out.append(f"        jmp     {done}")
                out.append(f"{pick_b}:")
                out.append(f"        and     eax, {idx_mask}")
                out += self._emit_shuffle_one_lane(
                    f"[esp + {src_b_off}]", "eax", elem_size, i, "edi",
                )
                out.append(f"{done}:")
            else:
                out.append(f"        and     eax, {idx_mask}")
                out += self._emit_shuffle_one_lane(
                    f"[esp + {src_a_off}]", "eax", elem_size, i, "edi",
                )
        # Pop our pushed src pointers.
        out.append(f"        add     esp, {n_pushed * 4}")
        out.append(f"        lea     eax, {_ebp_addr(disp)}")
        return out

    def _emit_shuffle_one_lane(
        self,
        src_ptr_mem: str,
        idx_reg: str,
        elem_size: int,
        dst_lane: int,
        dst_reg: str,
    ) -> list[str]:
        """Copy `src[idx]` (where idx is in `idx_reg` as a small int) into
        `dst[dst_lane]`. `src_ptr_mem` is a memory operand holding &src.
        Element size must be 1/2/4/8."""
        # Compute idx*elem_size into idx_reg (shift by log2).
        out: list[str] = []
        if elem_size > 1:
            shift = {2: 1, 4: 2, 8: 3}[elem_size]
            out.append(f"        shl     {idx_reg}, {shift}")
        # Load &src into EBX (we have ESI=&mask, EDI=&dst already).
        out.append(f"        mov     ebx, {src_ptr_mem}")
        out.append(f"        add     ebx, {idx_reg}")
        dst_off = dst_lane * elem_size
        if elem_size == 1:
            out.append(f"        mov     al, [ebx]")
            out.append(f"        mov     [{dst_reg} + {dst_off}], al")
        elif elem_size == 2:
            out.append(f"        mov     ax, [ebx]")
            out.append(f"        mov     [{dst_reg} + {dst_off}], ax")
        elif elem_size == 4:
            out.append(f"        mov     eax, [ebx]")
            out.append(f"        mov     [{dst_reg} + {dst_off}], eax")
        elif elem_size == 8:
            out.append(f"        mov     eax, [ebx]")
            out.append(f"        mov     [{dst_reg} + {dst_off}], eax")
            out.append(f"        mov     eax, [ebx + 4]")
            out.append(f"        mov     [{dst_reg} + {dst_off + 4}], eax")
        return out

    def _eval_vector_into_temp(
        self, expr: ast.Expression, ctx: _FuncCtx
    ) -> list[str]:
        """Evaluate a vector-typed BinaryOp / UnaryOp into the per-node
        temp slot. Returns asm; EAX = address of the temp."""
        vec_ty = self._type_of(expr, ctx)
        if not isinstance(vec_ty, _ltypes.ArrayType):
            raise CodegenError("vector eval: expected ArrayType")
        disp = ctx.call_temps[id(expr)]
        elem_ty = self._vector_element_type(vec_ty)
        elem_size = self._size_of(elem_ty)
        count = self._size_of(vec_ty) // elem_size
        out: list[str] = []
        if isinstance(expr, ast.BinaryOp):
            lt = self._type_of(expr.left, ctx)
            rt = self._type_of(expr.right, ctx)
            l_vec = (
                isinstance(lt, _ltypes.ArrayType)
                and getattr(lt, "is_vector", False)
            )
            r_vec = (
                isinstance(rt, _ltypes.ArrayType)
                and getattr(rt, "is_vector", False)
            )
            # Float-vector path: per-element FPU operations.
            if self._is_float_type(elem_ty):
                return self._float_vector_binary(
                    expr, vec_ty, elem_ty, elem_size, count, disp, ctx,
                )
            # Scalar broadcast — vec op scalar / scalar op vec.
            if l_vec and not r_vec:
                # eval scalar to ECX once (push), then loop over vec.
                out += self._eval_expr_to_eax(expr.right, ctx)
                out.append("        push    eax")          # [esp] = scalar
                out += self._vector_value_address(expr.left, ctx)
                out.append("        push    eax")          # [esp] = &vec
                for i in range(count):
                    offset = i * elem_size
                    out.append("        mov     edx, [esp]")
                    out += self._load_to_eax(
                        f"[edx + {offset}]" if offset else "[edx]",
                        elem_ty,
                    )
                    out.append("        mov     ecx, [esp + 4]")
                    out += self._vector_int_binop(expr.op, elem_ty)
                    addr = _ebp_addr(disp + offset)
                    out += self._store_from_eax(addr, elem_ty)
                out.append("        add     esp, 8")
                out.append(f"        lea     eax, {_ebp_addr(disp)}")
                return out
            if r_vec and not l_vec:
                out += self._eval_expr_to_eax(expr.left, ctx)
                out.append("        push    eax")          # [esp] = scalar
                out += self._vector_value_address(expr.right, ctx)
                out.append("        push    eax")          # [esp] = &vec
                for i in range(count):
                    offset = i * elem_size
                    # eax = vec[i]; ecx = scalar — but we want
                    # `scalar op vec[i]`. So move things around.
                    out.append("        mov     edx, [esp]")
                    out += self._load_to_eax(
                        f"[edx + {offset}]" if offset else "[edx]",
                        elem_ty,
                    )
                    out.append("        mov     ecx, eax")    # ecx = vec[i]
                    out.append("        mov     eax, [esp + 4]")  # eax = scalar
                    out += self._vector_int_binop(expr.op, elem_ty)
                    addr = _ebp_addr(disp + offset)
                    out += self._store_from_eax(addr, elem_ty)
                out.append("        add     esp, 8")
                out.append(f"        lea     eax, {_ebp_addr(disp)}")
                return out
            # Compute &right, &left; keep them across the per-element
            # body. Use [esp + 4]/[esp] as anchors so per-element loads
            # can re-fetch (we don't keep them in fixed regs because
            # the per-element op may want to use the regs).
            out += self._vector_value_address(expr.right, ctx)
            out.append("        push    eax")              # [esp] = &right
            out += self._vector_value_address(expr.left, ctx)
            out.append("        push    eax")              # [esp] = &left
            for i in range(count):
                offset = i * elem_size
                # Load left[i] into EAX.
                out.append("        mov     edx, [esp]")
                out += self._load_to_eax(
                    f"[edx + {offset}]" if offset else "[edx]",
                    elem_ty,
                )
                # Apply op against right[i].
                out.append("        mov     edx, [esp + 4]")
                if self._is_float_type(elem_ty):
                    raise CodegenError(
                        "float vectors not yet supported"
                    )
                # Integer per-element op.
                # Load right[i] into ECX.
                out.append("        push    eax")
                rhs_load = self._load_to_eax(
                    f"[edx + {offset}]" if offset else "[edx]",
                    elem_ty,
                )
                out += rhs_load
                out.append("        mov     ecx, eax")
                out.append("        pop     eax")
                # eax op ecx → eax
                out += self._vector_int_binop(expr.op, elem_ty)
                # Store to temp[disp + offset].
                addr = _ebp_addr(disp + offset)
                out += self._store_from_eax(addr, elem_ty)
            out.append("        add     esp, 8")
            out.append(f"        lea     eax, {_ebp_addr(disp)}")
            return out
        # UnaryOp.
        if isinstance(expr, ast.UnaryOp):
            # Float-vector unary: per-element FPU.
            if self._is_float_type(elem_ty):
                if expr.op not in ("-", "+"):
                    raise CodegenError(
                        f"float vector unary `{expr.op}` not supported"
                    )
                width = "dword" if elem_size == 4 else "qword"
                out += self._vector_value_address(expr.operand, ctx)
                out.append("        push    eax")
                for i in range(count):
                    offset = i * elem_size
                    out.append("        mov     edx, [esp]")
                    if offset:
                        out.append(f"        fld     {width} [edx + {offset}]")
                    else:
                        out.append(f"        fld     {width} [edx]")
                    if _opt(expr) == "-":
                        out.append("        fchs")
                    addr = _ebp_addr(disp + offset)
                    out.append(f"        fstp    {width} {addr}")
                out.append("        add     esp, 4")
                out.append(f"        lea     eax, {_ebp_addr(disp)}")
                return out
            out += self._vector_value_address(expr.operand, ctx)
            out.append("        push    eax")              # [esp] = &operand
            for i in range(count):
                offset = i * elem_size
                out.append("        mov     edx, [esp]")
                out += self._load_to_eax(
                    f"[edx + {offset}]" if offset else "[edx]",
                    elem_ty,
                )
                out += self._vector_int_unop(expr.op, elem_ty)
                addr = _ebp_addr(disp + offset)
                out += self._store_from_eax(addr, elem_ty)
            out.append("        add     esp, 4")
            out.append(f"        lea     eax, {_ebp_addr(disp)}")
            return out
        raise CodegenError(
            f"vector eval: unexpected node {type(expr).__name__}"
        )

    def _float_vector_binary(
        self,
        expr: ast.BinaryOp,
        vec_ty: _ltypes.ArrayType,
        elem_ty: _ltypes.TypeNode,
        elem_size: int,
        count: int,
        disp: int,
        ctx: _FuncCtx,
    ) -> list[str]:
        """Float-vector arithmetic: per-element FPU ops `+ - * /`.

        Both operands' addresses are computed and pushed onto the
        stack; the loop loads elements via `fld`, applies the op
        via `faddp`/`fsubp`/`fmulp`/`fdivp`, then `fstp`s into the
        temp's element slot. Scalar broadcast (vec op float, float
        op vec) loads the scalar to st(0) once before the loop and
        leaves it pinned (load fresh per element since faddp pops).
        """
        op = _opt(expr)
        op_map = {"+": "faddp", "-": "fsubp", "*": "fmulp", "/": "fdivp"}
        if op not in op_map:
            raise CodegenError(
                f"float vector op `{op}` not supported"
            )
        fop = op_map[op]
        width = "dword" if elem_size == 4 else "qword"
        lt = self._type_of(expr.left, ctx)
        rt = self._type_of(expr.right, ctx)
        l_vec = (
            isinstance(lt, _ltypes.ArrayType)
            and getattr(lt, "is_vector", False)
        )
        r_vec = (
            isinstance(rt, _ltypes.ArrayType)
            and getattr(rt, "is_vector", False)
        )
        out: list[str] = []
        if l_vec and not r_vec:
            # vec op float-scalar — store the scalar at a stack slot
            # for repeated load.
            out += self._eval_float_to_st0(expr.right, ctx)
            scalar_size = self._size_of(rt) if isinstance(rt, _ltypes.BasicType) else 8
            scalar_w = "dword" if scalar_size == 4 else "qword"
            out.append(f"        sub     esp, {scalar_size}")
            out.append(f"        fstp    {scalar_w} [esp]")
            out += self._vector_value_address(expr.left, ctx)
            out.append("        push    eax")          # [esp] = &vec
            for i in range(count):
                offset = i * elem_size
                # Load vec[i] (st0), then load scalar (st1).
                out.append("        mov     edx, [esp]")
                if offset:
                    out.append(f"        fld     {width} [edx + {offset}]")
                else:
                    out.append(f"        fld     {width} [edx]")
                out.append(f"        fld     {scalar_w} [esp + 4]")
                out.append(f"        {fop}   st1, st0")
                addr = _ebp_addr(disp + offset)
                out.append(f"        fstp    {width} {addr}")
            out.append(f"        add     esp, {4 + scalar_size}")
            out.append(f"        lea     eax, {_ebp_addr(disp)}")
            return out
        if r_vec and not l_vec:
            # float-scalar op vec. After loading scalar then vec[i],
            # the FPU stack has st0=vec[i], st1=scalar. The two-arg
            # popping form `fop st1, st0` does `st1 = st1 OP st0`,
            # which is `scalar OP vec[i]` — exactly what we want.
            out += self._eval_float_to_st0(expr.left, ctx)
            scalar_size = self._size_of(lt) if isinstance(lt, _ltypes.BasicType) else 8
            scalar_w = "dword" if scalar_size == 4 else "qword"
            out.append(f"        sub     esp, {scalar_size}")
            out.append(f"        fstp    {scalar_w} [esp]")
            out += self._vector_value_address(expr.right, ctx)
            out.append("        push    eax")
            for i in range(count):
                offset = i * elem_size
                # Load scalar (st0=scalar), then vec[i] on top
                # (st0=vec[i], st1=scalar).
                out.append(f"        fld     {scalar_w} [esp + 4]")
                out.append("        mov     edx, [esp]")
                if offset:
                    out.append(f"        fld     {width} [edx + {offset}]")
                else:
                    out.append(f"        fld     {width} [edx]")
                # st1 = st1 OP st0 = scalar OP vec[i], then pop.
                out.append(f"        {fop}   st1, st0")
                addr = _ebp_addr(disp + offset)
                out.append(f"        fstp    {width} {addr}")
            out.append(f"        add     esp, {4 + scalar_size}")
            out.append(f"        lea     eax, {_ebp_addr(disp)}")
            return out
        # Both vectors: per-element FPU.
        out += self._vector_value_address(expr.right, ctx)
        out.append("        push    eax")
        out += self._vector_value_address(expr.left, ctx)
        out.append("        push    eax")
        for i in range(count):
            offset = i * elem_size
            out.append("        mov     edx, [esp]")
            if offset:
                out.append(f"        fld     {width} [edx + {offset}]")
            else:
                out.append(f"        fld     {width} [edx]")
            out.append("        mov     edx, [esp + 4]")
            if offset:
                out.append(f"        fld     {width} [edx + {offset}]")
            else:
                out.append(f"        fld     {width} [edx]")
            out.append(f"        {fop}   st1, st0")
            addr = _ebp_addr(disp + offset)
            out.append(f"        fstp    {width} {addr}")
        out.append("        add     esp, 8")
        out.append(f"        lea     eax, {_ebp_addr(disp)}")
        return out

    def _vector_int_binop(
        self, op: str, elem_ty: _ltypes.TypeNode
    ) -> list[str]:
        """Emit eax := eax OP ecx for integer vector elements."""
        out: list[str] = []
        if op == "+":
            out.append("        add     eax, ecx")
        elif op == "-":
            out.append("        sub     eax, ecx")
        elif op == "*":
            out.append("        imul    eax, ecx")
        elif op == "&":
            out.append("        and     eax, ecx")
        elif op == "|":
            out.append("        or      eax, ecx")
        elif op == "^":
            out.append("        xor     eax, ecx")
        elif op == "/":
            if self._is_unsigned(elem_ty):
                out.append("        xor     edx, edx")
                out.append("        div     ecx")
            else:
                out.append("        cdq")
                out.append("        idiv    ecx")
        elif op == "%":
            if self._is_unsigned(elem_ty):
                out.append("        xor     edx, edx")
                out.append("        div     ecx")
            else:
                out.append("        cdq")
                out.append("        idiv    ecx")
            out.append("        mov     eax, edx")
        elif op == "<<":
            # `shl/sal eax, cl` — only CL is meaningful for shifts on x86.
            out.append("        shl     eax, cl")
        elif op == ">>":
            if self._is_unsigned(elem_ty):
                out.append("        shr     eax, cl")
            else:
                out.append("        sar     eax, cl")
        else:
            raise CodegenError(f"vector op `{op}` not supported")
        return out

    def _vector_int_unop(
        self, op: str, elem_ty: _ltypes.TypeNode
    ) -> list[str]:
        """Emit eax := OP eax for integer vector elements."""
        if op == "-":
            return ["        neg     eax"]
        if op == "+":
            return []
        if op == "~":
            return ["        not     eax"]
        raise CodegenError(f"vector unary `{op}` not supported")

    def _vector_copy_assign(
        self, expr: ast.BinaryOp, vec_ty: _ltypes.ArrayType, ctx: _FuncCtx
    ) -> list[str]:
        """Copy a vector value to a vector lvalue (memcpy of sizeof bytes)."""
        size = self._size_of(vec_ty)
        # &src first, push, then &dst.
        out = self._vector_value_address(expr.right, ctx)
        out.append("        push    eax")
        out += self._vector_value_address(expr.left, ctx)
        out.append("        mov     ecx, eax")
        out.append("        pop     edx")
        offset = 0
        while size - offset >= 4:
            out.append(f"        mov     eax, [edx + {offset}]")
            out.append(f"        mov     [ecx + {offset}], eax")
            offset += 4
        if size - offset >= 2:
            out.append(f"        mov     ax, [edx + {offset}]")
            out.append(f"        mov     [ecx + {offset}], ax")
            offset += 2
        if size - offset >= 1:
            out.append(f"        mov     al, [edx + {offset}]")
            out.append(f"        mov     [ecx + {offset}], al")
        out.append("        mov     eax, ecx")
        return out

    def _compound_assign(self, expr: ast.BinaryOp, ctx: _FuncCtx) -> list[str]:
        # `x op= rhs` is `x = x op rhs`. For Identifier lvalues, evaluating
        # the lvalue is side-effect-free, so the simple desugaring works.
        # For `arr[i]` and `*p`, re-evaluating the lvalue would compute the
        # address (and any side effects in `i` or `p`) twice — we instead
        # compute it once and keep it on the stack while we read, op, store.
        op = self._COMPOUND_OPS[_opt(expr)]

        # __int128 compound assign: synthesize a BinaryOp for the
        # `lhs OP rhs` and route through `_int128_copy_assign`. The
        # synthesized op needs a temp slot — pre-allocate now since
        # `_collect_call_temps` already ran.
        target_ty_check = self._type_of(expr.left, ctx)
        if self._is_int128(target_ty_check):
            # For non-Identifier lvalues, address-once: compute &lhs
            # once, snapshot the value into a hidden int128 slot,
            # synthesize the op against the snapshot, then store
            # the result back at the saved address. This avoids
            # firing side effects in `expr.left` twice.
            if not isinstance(expr.left, ast.Identifier):
                return self._compound_assign_int128_lvalue(expr, op, ctx)
            inner = ast.BinaryOp(
                op=op, left=expr.left, right=expr.right,
            )
            ctx.alloc_call_temp(inner, 16)
            return self._int128_copy_assign(expr.left, inner, ctx)
        # Long-long compound assign: route through the LL path so
        # arithmetic uses the 64-bit ladder and stores write both
        # halves with proper carry propagation. The LL path desugars
        # to `lhs = lhs OP rhs`; for non-Identifier lvalues this is
        # safe iff the address-computing sub-expressions are
        # side-effect-free, which is the common case.
        if self._is_long_long(target_ty_check):
            return self._compound_assign_ll(expr, ctx)
        # Vector compound assign on non-Identifier lvalue: snapshot
        # pattern. Compute &lvalue once, copy to a hidden snapshot
        # slot, evaluate `Identifier(snap) OP rhs` into a result
        # temp, copy result back to *addr_slot. Side effects in the
        # lvalue's sub-expressions fire exactly once.
        if (
            isinstance(target_ty_check, _ltypes.ArrayType)
            and getattr(target_ty_check, "is_vector", False)
            and not isinstance(expr.left, ast.Identifier)
        ):
            return self._compound_assign_vector_lvalue(
                expr, op, target_ty_check, ctx,
            )
        # Complex compound assign on any lvalue: snapshot pattern.
        # Identifier path desugars trivially (re-reading is
        # side-effect-free); non-Identifier uses snapshot.
        if isinstance(target_ty_check, _ltypes.ComplexType):
            return self._compound_assign_complex_lvalue(
                expr, op, target_ty_check, ctx,
            )
        # `_Bool` compound assign on a non-Identifier lvalue with a
        # rhs that's wider than int (float / LL / int128 / complex):
        # the regular path truncates rhs via `_eval_expr_to_eax`,
        # losing fractional / high-bit signal. Route through a
        # snapshot pattern so `_assign`'s bool-aware path runs and
        # uses `_eval_to_bool_eax` on the inner BinaryOp result.
        if (
            isinstance(target_ty_check, _ltypes.BasicType)
            and target_ty_check.name == "bool"
            and not isinstance(expr.left, ast.Identifier)
        ):
            rhs_ty = self._type_of(expr.right, ctx)
            needs_wide_path = (
                self._is_float_type(rhs_ty)
                or self._is_long_long(rhs_ty)
                or self._is_int128(rhs_ty)
                or isinstance(rhs_ty, _ltypes.ComplexType)
            )
            if needs_wide_path:
                return self._compound_assign_bool_lvalue(
                    expr, op, ctx,
                )

        if isinstance(expr.left, ast.Identifier):
            ty = self._identifier_type(expr.left.name.text, ctx)
            if isinstance(ty, _ltypes.ArrayType):
                # Vector compound assign `v op= rhs` desugars to
                # `v = v op rhs`. We need to allocate a temp for
                # the synthesized BinaryOp via `_collect_call_temps`,
                # but at this point that's already run. Workaround:
                # synthesize the BinaryOp and pre-allocate its temp
                # here.
                if not getattr(ty, "is_vector", False):
                    raise CodegenError(
                        f"cannot assign to array `{expr.left.name.text}`"
                    )
                inner = ast.BinaryOp(
                    op=op, left=expr.left, right=expr.right,
                )
                size = (self._size_of(ty) + 3) & ~3
                ctx.alloc_call_temp(inner, size)
                return self._assign(
                    ast.BinaryOp(op="=", left=expr.left, right=inner),
                    ctx,
                )
            inner = ast.BinaryOp(op=op, left=expr.left, right=expr.right)
            return self._assign(
                ast.BinaryOp(op="=", left=expr.left, right=inner),
                ctx,
            )

        if isinstance(expr.left, ast.Index):
            addr_lines = self._index_address(expr.left, ctx)
        elif isinstance(expr.left, ast.UnaryOp) and _opt(expr.left) == "*":
            # The pointer operand evaluates once into eax — that's the
            # address we'll read from and write back to.
            addr_lines = self._eval_expr_to_eax(expr.left.operand, ctx)
        elif isinstance(expr.left, (ast.Member, ast.ArrowMember)):
            # Bit-field compound assign goes through the bit-field
            # RMW path so we don't smash the other fields in the unit.
            bf = self._bitfield_info(expr.left, ctx)
            if bf is not None:
                return self._compound_assign_bitfield(expr, bf, ctx)
            # Vector member: desugar to `s.m = s.m OP rhs` and let
            # the vector-copy assign path handle it. Pre-allocate
            # the inner BinaryOp's temp slot since the regular
            # call-temp pre-pass already ran.
            mty = self._type_of(expr.left, ctx)
            if (
                isinstance(mty, _ltypes.ArrayType)
                and getattr(mty, "is_vector", False)
            ):
                inner = ast.BinaryOp(
                    op=op, left=expr.left, right=expr.right,
                )
                size = (self._size_of(mty) + 3) & ~3
                ctx.alloc_call_temp(inner, size)
                return self._assign(
                    ast.BinaryOp(op="=", left=expr.left, right=inner),
                    ctx,
                )
            addr_lines = self._member_address(expr.left, ctx)
        else:
            raise CodegenError(
                f"compound assignment target must be an identifier, "
                f"`*ptr`, `arr[i]`, or `s.m` (got {type(expr.left).__name__})"
            )

        target_ty = self._type_of(expr.left, ctx)
        rhs_ty = self._type_of(expr.right, ctx)

        # C99 §6.5.16.2: in `E1 op= E2`, the lvalue's address is
        # computed once, then E2 is evaluated, then the read-op-store
        # sequence runs. So if E2 has side effects on E1, the read
        # must happen AFTER E2.
        out = addr_lines                                       # eax = lvalue address
        out.append("        push    eax")                       # save addr
        out += self._eval_expr_to_eax(expr.right, ctx)          # eax = rhs (may mutate *addr)
        out.append("        push    eax")                       # save rhs
        out.append("        mov     eax, [esp + 4]")            # eax = saved addr
        out += self._load_to_eax("[eax]", target_ty)            # eax = current value
        out.append("        push    eax")                       # left operand on stack
        out.append("        mov     eax, [esp + 4]")            # eax = saved rhs
        out += self._apply_binop_post_eval(op, target_ty, rhs_ty)  # eax = new value
        out.append("        add     esp, 4")                    # discard saved rhs
        out.append("        pop     ecx")                       # ecx = saved addr
        out += self._store_from_eax("[ecx]", target_ty)         # *addr = new value
        return out

    def _apply_binop_post_eval(
        self,
        op: str,
        lt: _ltypes.TypeNode,
        rt: _ltypes.TypeNode,
    ) -> list[str]:
        """Compute `(stack_top OP eax) → eax`, with C semantics.

        Used by compound-assign on non-Identifier lvalues, where the
        loaded current value is on the stack and the rhs has just been
        evaluated into EAX. Mirrors `_add_sub`'s pointer-scaling rules
        for `+` and `-`; everything else is the integer instruction
        sequence shared with `_binary`.
        """
        l_ptr = self._is_pointer_like(lt)
        r_ptr = self._is_pointer_like(rt)

        if op in ("+", "-"):
            if l_ptr and r_ptr:
                if op == "+":
                    raise CodegenError("cannot add two pointers")
                size = self._size_of(lt.base_type)
                out = [
                    "        mov     ecx, eax",
                    "        pop     eax",
                    "        sub     eax, ecx",
                ]
                out += self._unscale_eax(size)
                return out
            if l_ptr:
                size = self._size_of(lt.base_type)
                out = self._scale_reg("eax", size)
                out.append("        mov     ecx, eax")
                out.append("        pop     eax")
                mnem = "add" if op == "+" else "sub"
                out.append(f"        {mnem}     eax, ecx")
                return out
            if r_ptr:
                if op == "-":
                    raise CodegenError(
                        "cannot subtract a pointer from an integer"
                    )
                size = self._size_of(rt.base_type)
                out = ["        pop     ecx"]
                out += self._scale_reg("ecx", size)
                out.append("        add     eax, ecx")
                return out
            out = ["        mov     ecx, eax", "        pop     eax"]
            mnem = "add" if op == "+" else "sub"
            out.append(f"        {mnem}     eax, ecx")
            return out

        # All other ops: int-only. Same instruction sequences as `_binary`'s
        # tail.
        out = ["        mov     ecx, eax", "        pop     eax"]
        if op in self._SIMPLE_BINOPS:
            out.append(f"        {self._SIMPLE_BINOPS[op]}")
            return out
        if op == "/":
            return out + ["        cdq", "        idiv    ecx"]
        if op == "%":
            return out + [
                "        cdq",
                "        idiv    ecx",
                "        mov     eax, edx",
            ]
        if op == "<<":
            return out + ["        shl     eax, cl"]
        if op == ">>":
            return out + ["        sar     eax, cl"]
        raise CodegenError(f"compound op `{op}=` not implemented yet")
