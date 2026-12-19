"""Emit 386 instructions for a counted loop that uc_core proved safe."""

from uc_core import loop_ir
from uc_core.loop_lower import LoopTypes, feedback
from uc_core.type_config import WATCOM_FLAT32


def emit(gen, ctx, stmt):
    from .codegen import _ebp_addr, _to_legacy_type

    def private(name):
        if (ctx.has_local(name) and name not in ctx.local_captures
                and name not in ctx.local_static_labels
                and not gen._is_extern_redirect(name, ctx)
                and name not in ctx.escaped and name not in gen.volatile_names):
            return gen._expand_typedef_type(ctx.lookup_type(name))

    def convert(t):
        return gen._expand_typedef_type(_to_legacy_type(t))

    types = LoopTypes(WATCOM_FLAT32, private, convert, convert)
    try:
        state, index, final, count, right, poly = feedback(types, stmt)
    except loop_ir.Unsupported:
        return None

    widths = {1: "byte", 2: "word", 4: "dword"}
    size = gen._size_of(private(state))
    acc = {1: "al", 2: "ax", 4: "eax"}[size]
    loc = f"{widths[size]} {_ebp_addr(ctx.lookup(state))}"
    label = ctx.label("feedback")
    shift = "shr" if right else "shl"
    load = "mov" if size == 4 else "movzx"
    # Shift at the width of the state. SBB copies the carry to every bit.
    code = [
        f"        {load:<8}eax, {loc}",
        f"        mov     ecx, {count}",
        f"{label}:",
        f"        {shift:<8}{acc}, 1",
        "        sbb     edx, edx",
        f"        and     edx, {poly:#x}",
        "        xor     eax, edx",
        "        dec     ecx",
        f"        jnz     {label}",
        f"        mov     {loc}, {acc}",
    ]
    if index:
        width = widths[gen._size_of(private(index))]
        code.append(f"        mov     {width} {_ebp_addr(ctx.lookup(index))}, {final}")
    return code
