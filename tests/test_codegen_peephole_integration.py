"""Codegen↔peephole integration tests.

These end-to-end tests verify that uc386's CodeGenerator + the
upeep386 peephole optimizer compose as expected on real source
inputs. The pure-peephole pattern tests live in upeep386's own
test suite — what lives here is uc386-specific: when codegen
emits pattern P, peephole should fire optimization Q.

Extracted from uc386/tests/test_peephole.py when peephole.py was
moved to the upeep386 package (2026-05-23).
"""

import pytest

from uc386._peephole import DosPeepholeOptimizer
from uc386.codegen import CodeGenerator
from uc_core.frontend import parse


def test_codegen_runs_peephole_by_default():
    src = "int main(void) { return 0; }"
    unit = parse(src, "test.c")

    gen = CodeGenerator()
    asm = gen.generate(unit)

    assert isinstance(gen.peephole_stats, dict)
    # The codegen-emitted `mov eax, 0` for the implicit return is
    # rewritten to `xor eax, eax` (3 bytes saved). The dead one
    # after `jmp .epilogue` (if any) is dropped.
    assert gen.peephole_stats.get("mov_zero_to_xor", 0) >= 1
    assert "        mov     eax, 0" not in asm


def test_codegen_skips_peephole_when_disabled():
    src = "int main(void) { return 0; }"
    unit = parse(src, "test.c")

    gen = CodeGenerator(peephole=False)
    asm = gen.generate(unit)

    assert "        xor     eax, eax\n.epilogue:" in asm
    assert gen.peephole_stats == {}


def test_dead_cleanup_before_leave_codegen_integration():
    src = (
        "int g(int x) { return x * 2; }\n"
        "int f(int x) { return g(x); }\n"
        "int main(void) { return f(5); }\n"
    )
    tu = parse(src, "test.c")
    cg = CodeGenerator(peephole=True)
    asm = cg.generate(tu)
    fstart = asm.index("_f:")
    fend = asm.index("_main:")
    f_block = asm[fstart:fend]
    assert "pop     ecx" not in f_block


def test_cmp_load_promote_codegen_integration():
    src = (
        "int sum_arr(int *arr, int n) {\n"
        "    int s = 0;\n"
        "    for (int i = 0; i < n; i++) {\n"
        "        s += arr[i];\n"
        "    }\n"
        "    return s;\n"
        "}\n"
        "int main(void) { return 0; }\n"
    )
    tu = parse(src, "test.c")
    cg = CodeGenerator(peephole=True)
    asm = cg.generate(tu)
    assert "mov     ecx, [ebp - 8]" in asm
    assert "cmp     ecx, [ebp + 12]" in asm
    assert asm.count("mov     ecx, [ebp - 8]") == 1


def test_indirect_call_collapse_codegen_integration():
    src = (
        "int dispatch(int (*fp)(int, int), int x, int y) {\n"
        "    return fp(x, y);\n"
        "}\n"
        "int main(void) { return 0; }\n"
    )
    tu = parse(src, "test.c")
    cg = CodeGenerator(peephole=True)
    asm = cg.generate(tu)
    assert "call    dword [ebp + 8]" in asm
    assert "mov     eax, [ebp + 8]\n        call    eax" not in asm


def test_negative_index_uses_signed_displacement_for_load_and_push():
    src = """
        union Value { int *ptr; int n; };
        int *previous(union Value *sp) { return sp[-3].ptr; }
        void take(int *p);
        void pass_previous(union Value *sp) { take(sp[-3].ptr); }
        int main(void) { return 0; }
    """
    asm = CodeGenerator().generate(parse(src, "test.c"))
    assert "mov     eax, [eax - 12]" in asm
    assert "push    dword [eax - 12]" in asm


@pytest.mark.parametrize("index,disp,address", [
    ("0xfffffffe", "+ 8", "[eax]"),
    ("0x20000000", "+ 1", "[eax - 2147483647]"),
    ("-0x20000000", "- 1", "[eax + 2147483647]"),
])
def test_folded_index_wraps_only_in_address_operands(index, disp, address):
    data = "        db      '[eax + 17179869172]', 0"
    asm = (
        "_f:\n"
        f"        mov     ecx, {index}\n"
        f"        movzx   eax, byte [eax + ecx*4 {disp}]\n"
        "        ret\n"
        "        section .data\n"
        f"{data}\n"
    )
    out = DosPeepholeOptimizer().optimize(asm)
    assert f"movzx   eax, byte {address}" in out
    assert data in out


def test_folded_pointer_store_uses_signed_offset():
    src = """
        void copy(int *sp) { sp[-2] = sp[0]; }
        int main(void) { int a[3] = {0, 0, 7}; copy(a + 2); return a[0] != 7; }
    """
    asm = CodeGenerator().generate(parse(src, "test.c"))
    assert "mov     [eax - 8], ecx" in asm


@pytest.mark.parametrize("value", [0, 43])
@pytest.mark.parametrize("base", ["eax", "ebp + eax*4", "ebp"])
def test_share_value_only_when_eax_is_free(base, value):
    stores = "".join(f"        mov     dword [{base} - {n}], {value}\n"
                     for n in (4, 8, 12, 16))
    asm = "_fill:\n" + stores + "        mov     eax, 7\n        ret\n"
    result = DosPeepholeOptimizer().optimize(asm)
    if "eax" in base:
        assert stores in result
    else:
        assert result.count("], eax") == 4
