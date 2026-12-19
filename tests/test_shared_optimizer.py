"""Check the complete compiler, assembler and DOS execution path."""

import shutil
import sys

import pytest

from uc386.main import main
from uc386.dos_emu import assemble_and_run

pytest.importorskip("unicorn")
pytestmark = pytest.mark.skipif(not shutil.which("nasm"), reason="requires NASM")


def compile_run(tmp_path, monkeypatch, source, *options):
    src = tmp_path / "test.c"
    asm = src.with_suffix(".asm")
    src.write_text(source)
    monkeypatch.setattr(sys, "argv", ["uc386", str(src), "-o", str(asm), *options])
    assert main() == 0
    result = assemble_and_run(asm, bundle_libc=False)
    assert not result.error and not result.timed_out, result
    assert result.exit_code == 0
    return asm.read_text()


@pytest.mark.parametrize("opts", [(), ("--no-ast-optimize",)])
@pytest.mark.parametrize("source", [
    "int main(void) { return -1LL < 4294967295u ? 0 : 1; }",
    "int check(int x) { return (1 ? x : 0u) > 0; }"
    "int main(void) { return check(-1) ? 0 : 1; }",
    "unsigned int quotient(int x) { return x / 8u; }"
    "int main(void) { return quotient(-8) == 536870911u ? 0 : 1; }",
    "int compare(long long x, unsigned int y) { return x < y; }"
    "int main(void) { return compare(-1LL, 4294967295u) ? 0 : 1; }",
    "int check(unsigned int x) { return x * 0 - 1 > 15; }"
    "int main(void) { return check(3) ? 0 : 1; }",
])
def test_integer_conversions(tmp_path, monkeypatch, source, opts):
    compile_run(tmp_path, monkeypatch, source, *opts)


@pytest.mark.parametrize("kind,mask,poly,right", [
    ("unsigned char", 128, 7, False),
    ("unsigned short", 1, 0x8408, True),
    ("unsigned int", 0x80000000, 0x04C11DB7, False),
])
def test_feedback(tmp_path, monkeypatch, kind, mask, poly, right):
    shift = ">>" if right else "<<"
    width = {"unsigned char": 8, "unsigned short": 16, "unsigned int": 32}[kind]
    value = 231
    for _ in range(8):
        carry = poly if value & mask else 0
        value = ((value >> 1 if right else value << 1) ^ carry) % (1 << width)
    src = f"""
    int main(void) {{
        {kind} state = 231;
        int i;
        for (i = 0; i < 8; ++i) {{
            {kind} bit = state & {mask}u;
            state {shift}= 1;
            if (bit) state ^= {poly}u;
        }}
        return i != 8 || state != {value}u;
    }}"""
    assert "_feedback" in compile_run(tmp_path, monkeypatch, src, "--test-pass", "loop-ir")
    assert "_feedback" not in compile_run(tmp_path, monkeypatch, src)


@pytest.mark.parametrize("decl", ["volatile unsigned char x = 31;",
                                  "unsigned char x = 31; unsigned char *p = &x;"])
def test_keep_observable_state(tmp_path, monkeypatch, decl):
    source = f"""int main(void) {{
        {decl}
        for (int i=0; i<8; ++i) x = x & 1 ? (x >> 1) ^ 17 : x >> 1;
        return 0;
    }}"""
    assert "_feedback" not in compile_run(tmp_path, monkeypatch, source, "--test-pass", "loop-ir")


@pytest.mark.parametrize("name", ["inline", "dead-functions", "empty-call",
                                  "dead-store", "known-args", "call-eval", "loop-eval"])
def test_individual_pass(tmp_path, monkeypatch, name):
    src = """
    static int product(int x) { return x * 3; }
    static int unused(void) { return 1; }
    static void empty(void) {}
    int main(void) {
        int i, total = 0;
        for (i = 0; i < 20; i++) total += i;
        empty();
        return product(5) + total != 205;
    }"""
    compile_run(tmp_path, monkeypatch, src, "--test-pass", name)


@pytest.mark.parametrize("name, source", [
    ("address-reuse", """
        static int f(int *p, int i) { return p[i] + p[i] + p[i]; }
        int main(void) { int a[2] = {4,7}; return f(a,1) != 21; }
    """),
    ("licm", """
        static int f(int x, int y) {
            int i, s=0;
            for (i=0; i<9; ++i) s += x*y+i;
            return s;
        }
        int main(void) { return f(4,3) != 144; }
    """),
    ("range-div", """
        int main(void) {
            int i, sum=0;
            for (i=0; i<16; i++) sum += i / 4;
            return sum != 24;
        }
    """),
    ("ptr-const", """
        static int x;
        static int *p = &x;
        int main(void) { *p = 3; return x != 3; }
    """),
])
def test_target_costs(tmp_path, monkeypatch, name, source):
    before = compile_run(tmp_path, monkeypatch, source)
    after = compile_run(tmp_path, monkeypatch, source, "--test-pass", name)
    assert before != after


def test_index_changes_in_loop(tmp_path, monkeypatch):
    source = """
        static int sum(int *a) {
            int i = 1, s = 0;
            for (i=0; a[i]!=0; i++) {
                if (a[i] == 3) ++i;
                s += a[i];
            }
            return s;
        }
        int main(void) { int a[5]={1,3,5,7,0}; return sum(a) != 13; }
    """
    compile_run(tmp_path, monkeypatch, source, "--test-pass", "address-reuse")


def test_static_string_offset(tmp_path, monkeypatch):
    source = """static char *s = "abcdefgh" + 3;
                int main(void) { return *s != 'd'; }"""
    compile_run(tmp_path, monkeypatch, source)


@pytest.mark.parametrize("opts", [(), ("--no-ast-optimize",)])
def test_static_integer_with_string_address(tmp_path, monkeypatch, opts):
    source = """
        struct value { int address; };
        static struct value array[] = { {(int)"ab"}, {(int)"cd" "ef"} };
        int main(void) {
            return ((char *)array[0].address)[1] != 'b'
                || ((char *)array[1].address)[3] != 'f';
        }
    """
    compile_run(tmp_path, monkeypatch, source, *opts)
