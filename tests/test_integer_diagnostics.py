"""Check uc80's integer diagnostics with the 386 type widths."""

import pytest

from uc386.main import main


STRICT = "-Werror=constant-conversion"


@pytest.fixture
def compile_c(tmp_path, capsys):
    def compile_source(source, *flags, status=1):
        path = tmp_path / "input.c"
        path.write_text(source)
        out = tmp_path / ("strict.asm" if STRICT in flags else "normal.asm")
        result = main([*flags, str(path), "-o", str(out)])
        errors = capsys.readouterr().err
        assert result == status, errors
        assert out.exists() == (status == 0)
        return errors

    return compile_source


@pytest.mark.parametrize("flags", [(), ("--no-ast-optimize",)])
def test_warning_and_error(compile_c, flags):
    source = "int main(void) {\n    long x = 9223372036854775807;\n    return x != -1;\n}"
    message = "implicit conversion to 32-bit long changes 9223372036854775807 to -1"
    assert "input.c:2: warning: " + message in compile_c(source, *flags, status=0)
    assert "input.c:2: " + message in compile_c(source, *flags, STRICT)


@pytest.mark.parametrize("ctype,literal,converted", [
    ("signed char", "-129", 127),
    ("unsigned char", "-1", 255),
    ("unsigned char", "0x100", 0),
    ("short", "0b1000000000000000", -32768),
    ("unsigned short", "0200000", 0),
    ("unsigned int", "4'294'967'296UL", 0),
    ("unsigned long", "4294967296ULL", 0),
    ("long long", "18446744073709551615ULL", -1),
    ("unsigned long long", "-1", 18446744073709551615),
    ("bool", "2", 1),
])
def test_implicit_conversion(compile_c, ctype, literal, converted):
    errors = compile_c(f"int main(void) {{ {ctype} x = {literal}; return 0; }}", STRICT)
    assert len(errors.splitlines()) == 1
    assert f"to {converted} [-Wconstant-conversion]" in errors


def test_aggregates_and_bit_fields(compile_c):
    errors = compile_c("""struct S { unsigned narrow : 3; unsigned char c; };
struct S s = { 7, 256 };
struct S t = { .c = 255, .narrow = 8 };
unsigned char a[4] = { [3] = 257 };
int main(void) {
    s.narrow = 10;
    return (unsigned short){ 70000 };
}
""", STRICT).splitlines()
    assert len(errors) == 5
    for line, values in [(2, "256 to 0"), (3, "8 to 0"), (4, "257 to 1"),
                         (6, "10 to 2"), (7, "70000 to 4464")]:
        assert any(f"input.c:{line}:" in e and f"changes {values}" in e for e in errors)


def test_conversion_sites(compile_c):
    errors = compile_c("""typedef long i32;
i32 g = {2147483648};
short a[] = {32768, -32769};
struct S { short x; };
void sink(signed char c) {}
short test(struct S *s) {
    long x; x = 9223372036854775807;
    s->x = -40000;
    sink(255);
    return 32768;
}
int main(void) { return 0; }
""", STRICT).splitlines()
    for line, error in zip([2, 3, 3, 7, 8, 9, 10], errors, strict=True):
        assert f"input.c:{line}: implicit conversion" in error
    assert "changes -32769 to 32767" in errors[2]
    assert "changes 255 to -1" in errors[5]


def test_source_locations(tmp_path, compile_c):
    (tmp_path / "n.h").write_text("#define BIG 70000\nunsigned short x = BIG;\n")
    errors = compile_c('#include "n.h"\nint main(void) {\n    x = \\\n    BIG;\n}', STRICT)
    assert "n.h:2:" in errors
    assert "input.c:4:" in errors


def test_explicit_casts_and_representable_values(compile_c):
    errors = compile_c("""
        long minimum = -2147483648;
        long long exact = 9223372036854775807;
        unsigned long long decimal = 18446744073709551615ULL;
        unsigned long long hex = 0xFFFFFFFFFFFFFFFF;
        unsigned long long octal = 01777777777777777777777;
        int main(void) {
            int x = 45801;
            unsigned short kept = 65535ULL;
            unsigned short cast = (unsigned short)70000;
            unsigned char sentinel = (unsigned char)-1;
            unsigned char wrapped = -4294967295U;
            unsigned long largest = 4294967295UL;
            { unsigned char x = 12; }
            x = 70000;
            return 0;
        }
    """, STRICT, status=0)
    assert not errors


@pytest.mark.parametrize("literal", [
    "9223372036854775808", "9'223'372'036'854'775'808LL",
    "18446744073709551616ULL", "0x10000000000000000", "0b1" + "0" * 64,
])
def test_literal_out_of_range_before_folding(compile_c, literal):
    errors = compile_c(f"int main(void) {{\n    return sizeof({literal});\n}}")
    assert len(errors.splitlines()) == 1
    assert "input.c:2: integer literal is too large" in errors
