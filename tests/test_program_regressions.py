"""Compile independent C examples and check the results in the DOS emulator."""

from pathlib import Path

import pytest

from uc386 import main
from uc386.dos_emu import assemble_and_run

INCLUDE = Path(main.__file__).parent / "lib/include"


@pytest.fixture
def execute(tmp_path):
    pytest.importorskip("unicorn")

    def run(*texts, flags=(), expected="", **kwargs):
        files = []
        for i, text in enumerate(texts):
            path = tmp_path / f"file{i}.c"
            path.write_text(text)
            files.append(str(path))
        asm = tmp_path / "out.asm"
        assert main.main(["-I", str(INCLUDE), *flags, *files, "-o", str(asm)]) == 0
        result = assemble_and_run(asm, bundle_libc=False, **kwargs)
        assert not result.error, result.error
        assert result.exit_code == 0, result.stdout
        assert result.stdout.replace("\r\n", "\n") == expected
        return asm.read_text()

    return run


@pytest.mark.parametrize("flags", [(), ("--no-ast-optimize",)])
def test_attribute_text_in_literals(execute, flags):
    execute(r"""
        #include <stdio.h>
        [[maybe_unused]] static const char *json = "[[]]";
        int main(void) {
            puts(json);
            puts("__attribute__((packed)) __far __interrupt");
            puts("\"[[deprecated]]\"");
            return 0;
        }
    """, flags=flags, expected='[[]]\n__attribute__((packed)) __far __interrupt\n"[[deprecated]]"\n')


@pytest.mark.parametrize("value", [-1, 0, 42])
def test_repeated_stores_through_pointer(execute, value):
    execute(f"""
        struct row {{ int tag, a, b, c, d; }};
        struct row rows[2] = {{{{1,2,3,4,5}}, {{6,7,8,9,10}}}};
        void fill(void) {{
            struct row *p;
            for (p = rows; p <= &rows[1]; ++p) {{
                p->a = {value};
                p->b = {value};
                p->c = {value};
                p->d = {value};
            }}
        }}
        int main(void) {{
            fill();
            for (int i = 0; i < 2; ++i)
                if (rows[i].a != {value} || rows[i].b != {value} ||
                    rows[i].c != {value} || rows[i].d != {value}) return 1;
            return rows[0].tag != 1 || rows[1].tag != 6;
        }}
    """)


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("flags", [(), ("--no-ast-optimize", "--no-peephole")])
def test_file_typedefs(execute, reverse, flags):
    sources = [
        """typedef unsigned char word;
           typedef word alias;
           int narrow(void) { alias a = (word)257; return sizeof(a) + a; }""",
        """typedef unsigned int word;
           typedef word alias;
           int narrow(void);
           int main(void) {
               alias b = (word)257;
               return narrow() != 2 || sizeof(b) != 4 || b != 257;
           }""",
    ]
    if reverse:
        sources.reverse()
    execute(*sources, flags=flags)


@pytest.mark.parametrize("definition,expression", [
    ("int start = 13;", "start"),
    ("int start(void) { return 13; }", "start()"),
])
def test_start_and_headers(execute, definition, expression):
    execute(f"""
        #include <stdio.h>
        #include <signal.h>
        #include <stdint.h>
        #ifdef SA_SIGINFO
        #error DOS has no three-argument signal handler
        #endif
        enum flag {{ false, true }};
        {definition}
        int main(void) {{
            return !true || {expression} != 13 || UINT32_C(4294967295) != UINT32_MAX ||
                   sizeof(INT64_C(1)) != 8 || UINTMAX_C(4294967296) <= UINT32_MAX;
        }}
    """)


@pytest.mark.parametrize("flags", [(), ("--no-asm-dce", "--no-peephole")])
def test_mixed_numeric_types(execute, flags):
    execute("""
        #include <math.h>
        double real(double n) { return n; }
        long long integer(long long n) { return n; }
        int main(void) {
            volatile unsigned int u = 4000000000U;
            volatile long long n = 5000000001LL;
            volatile float f = 1.0f, e = 0.000000059604644775390625f;
            volatile double d = 1.000000001;
            long long big = real(5000000001.75);
            if (real(n) != 5000000001.0 || real(u) != 4000000000.0) return 1;
            if (big != n || integer(-5000000001.9) != -n) return 2;
            if (!(n < 5000000001.5) || !(n > 5000000000.5)) return 3;
            if (f + e != 1.0f || (float)d != 1.0) return 4;
            if ((long long)pow(1000, 2) != 1000000) return 5;
            if (pow(-3, 3) != -27 || pow(2, -4) != 0.0625 || pow(0, 0) != 1) return 6;
            return 0;
        }
    """, flags=flags)


@pytest.mark.parametrize("flags", [(), ("--no-peephole",)])
def test_zero_to_fractional_power(execute, flags):
    execute("""
        #include <math.h>
        int main(void) {
            volatile double zero = 0.0;
            for (int i = 0; i < 12; ++i) {
                if (pow(zero, 0.9) != 0 || pow(-zero, 0.5) != 0) return 1;
                if (!(pow(zero, -0.5) > 1e300)) return 2;
            }
            return pow(4, 0.5) != 2 || pow(zero, 0) != 1;
        }
    """, flags=flags)


def test_math_and_tokenization(execute):
    asm = execute("""
        #include <math.h>
        #include <string.h>
        int main(void) {
            char text[] = "*/red///blue*";
            if (strcmp(strtok(text, "*/"), "red")) return 1;
            if (strcmp(strtok(NULL, "*/"), "blue")) return 2;
            if (strtok(NULL, "*")) return 3;
            if (fabs(asin(0.5) - 0.5235987756) > 0.000001) return 4;
            if (fabs(acos(-0.5) - 2.0943951024) > 0.000001) return 5;
            if (fabs(atan(0.5) - 0.463647609) > 0.000001) return 6;
            if (fminf(-3, 1) != -3 || fmaxf(9, 3) != 9) return 7;
            if (fabs(cbrt(-125.0) + 5.0) > 0.000001 || sqrtf(9) != 3) return 8;
            return 0;
        }
    """)
    assert "_scanf:" not in asm and "___uc_format_float:" not in asm


def test_clock_and_calendar(execute):
    asm = execute("""
        #include <time.h>
        int main(void) {
            time_t now, t = -2;
            if (time(&now) != 1777811640L || now != 1777811640L) return 1;
            struct tm *p = localtime(&now);
            if (p->tm_year != 126 || p->tm_mon != 4 || p->tm_mday != 3 ||
                p->tm_hour != 12 || p->tm_min != 34 || p->tm_wday || p->tm_yday != 122) return 2;
            p = gmtime(&t);
            if (p->tm_year != 69 || p->tm_mday != 31 || p->tm_sec != 58) return 3;
            if (mktime(p) != t || difftime(now, t) != 1777811642.0) return 4;
            struct tm date = {0};
            date.tm_year = 100;
            date.tm_mon = 2;
            if (mktime(&date) != 951782400L || date.tm_mon != 1 ||
                date.tm_mday != 29 || date.tm_yday != 59) return 5;
            date.tm_year = 145;
            return mktime(&date) != -1;
        }
    """)
    assert "int     0x80" not in asm


def test_scan_fields(execute):
    execute("""
        #include <stdio.h>
        #include <string.h>
        int main(void) {
            char s[10], ch;
            int a, b, n;
            unsigned x;
            short h;
            long long wide;
            double d;
            float f;
            if (sscanf("  0x17 010 -42 9 abc!","%i %i %hd %*d %3[a-z]%n%c",
                       &a, &b, &h, s, &n, &ch) != 5) return 1;
            if (a != 23 || b != 8 || h != -42 || strcmp(s, "abc") || n != 20 || ch != '!') return 2;
            if (sscanf("-5000000001 2D 1.25e2 0x1.8p+1", "%lld %x %f %lf",
                       &wide, &x, &f, &d) != 4) return 3;
            if (wide != -5000000001LL || x != 45 || f != 125 || d != 3.0) return 4;
            if (sscanf("abc", "%d", &a) != 0 || sscanf("", "%d", &a) != EOF) return 5;
            if (sscanf("a", "%2c", s) != EOF) return 6;
            if (sscanf("100% apple;", "%d%% %[^;]", &a, s) != 2 || strcmp(s, "apple")) return 7;
            return 0;
        }
    """)


def test_scan_special_numbers(execute):
    execute("""
        #include <stdio.h>
        #include <math.h>
        int main(void) {
            double d;
            float f;
            int end;
            if (sscanf("-InfINity NAN(tag_1)", "%lf %f%n", &d, &f, &end) != 2) return 1;
            if (!isinf(d) || !signbit(d) || !isnan(f) || end != 20) return 2;
            return 0;
        }
    """)


def test_library_overrides(execute):
    execute("""
        #include <math.h>
        #include <time.h>
        time_t time(time_t *p) { return 100; }
        float sinf(float x) { return 42; }
        int main(void) {
            time_t t = time(NULL);
            if (gmtime(&t)->tm_sec != 40 || sinf(1) != 42) return 1;
            return sqrtf(16) != 4;
        }
    """)


def test_stream_scan_and_pushback(execute):
    execute("""
        #include <stdio.h>
        #include <string.h>
        int main(void) {
            int i;
            char buf[12];
            if (scanf("%d", &i) != 1 || i != 12 || getchar() != ',') return 1;
            FILE *fp = fopen("data", "rb");
            if (!fp || fscanf(fp, "%d", &i) != 1 || i != 47 || ftell(fp) != 2) return 2;
            if (fseek(fp, 0, SEEK_CUR) || fgetc(fp) != 'x') return 3;
            if (ungetc('a', fp) != 'a' || ungetc('b', fp) != EOF) return 4;
            clearerr(fp);
            if (fread(buf, 1, 3, fp) != 3 || memcmp(buf, "ayz", 3)) return 5;
            if (fgetc(fp) != EOF || !feof(fp)) return 6;
            if (ungetc('q', fp) != 'q' || feof(fp) || fgetc(fp) != 'q') return 7;
            rewind(fp);
            if (fscanf(fp, "%2d", &i) != 1 || i != 47 || !fgets(buf, 12, fp)) return 8;
            if (strcmp(buf, "xyz") || fclose(fp)) return 9;
            return scanf("%d", &i) != 1 || i != 25;
        }
    """, stdin_bytes=b"12,25", vfiles_init={b"data": b"47xyz"})


def test_format_conversions(execute):
    execute("""
        #include <stdio.h>
        int main(void) {
            int n = printf("[%*.*s][%*s] ", 5, 2, "abcd", -5, "hi");
            printf("%d %llu %lld %u\\n", n, 18446744073709551615ULL, -5000000000LL, 77);
            printf("%8.2f %.9f %.0f %.0f %.6g %g %.1E\\n",
                   6447400.25, 0.25, 2.5, 3.5, 0.00000125, 999999.8, -1200.0);
            printf("%.2f %08.2f %g %g\\n", 0.005, -0.125, 1.0/0.0, -0.0);
            return 0;
        }
    """, expected=("[   ab][hi   ] 15 18446744073709551615 -5000000000 77\n"
                   "6447400.25 0.250000000 2 4 1.25e-06 1e+06 -1.2E+03\n"
                   "0.01 -0000.12 inf -0\n"))


def test_sort_callback(execute):
    execute("""
        #include <stdlib.h>
        int compare(const void *a, const void *b) {
            int left = *(int *)a, right = *(int *)b;
            return (left % 17) - (right % 17);
        }
        int main(void) {
            int a[] = {8, 2, 5, 3, 1, 7, 6, 4};
            for (int i = 0; i < 100; ++i) qsort(a, 8, sizeof(int), compare);
            for (int i = 0; i < 8; ++i) if (a[i] != i + 1) return 1;
            return 0;
        }
    """)


def test_integer_output_needs_no_float_formatter(execute):
    asm = execute("""
        #include <stdio.h>
        int main(int argc, char **argv) {
            printf("file %d", argc);
            fprintf(stdout, " %lld", 12345678901LL);
            return 0;
        }
    """, expected="file 1 12345678901")
    assert "___uc_format_float" not in asm


@pytest.mark.parametrize("body", [
    'printf("%.2f", x);',
    'int (*emit)(const char *, ...) = printf; emit("%.2f", x);',
    'emit("%.2f", x);',
])
def test_keep_float_output(execute, body):
    wrapper = """
        void emit(const char *s, ...) {
            va_list args;
            va_start(args, s);
            vprintf(s, args);
            va_end(args);
        }
    """ if body.startswith("emit") else ""
    asm = execute(f"""
        #include <stdio.h>
        {wrapper}
        int main(int argc, char **argv) {{
            float x = 1.25f;
            printf("%d ", argc);
            {body}
            return 0;
        }}
    """, expected="1 1.25")
    assert "___uc_format_float:" in asm


@pytest.mark.parametrize("flags", [(), ("--no-ast-optimize", "--no-peephole")])
def test_long_double_rank(execute, flags):
    execute("""
        typedef long double wide;
        wide square(wide x) { return x * x; }
        int main(void) {
            volatile wide x = 1000001.0L, y = 1e200L;
            if (sizeof(x + 1.0f) != sizeof(wide)) return 1;
            if (square(x) != 1000002000001.0) return 2;
            if (!(y * 2 < 1e201L)) return 3;
            return x / 2 != 500000.5;
        }
    """, flags=flags)
