"""Portable regression cases from uc80 8314eac for the flat 32-bit target."""

import pytest


@pytest.mark.parametrize("flags", [(), ("--no-ast-optimize",)])
def test_static_initializer_scope(execute, flags):
    execute(r"""
        #include <stdio.h>
        struct span { int *ptr; int n; };
        int v[9];
        int main(void) {
            static int v[] = {7, 8, 9};
            static struct span outer = {v, sizeof(v) / sizeof(int)};
            {
                static int v[2] = {4, 5};
                static struct span inner = {&v[1], sizeof v / sizeof *v};
                printf("%d %d\n", *inner.ptr, inner.n);
            }
            static struct span again = {v, sizeof v / sizeof v[0]};
            printf("%d %d %d %d\n", *outer.ptr, outer.n, *again.ptr, again.n);
            return 0;
        }
    """, flags=flags, expected="5 2\n7 3 7 3\n")


def test_static_shadowing_and_persistence(execute):
    execute("""
        int counter__v = 99;
        int counter(void) {
            static short v[2] = {1, 2};
            static short *p = &1[v];
            { int v = 3; if (v != 3) return -1; }
            {
                static int v = 10;
                static int *q = &v;
                *q += 10;
                if (v != 10 * *p) return -2;
            }
            static short *again = v + 1;
            if (p != again) return -3;
            return ++*again;
        }
        int main(void) {
            return counter() != 3 || counter() != 4 || counter__v != 99;
        }
    """)


@pytest.mark.parametrize("flags", [(), ("--no-ast-optimize",)])
def test_indexing_and_loop_scope(execute, flags):
    execute(r"""
        #include <stdio.h>
        volatile int i = 1;
        volatile unsigned char data[] = {12, 235, 45};
        static int f(void) { return 1; }
        int main(void) {
            long values[] = {1234567L, 8888888L, 7654321L};
            long *p = values;
            int j = 23, sum = 0;
            int a[3];
            i[p] = 1000000L + i[data];
            ++2[values];
            for (int j = 1; j <= 3; ++j) {
                sum += j;
                for (int j = 0; j < 2; ++j) sum += j;
                sum += j;
            }
            printf("%ld %ld %ld %d %d %d\n", 0[p], p[1], values[2], &i[values] == &p[1], j, sum);
            printf("%d %d %d\n", _Generic(a, int*:1, default:0),
                   _Generic(f, int (*)(void):2, default:0), sizeof(i[data]));
            return 0;
        }
    """, flags=flags, expected="1234567 1000235 7654322 1 23 15\n1 2 1\n")


@pytest.mark.parametrize("flags", [(), ("--no-ast-optimize",)])
def test_unsigned_product_and_signed_shifts(execute, flags):
    execute(r"""
        #include <stdio.h>
        volatile unsigned long a = 715827883UL, b = 3;
        volatile long long v = -9223372036854775807LL - 1LL;
        volatile unsigned long long u = 1ULL << 63;
        int main(void) {
            unsigned i;
            if (a*b != 2147483649UL || -a*b != 2147483647UL) return 1;
            for (i = 1; i < 64; ++i) {
                if ((u >> i) != (1ULL << (63-i))) return 2;
                if ((v >> i) != -(1LL << (63-i))) return 3;
            }
            puts("arithmetic ok");
            return 0;
        }
    """, flags=flags, expected="arithmetic ok\n")


@pytest.mark.parametrize("flags", [(), ("--no-ast-optimize",)])
def test_stdbit_generic_width_and_single_evaluation(execute, flags):
    execute(r"""
        #include <stddef.h>
        #include <stdbit.h>
        #include <stdio.h>
        int main(void) {
            unsigned char c = 7;
            unsigned short s = 1;
            unsigned long x = 0x80000000UL;
            unsigned long long y = 0x8000000000000001ULL;
            nullptr_t p = nullptr;
            if (p != nullptr) return 1;
            if (stdc_count_ones(c++) != 3 || c != 8 || stdc_leading_zeros(c) != 4) return 2;
            if (stdc_trailing_zeros(s) || stdc_leading_zeros(s) != 15) return 3;
            if (stdc_bit_width(x) != 32 || stdc_bit_width(y) != 64) return 4;
            if (stdc_count_zeros(y) != 62 || stdc_bit_floor(y) != y-1) return 5;
            if (stdc_first_leading_zero(0U) != 1 || stdc_first_trailing_one(0U) != 0) return 6;
            if (stdc_bit_ceil(0U) != 1 || stdc_leading_zeros(0U) != sizeof(unsigned)*8) return 7;
            if (sizeof(stdc_bit_ceil(c)) != 1 || sizeof(stdc_bit_floor(y)) != 8) return 8;
            puts("bits ok");
            return 0;
        }
    """, flags=flags, expected="bits ok\n")


def test_generic_result_types(execute):
    execute("""
        #include <stddef.h>
        nullptr_t np = nullptr;
        int f(int n, ...) { return n; }
        int main(void) {
            if (np != nullptr || sizeof(np) != sizeof(void *)) return 1;
            if (_Generic(np, void *: 1, nullptr_t: 0)) return 2;
            if (_Generic(f, int (*)(int): 1, int (*)(int, ...): 0)) return 3;
            double d = _Generic(1, int: 1.25, default: 0);
            long long n = _Generic(0L, int: 1, long: 4294967297LL);
            return d != 1.25 || n != 4294967297LL;
        }
    """)


def test_bit_operation_boundaries(execute):
    execute("""
        #include <stdbit.h>
        int main(void) {
            volatile unsigned long long x = 0x8000000000000000ULL;
            unsigned char c = 255;
            if (__STDC_ENDIAN_NATIVE__ != __STDC_ENDIAN_LITTLE__) return 1;
            if (stdc_trailing_zeros(x) != 63 || stdc_bit_ceil(x-1) != x) return 2;
            if (stdc_bit_floor(0ULL) || stdc_first_leading_zero(~0ULL)) return 3;
            if (stdc_leading_ones(c) != 8 || stdc_trailing_ones(c) != 8) return 4;
            if (stdc_first_trailing_zero(7U) != 4 || stdc_first_leading_one_uc(1) != 8) return 5;
            if (stdc_count_ones_us(65535) != 16 || stdc_bit_width_ul(0)) return 6;
            return !stdc_has_single_bit(x) || stdc_has_single_bit(0U);
        }
    """)


@pytest.mark.parametrize("first", ["stdlib.h", "wchar.h"])
def test_dos_integer_headers(execute, first):
    execute(f"""
        #include <{first}>
        #include <inttypes.h>
        #include <stdlib.h>
        #include <wchar.h>
        #include <stdio.h>
        int main(void) {{
            wchar_t w[2] = {{0, 42}};
            if (sizeof(wchar_t) != 2 || (wchar_t)-1 != WCHAR_MAX) return 1;
            if (mbtowc(w, "A", 1) != 1 || *w != 65 || w[1] != 42) return 2;
            if (mbtowc(NULL, "", 1) || mbtowc(w, "a", 0) != -1) return 3;
            if (sizeof(__INT_FAST8_TYPE__) != sizeof(int_fast8_t) ||
                sizeof(__UINT_FAST16_TYPE__) != sizeof(uint_fast16_t)) return 4;
            int_fast8_t a = 0;
            uint_fast16_t b = 0;
            if (sscanf("-123456 4000000000", "%" SCNdFAST8 " %" SCNuFAST16, &a, &b) != 2) return 5;
            printf("%" PRIdFAST8 " %" PRIuFAST16, a, b);
            return 0;
        }}
    """, expected="-123456 4000000000")


@pytest.mark.parametrize("flags", [(), ("--no-ast-optimize",)])
def test_no_comparison_before_first_element(execute, flags):
    execute(r"""
        #include <stdio.h>
        #include <stdlib.h>
        static int a[] = { -1, 1, 3, 2 };
        static int guard_reads;

        static int compare(const void *p, const void *q)
        {
            if (p == a || q == a) guard_reads++;
            int x = *(const int *)p;
            int y = *(const int *)q;
            return (x > y) - (x < y);
        }

        int main(void)
        {
            qsort(a + 1, 3, sizeof(int), compare);
            printf("%d %d %d %d\n", a[1], a[2], a[3], guard_reads);
            return 0;
        }
    """, flags=flags, expected="1 2 3 0\n")


@pytest.mark.parametrize("flags", [(), ("--test-pass", "inline")])
def test_inline_preserves_global_in_nested_block(execute, flags):
    execute(r"""
        #include <stdio.h>
        int i = 7;
        int get_global(void) { return i; }
        int twice(int i) { return i + i; }
        int main(void) {
            {
                int i = 2;
                printf("%d %d\n", i + get_global(), twice(i));
            }
            return 0;
        }
    """, flags=flags, expected="9 4\n")


@pytest.mark.parametrize("flags", [(), ("--test-pass", "known-args")])
def test_inline_preserves_global_in_callback(execute, flags):
    execute(r"""
        #include <stdio.h>
        int i;
        int term(void) { return i; }
        int sum(int *i, int (*f)(void)) {
            int total = 0;
            for (*i = 1; *i <= 4; ++*i) total += f();
            return total;
        }
        int main(void) {
            printf("%d\n", sum(&i, term));
            return 0;
        }
    """, flags=flags, expected="10\n")


@pytest.mark.parametrize("flags", [(), ("--no-ast-optimize",)])
def test_signal_handlers(execute, flags):
    execute(r"""
        #include <stdio.h>
        #include <signal.h>
        volatile sig_atomic_t seen;
        void handle(int n) { seen = n; }
        int main(void) {
            if (signal(257, handle) != SIG_ERR || raise(0) == 0) return 1;
            if (signal(SIGTERM, handle) != SIG_DFL || raise(SIGTERM) || seen != SIGTERM) return 2;
            if (signal(SIGTERM, SIG_IGN) != SIG_DFL || raise(SIGTERM)) return 3;
            if (signal(SIGTERM, SIG_DFL) != SIG_IGN) return 4;
            puts("signal ok");
            return 0;
        }
    """, flags=flags, expected="signal ok\n")


@pytest.mark.parametrize("flags", [(), ("--no-ast-optimize",)])
def test_c_locale(execute, flags):
    execute(r"""
        #include <wchar.h>
        #include <stdlib.h>
        #include <locale.h>
        #include <limits.h>
        #include <signal.h>
        #include <stdint.h>
        #include <string.h>
        int main(void) {
            char d[8] = "1234567";
            sig_atomic_t value = SIG_ATOMIC_MAX;
            if (INTMAX_C(1) != 1 || sizeof(UINT64_C(1)) != 8 || sizeof(INT32_C(1)) != 4 ||
                UINT16_C(65535) != USHRT_MAX || UINT8_C(255) != 255 ||
                sizeof(wchar_t) != 2 || WCHAR_MAX != USHRT_MAX || value != INT_MAX) return 1;
            if (strxfrm(NULL, "abcd", 0) != 4 || strxfrm(d, "abcd", 2) != 4 ||
                strcmp(d, "ab34567") || strxfrm(d, "ab", 8) != 2 || strcmp(d, "ab")) return 2;
            if (strcoll("a","b") >= 0 || strcoll("x","x") || strcoll("b","a") <= 0) return 3;
            if (system(NULL) || mblen("a",0) != -1 || mblen(NULL,0) || mblen("a",1) != 1) return 4;
            if (localeconv()->int_n_sign_posn != CHAR_MAX || !setlocale(LC_ALL, "C")) return 5;
            puts("locale ok");
            return 0;
        }
    """, flags=flags, expected="locale ok\n")


@pytest.mark.parametrize("flags", [(), ("--no-ast-optimize",)])
def test_calendar(execute, flags):
    execute(r"""
        #include <time.h>
        #include <limits.h>
        #include <stdio.h>
        #include <string.h>
        int main(void) {
            time_t times[] = {LONG_MIN, -1L, 0L, 951782400L, LONG_MAX};
            char text[80];
            int i;
            struct tm *t;
            for (i=0; i<5; ++i) {
                t = gmtime(&times[i]);
                printf("%s", asctime(t));
                if (mktime(t) != times[i]) { puts("roundtrip failed"); return 1; }
            }
            ++t->tm_sec;
            if (mktime(t) != -1) return 2;
            t = localtime(&times[3]);
            if (strftime(text, 10, "%F", t) || strftime(text, 11, "%F", t) != 10) return 3;
            puts(text);
            strftime(text, 80, "%A %B %j %w %U %W %r %%%z", t);
            puts(text);
            t->tm_mday = 0; t->tm_mon = 2; t->tm_hour = -1;
            if (mktime(t) != 951778800L || t->tm_mday != 28 || t->tm_hour != 23) return 4;
            if (difftime(LONG_MAX, LONG_MAX-1) != 1 || difftime(-2, -1) != -1) return 5;
            if (gmtime(NULL) || ctime(NULL) || asctime(NULL) || mktime(NULL) != -1) return 6;
            puts("calendar ok");
            return 0;
        }
    """, flags=flags, expected="""Fri Dec 13 20:45:52 1901
Wed Dec 31 23:59:59 1969
Thu Jan  1 00:00:00 1970
Tue Feb 29 00:00:00 2000
Tue Jan 19 03:14:07 2038
2000-02-29
Tuesday February 060 2 09 09 12:00:00 AM %
calendar ok
""")


@pytest.mark.parametrize("flags", [(), ("--no-ast-optimize",)])
def test_decayed_row_addresses(execute, flags):
    execute(r"""
        #include <stdio.h>
        short m[4][5];
        char cm[3][8];
        int im[2][3];
        short m3[2][3][4];
        struct IN { short a[4]; };
        struct GS { struct IN ins[3]; } gs;
        short *g1 = m[1];
        char *g2 = cm[2];
        short *g3 = *m + 7;
        short *g4 = (short *) m[2];
        int *g5 = im[1];
        short *g6 = m3[1][2];
        short *g7 = gs.ins[1].a;
        short *g8 = &m[2][1];
        short *g9 = m[3] + 2;
        struct HOLD { short *p; char *q; } hold = { m[2], cm[1] };
        short *rows[] = { m[0], m[1], *m, m3[1][1] };

        int main(void)
        {
            static short *sl = m[3];
            printf("%d %d %d %d\n", (int) ((char *) g1 - (char *) m),
                   (int) (g2 - (char *) cm), (int) ((char *) g3 - (char *) m),
                   (int) ((char *) g4 - (char *) m));
            printf("%d %d %d %d\n", (int) ((char *) g5 - (char *) im),
                   (int) ((char *) g6 - (char *) m3),
                   (int) ((char *) g7 - (char *) &gs), (int) ((char *) g8 - (char *) m));
            printf("%d %d %d\n", (int) ((char *) g9 - (char *) m),
                   (int) ((char *) hold.p - (char *) m),
                   (int) (hold.q - (char *) cm));
            printf("%d %d %d %d %d\n", (int) ((char *) rows[0] - (char *) m),
                   (int) ((char *) rows[1] - (char *) m),
                   (int) ((char *) rows[2] - (char *) m),
                   (int) ((char *) rows[3] - (char *) m3),
                   (int) ((char *) sl - (char *) m));
            return 0;
        }
    """, flags=flags, expected="10 16 14 20\n12 40 8 22\n34 20 8\n0 10 0 32 30\n")


@pytest.mark.parametrize("flags", [(), ("--no-ast-optimize",)])
def test_c23_literal_types_and_inlined_function_name(execute, flags):
    execute(r"""
        #include <stdio.h>
        #include <stdbool.h>
        static int identify(void) {
            return __func__[0] == 'i' && sizeof __func__ == 9;
        }
        #if !true || false
        #error "incorrect predefined Boolean constants"
        #endif
        int main(void) {
            int *p = nullptr;
            printf("%d %d %d %d\n", identify(),
                   _Generic(u8"a"[0], unsigned char: 1, default: 0),
                   _Generic(true, bool: 1, default: 0) && false == 0,
                   p == 0 && _Generic(nullptr, typeof(nullptr): 1, default: 0));
            return 0;
        }
    """, flags=flags, expected="1 1 1 1\n")


def test_function_name_in_separate_files(execute):
    execute("""
        #include <string.h>
        static int identify(void) {
            return sizeof __func__ == 9 && !strcmp(__func__, "identify");
        }
        int other(void) { return identify(); }
    """, """
        int other(void);
        static int identify(void) { return sizeof __func__; }
        int main(void) { return identify() != 9 || !other(); }
    """)


@pytest.mark.parametrize("flags", [(), ("--no-ast-optimize",)])
def test_generic_preserves_string_and_constant_expression_semantics(execute, flags):
    execute(r"""
        #include <stdio.h>
        static const char word[] = _Generic(0, default: _Generic(0, int: "word"));
        enum { two = (int)_Generic(0, int: 2.5) };
        int main(void) {
            int i = 0;
            int value = _Generic(++i, int: two, default: 0);
            printf("%d %s %d %d\n", (int)sizeof word, word, value, i);
            return 0;
        }
    """, flags=flags, expected="5 word 2 0\n")


@pytest.mark.parametrize("flags", [(), ("--no-ast-optimize",)])
def test_positional_anonymous_aggregates(execute, flags):
    execute(r"""
        #include <stdio.h>
        struct S { char first; union { int a; long b; }; int last; };
        union U { struct { int a, b; }; long alternate; };
        static struct S saved[] = { {1, 2, 3}, {4, {5}, 6} };
        static union U saved_union = { {7, 8} };
        static int f(int x) {
            struct S local = {1, x, 3};
            union U local_union = { {x, 4} };
            return local.a + local.last + local_union.a + local_union.b;
        }
        int main(void) {
            printf("%d %d %d %d %d %d %d\n", saved[0].first, saved[0].a, saved[0].last,
                   saved[1].last, saved_union.a, saved_union.b, f(9));
            return 0;
        }
    """, flags=flags, expected="1 2 3 6 7 8 25\n")


@pytest.mark.parametrize("flags", [(), ("--no-ast-optimize",)])
def test_c23_va_start_with_or_without_named_parameters(execute, flags):
    execute(r"""
        #include <stdarg.h>
        #include <stdio.h>
        static int first(...) {
            va_list ap;
            va_start(ap);
            return va_arg(ap, int);
        }
        static int after_named(int *side, long fixed, ...) {
            va_list ap;
            va_start(ap, ++*side);
            return fixed + va_arg(ap, int);
        }
        int main(void) {
            int side = 0;
            int a = first(7, 8);
            int b = after_named(&side, 20L, 6);
            printf("%d %d %d\n", a, b, side);
            return 0;
        }
    """, flags=flags, expected="7 26 0\n")


def test_va_start_after_hidden_pointer_and_wide_parameters(execute):
    execute("""
        #include <stdarg.h>
        struct pair { int first, second; };
        static struct pair capture(long long, double scale, ...) {
            va_list ap;
            va_start(ap);
            struct pair r;
            r.first = va_arg(ap, int);
            r.second = va_arg(ap, int);
            va_end(ap);
            return r;
        }
        int main(void) {
            struct pair r = capture(12345678910LL, 2.25, 5, 8);
            return r.first != 5 || r.second != 8;
        }
    """)


@pytest.mark.parametrize("flags", [(), ("--no-ast-optimize",)])
def test_explicit_octal_and_delimited_escapes(execute, flags):
    execute(r"""
        #include <stdio.h>
        #if 0O17U != 15 || '\o{101}' != 65 || '\x{42}' != 66
        #error incorrect preprocessor value
        #endif
        static const char text[] = "\x{41}2\o{103}7";
        int main(void) {
                if ('\x{41}' != 65 || '\o{102}' != 66)
                    return 1;
            printf("%s %u\n", text, 0o3'77u);
            return 0;
        }
    """, flags=flags, expected="A2C7 255\n")
