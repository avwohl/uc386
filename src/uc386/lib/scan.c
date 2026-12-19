/* Formatted input for a byte stream or a string. Keep one byte for
   lookahead. Only count the bytes that the conversion consumes. */
#include <stdio.h>
#include <stdarg.h>
#include <ctype.h>
#include <string.h>

struct __uc_input {
    FILE *file;
    const unsigned char *text;
    int held;
    int count;
    int left;
};

static int __uc_peek(struct __uc_input *in) {
    if (!in->left) return EOF;
    if (in->held == -2) {
        if (in->file) in->held = fgetc(in->file);
        else if (*in->text) in->held = *in->text;
        else in->held = EOF;
    }
    return in->held;
}

static int __uc_take(struct __uc_input *in) {
    int c = __uc_peek(in);
    if (c != EOF) {
        if (!in->file) ++in->text;
        ++in->count;
        --in->left;
        in->held = -2;
    }
    return c;
}

static void __uc_space(struct __uc_input *in) {
    while (isspace(__uc_peek(in))) __uc_take(in);
}

static int __uc_digit(int c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return 16;
}

static int __uc_sign(struct __uc_input *in) {
    int c = __uc_peek(in);
    if (c == '+' || c == '-') __uc_take(in);
    return c == '-';
}

static void __uc_store_num(void *dest, int length, unsigned long long value) {
    if (length == 2) *(unsigned long long *)dest = value;
    else if (length == -2) *(unsigned char *)dest = value;
    else if (length == -1) *(unsigned short *)dest = value;
    else *(unsigned int *)dest = value;
}

static int __uc_integer(struct __uc_input *in, int code, void *dest, int length) {
    int negative = __uc_sign(in);
    int radix = 10;
    int seen = 0;
    if (code == 'o') radix = 8;
    if (code == 'b') radix = 2;
    if (code == 'x' || code == 'X' || code == 'p') radix = 16;
    if (__uc_peek(in) == '0') {
        __uc_take(in);
        seen = 1;
        int c = __uc_peek(in);
        if ((code == 'i' || radix == 16) && (c == 'x' || c == 'X')) {
            __uc_take(in);
            radix = 16;
            seen = 0;
        } else if ((code == 'i' || radix == 2) && (c == 'b' || c == 'B')) {
            __uc_take(in);
            radix = 2;
            seen = 0;
        } else if (code == 'i') radix = 8;
    }
    unsigned long long value = 0;
    int digit;
    while ((digit = __uc_digit(__uc_peek(in))) < radix) {
        value = value * radix + digit;
        seen = 1;
        __uc_take(in);
    }
    if (seen && dest) {
        if (negative) value = 0ULL - value;
        __uc_store_num(dest, length, value);
    }
    return seen;
}

static int __uc_match_word(struct __uc_input *in, const char *s) {
    while (*s) {
        if ((__uc_peek(in) | 32) != *s++) return 0;
        __uc_take(in);
    }
    return 1;
}

static void __uc_store_float(void *dest, int length, double value) {
    if (!dest) return;
    if (length) *(double *)dest = value;
    else *(float *)dest = (float)value;
}

static int __uc_float(struct __uc_input *in, void *dest, int length) {
    int negative = __uc_sign(in);
    int seen = 0, point = 0, scale = 0, radix = 10;
    int initial = __uc_peek(in) | 32;
    if (initial == 'i' || initial == 'n') {
        union { unsigned int words[2]; double value; } special;
        special.words[0] = 0;
        if (initial == 'i') {
            if (!__uc_match_word(in, "inf")) return 0;
            if ((__uc_peek(in) | 32) == 'i' && !__uc_match_word(in, "inity")) return 0;
            special.words[1] = 0x7ff00000U;
        } else {
            if (!__uc_match_word(in, "nan")) return 0;
            if (__uc_peek(in) == '(') {
                __uc_take(in);
                while (isalnum(__uc_peek(in)) || __uc_peek(in) == '_') __uc_take(in);
                if (__uc_peek(in) != ')') return 0;
                __uc_take(in);
            }
            special.words[1] = 0x7ff80000U;
        }
        if (negative) special.words[1] |= 0x80000000U;
        __uc_store_float(dest, length, special.value);
        return 1;
    }
    double value = 0.0;
    if (__uc_peek(in) == '0') {
        __uc_take(in);
        seen = 1;
        if (__uc_peek(in) == 'x' || __uc_peek(in) == 'X') {
            __uc_take(in);
            radix = 16;
            seen = 0;
        }
    }
    for (;;) {
        int c = __uc_peek(in);
        if (c == '.' && !point) point = 1;
        else {
            int digit = __uc_digit(c);
            if (digit >= radix) break;
            seen = 1;
            if (value < 1e18) value = value * radix + digit;
            else ++scale;
            if (point) --scale;
        }
        __uc_take(in);
    }
    if (!seen) return 0;
    int letter = __uc_peek(in) | 32;
    if (radix == 16) scale *= 4;
    if (letter == (radix == 16 ? 'p' : 'e')) {
        __uc_take(in);
        int minus = __uc_sign(in);
        int exponent = 0;
        if (__uc_digit(__uc_peek(in)) >= 10) return 0;
        while (__uc_digit(__uc_peek(in)) < 10) {
            int d = __uc_take(in) - '0';
            if (exponent < 100000) exponent = 10 * exponent + d;
        }
        scale += minus ? -exponent : exponent;
    }
    if (dest) {
        double factor = radix == 16 ? 2.0 : 10.0;
        if (scale < -1200) value = 0.0;
        while (value != 0.0 && scale < 0) { value /= factor; ++scale; }
        if (scale > 1100) scale = 1100;
        while (value != 0.0 && scale > 0) { value *= factor; --scale; }
        if (negative) value = -value;
        __uc_store_float(dest, length, value);
    }
    return 1;
}

static int __uc_in_set(int c, const char *begin, const char *end) {
    int invert = *begin == '^';
    if (invert) ++begin;
    while (begin < end) {
        unsigned char lo = *begin++;
        unsigned char hi = lo;
        if (begin + 1 < end && *begin == '-') {
            hi = begin[1];
            begin += 2;
        }
        if (lo <= c && c <= hi) return !invert;
    }
    return invert;
}

static int __uc_scan(FILE *file, const char *text, const char *fmt, va_list args) {
    struct __uc_input state;
    struct __uc_input *in = &state;
    in->file = file;
    in->text = (const unsigned char *)text;
    in->held = -2;
    in->count = 0;
    int matches = 0, converted = 0, input_error = 0;
    while (*fmt) {
        in->left = 2147483647;
        int code = (unsigned char)*fmt++;
        if (isspace(code)) {
            __uc_space(in);
            continue;
        }
        if (code != '%' || *fmt == '%') {
            if (code == '%') ++fmt;
            if (__uc_peek(in) != code) { input_error = in->held == EOF; break; }
            __uc_take(in);
            continue;
        }
        int skip = *fmt == '*';
        if (skip) ++fmt;
        int width = 0;
        while (*fmt >= '0' && *fmt <= '9') {
            if (width < 214748364) width = width * 10 + (*fmt - '0');
            ++fmt;
        }
        int length = 0;
        if (*fmt == 'h') {
            ++fmt;
            length = -1;
            if (*fmt == 'h') { ++fmt; length = -2; }
        } else if (*fmt == 'l') {
            ++fmt;
            length = 1;
            if (*fmt == 'l') { ++fmt; length = 2; }
        } else if (*fmt == 'j') { ++fmt; length = 2; }
        else if (*fmt == 'L') { ++fmt; length = 1; }
        else if (*fmt == 'z' || *fmt == 't') ++fmt;
        if (!*fmt) break;
        code = *fmt++;
        void *dest = NULL;
        if (!skip) dest = va_arg(args, void *);
        if (code == 'n') {
            if (dest) __uc_store_num(dest, length, in->count);
            ++converted;
            continue;
        }
        if (code != 'c' && code != '[') __uc_space(in);
        if (__uc_peek(in) == EOF) { input_error = 1; break; }
        if (width) in->left = width;
        if (strchr("diuoxXbp", code)) {
            if (!__uc_integer(in, code, dest, length)) break;
        } else if (strchr("fFeEgGaA", code)) {
            if (!__uc_float(in, dest, length)) break;
        } else if (code == 's' || code == 'c' || code == '[') {
            if (length) break;
            const char *begin = fmt;
            if (code == '[') {
                if (*fmt == '^') ++fmt;
                if (*fmt == ']') ++fmt;
                while (*fmt && *fmt != ']') ++fmt;
                if (!*fmt) break;
            }
            if (code == 'c' && !width) in->left = 1;
            int count = 0;
            char *s = dest;
            int c;
            while ((c = __uc_peek(in)) != EOF) {
                if (code == 's' && isspace(c)) break;
                if (code == '[' && !__uc_in_set(c, begin, fmt)) break;
                if (s) s[count] = c;
                ++count;
                __uc_take(in);
            }
            if (!count || (code == 'c' && in->left)) {
                input_error = in->held == EOF;
                break;
            }
            if (s && code != 'c') s[count] = 0;
            if (code == '[') ++fmt;
        } else break;
        if (!skip) ++matches;
        ++converted;
    }
    if (file && in->held >= 0) ungetc(in->held, file);
    if (!converted && input_error) return EOF;
    return matches;
}

int vfscanf(FILE *file, const char *fmt, va_list args) {
    return __uc_scan(file, NULL, fmt, args);
}
int vscanf(const char *fmt, va_list args) {
    return __uc_scan(stdin, NULL, fmt, args);
}
int vsscanf(const char *text, const char *fmt, va_list args) {
    return __uc_scan(NULL, text, fmt, args);
}
int fscanf(FILE *file, const char *fmt, ...) {
    va_list args;
    va_start(args, fmt);
    int n = vfscanf(file, fmt, args);
    va_end(args);
    return n;
}
int scanf(const char *fmt, ...) {
    va_list args;
    va_start(args, fmt);
    int n = vscanf(fmt, args);
    va_end(args);
    return n;
}
int sscanf(const char *text, const char *fmt, ...) {
    va_list args;
    va_start(args, fmt);
    int n = vsscanf(text, fmt, args);
    va_end(args);
    return n;
}
