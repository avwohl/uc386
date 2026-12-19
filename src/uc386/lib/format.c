/* Convert a binary64 value to exact decimal digits before rounding.
   A finite value has at most 767 significant decimal digits. */
#include <stdio.h>

static int __uc_decimal(unsigned short *bits, char *digits, int *exponent) {
    unsigned int parts[200];
    int size = 1, n = 0;
    int power = (bits[3] >> 4) & 2047;
    bits[3] &= 15;
    if (power) bits[3] |= 16;
    else power = 1;
    power -= 1075;
    *exponent = power < 0 ? power : 0;
    parts[0] = 0;
    /* Read the four words, then multiply by powers of 2 or 5.
       Base 10000 keeps each product within an unsigned int. */
    int word = 4;
    while (word || power) {
        unsigned int carry = 0, factor = 1;
        if (word) {
            carry = bits[--word];
            factor = 65536;
        } else if (power > 0) {
            int shift = power > 16 ? 16 : power;
            factor <<= shift;
            power -= shift;
        } else {
            while (power < 0 && factor < 10000) {
                factor *= 5;
                ++power;
            }
        }
        for (int i = 0; i < size; ++i) {
            unsigned int v = parts[i] * factor + carry;
            parts[i] = v % 10000U;
            carry = v / 10000U;
        }
        while (carry) {
            parts[size++] = carry % 10000U;
            carry /= 10000U;
        }
    }
    while (size) {
        unsigned int v = parts[--size];
        for (unsigned int d = 1000; d; d /= 10) {
            if (n || v >= d) digits[n++] = '0' + v / d;
            v %= d;
        }
    }
    *exponent += n - 1;
    return n;
}

/* Round ties to the nearest even digit. Omit trailing zeros. */
static int __uc_round_digits(char *digits, int n, int keep, int *exp) {
    while (n && digits[n - 1] == '0') --n;
    if (keep < 0) n = 0;
    if (keep >= 0 && keep < n) {
        int up = digits[keep] > '5' ||
            (digits[keep] == '5' && (keep + 1 < n || (keep && (digits[keep - 1] & 1))));
        n = keep;
        if (up) {
            while (n && digits[n - 1] == '9') --n;
            if (n) ++digits[n - 1];
            else {
                ++*exp;
                digits[n++] = '1';
            }
        }
    }
    while (n && digits[n - 1] == '0') --n;
    if (!n) {
        digits[n++] = '0';
        *exp = 0;
    }
    return n;
}

int __uc_format_float(double value, int code, int precision, int width, int flags) {
    union { double d; unsigned short w[4]; } u;
    u.d = value;
    int sign = u.w[3] >> 15;
    int upper = code < 'a';
    int left = flags & 2, zero = flags & 1;
    int exp = 0, n = 1, before = 1, suffix = 0;
    int scientific = 0;
    char digits[800];
    digits[0] = '0';
    u.w[3] &= 32767;
    int special = u.w[3] >= 32752;
    if (special) {
        int nan = (u.w[3] & 15) || u.w[2] || u.w[1] || u.w[0];
        const char *s = nan ? (upper ? "NAN" : "nan") : (upper ? "INF" : "inf");
        for (int i = 0; i < 3; ++i) digits[i] = s[i];
        n = before = 3;
        precision = zero = 0;
    } else {
        if (u.w[0] || u.w[1] || u.w[2] || u.w[3])
            n = __uc_decimal(u.w, digits, &exp);
        if (precision < 0) precision = 6;
        code |= 32;
        if (code == 'g' && !precision) precision = 1;
        int keep = precision;
        if (keep < 1000 && code != 'g') keep += 1 + (code == 'f' ? exp : 0);
        n = __uc_round_digits(digits, n, keep, &exp);
        scientific = code == 'e' || (code == 'g' && (exp < -4 || exp >= precision));
        if (scientific) suffix = (exp < -99 || exp > 99) ? 5 : 4;
        else before = exp + 1;
        if (code == 'g') precision = n > before ? n - before : 0;
    }
    int body = (before > 0 ? before : 1) + (precision > 0) + precision + suffix + sign;
    int pad = width > body ? width - body : 0;
    if (!left && !zero) for (int i = 0; i < pad; ++i) putchar(' ');
    if (sign) putchar('-');
    if (!left && zero) for (int i = 0; i < pad; ++i) putchar('0');
    if (before <= 0) putchar('0');
    for (int i = 0; i < before; ++i) putchar(i < n ? digits[i] : '0');
    if (precision) putchar('.');
    for (int i = 0; i < precision; ++i) {
        int pos = before + i;
        putchar(pos >= 0 && pos < n ? digits[pos] : '0');
    }
    if (scientific) {
        putchar(upper ? 'E' : 'e');
        putchar(exp < 0 ? '-' : '+');
        if (exp < 0) exp = -exp;
        if (exp >= 100) putchar('0' + exp / 100);
        putchar('0' + exp / 10 % 10);
        putchar('0' + exp % 10);
    }
    if (left) for (int i = 0; i < pad; ++i) putchar(' ');
    return body + pad;
}
