/* The C locale orders strings by unsigned byte values. */
#include <limits.h>
#include <locale.h>
#include <string.h>

struct lconv *localeconv(void) {
    static struct lconv values = {
        ".", "", "", "", "", "", "", "", "", "",
        CHAR_MAX, CHAR_MAX, CHAR_MAX, CHAR_MAX, CHAR_MAX, CHAR_MAX, CHAR_MAX,
        CHAR_MAX, CHAR_MAX, CHAR_MAX, CHAR_MAX, CHAR_MAX, CHAR_MAX, CHAR_MAX
    };
    return &values;
}

int strcoll(const char *a, const char *b) {
    return strcmp(a, b);
}

size_t strxfrm(char *dest, const char *src, size_t n) {
    size_t len = strlen(src);
    if (n) memcpy(dest, src, len < n ? len + 1 : n);
    return len;
}
