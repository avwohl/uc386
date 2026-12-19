#include <string.h>

char *strtok(char *s, const char *delimiters) {
    static char *next;
    if (!s) s = next;
    if (!s) return NULL;
    while (*s && strchr(delimiters, *s)) ++s;
    char *start = s;
    while (*s && !strchr(delimiters, *s)) ++s;
    next = NULL;
    if (s == start) return NULL;
    if (*s) {
        *s = 0;
        next = s + 1;
    }
    return start;
}
