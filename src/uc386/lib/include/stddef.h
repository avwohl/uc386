/* stddef.h - Standard definitions
 *
 * size_t and ptrdiff_t follow the target's pointer width (__SIZEOF_POINTER__),
 * not the C int width, so --int=32 with --ptr=16 still gives a 16-bit size_t.
 */
#ifndef _STDDEF_H
#define _STDDEF_H

/* size_t / ptrdiff_t track the pointer width. Separate guards
 * because <time.h> and <stdlib.h> also typedef size_t under
 * _SIZE_T_DEFINED but DON'T typedef ptrdiff_t — if either of
 * those was included first, stddef.h's `#ifndef _SIZE_T_DEFINED`
 * block would skip and ptrdiff_t would never be declared. */
#ifndef _SIZE_T_DEFINED
#define _SIZE_T_DEFINED
#if __SIZEOF_POINTER__ == __SIZEOF_INT__
typedef unsigned int size_t;
#elif __SIZEOF_POINTER__ == __SIZEOF_LONG__
typedef unsigned long size_t;
#elif __SIZEOF_POINTER__ == __SIZEOF_SHORT__
typedef unsigned short size_t;
#endif
#endif

#ifndef _PTRDIFF_T_DEFINED
#define _PTRDIFF_T_DEFINED
#if __SIZEOF_POINTER__ == __SIZEOF_INT__
typedef int ptrdiff_t;
#elif __SIZEOF_POINTER__ == __SIZEOF_LONG__
typedef long ptrdiff_t;
#elif __SIZEOF_POINTER__ == __SIZEOF_SHORT__
typedef short ptrdiff_t;
#endif
#endif

/* NULL pointer constant */
#ifndef NULL
#define NULL ((void *)0)
#endif

/* wchar_t — wide character type. Use the compiler's predefined
 * `__WCHAR_TYPE__` so the in-band `L'x'` lexer width matches. */
#ifndef _WCHAR_T_DEFINED
#define _WCHAR_T_DEFINED
typedef __WCHAR_TYPE__ wchar_t;
#endif

typedef typeof(nullptr) nullptr_t;

/* Maximum alignment type on the flat 386 target. */
typedef long double max_align_t;

/* Offset of member in struct */
#define offsetof(type, member) ((size_t)&((type *)0)->member)

#endif /* _STDDEF_H */
