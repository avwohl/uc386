"""Compile the C parts of the DOS library separately from the user program."""

from functools import lru_cache
from pathlib import Path
import re

from uc_core.frontend import parse
from uc_core.preprocessor import Preprocessor

from .codegen import CodeGenerator


_PARTS = {
    "format": {"__uc_format_float"},
    "scan": {"scanf", "fscanf", "sscanf", "vscanf", "vfscanf", "vsscanf"},
    "token": {"strtok"},
    "locale": {"localeconv", "strcoll", "strxfrm"},
    "math_extra": {
        "fmin", "fmax", "cbrt", "sinf", "cosf", "tanf", "asinf", "acosf", "atanf",
        "atan2f", "sinhf", "coshf", "tanhf", "asinhf", "acoshf", "atanhf",
        "sqrtf", "cbrtf", "powf", "fabsf", "floorf", "ceilf", "truncf", "expf",
        "expm1f", "logf", "log2f", "log10f", "fminf", "fmaxf", "fmodf", "ldexpf",
    },
    "calendar": {"time", "gmtime", "localtime", "mktime", "difftime",
                 "asctime", "ctime", "strftime"},
}
C_SYMBOLS = set().union(*_PARTS.values())


@lru_cache(maxsize=len(_PARTS))
def _compile(name: str) -> str:
    from .main import target_predefines

    path = Path(__file__).parent / "lib" / (name + ".c")
    pp = Preprocessor([str(path.parent / "include")], target_predefines=target_predefines())
    source = pp.preprocess(path.read_text(), str(path))
    unit = parse(source, str(path))
    # The caller optimizes the combined assembly after it selects the routines.
    return CodeGenerator(name, peephole=False, library=True).generate(unit)


_PRINT = re.compile(r"\b(?:_printf|_fprintf|___builtin_printf|___builtin_fprintf)\b")


def _direct_print_only(text: str, count: int) -> bool:
    """Check the assembler references against the calls that the compiler saw."""
    if not count:
        return False
    for line in text.splitlines():
        if "printf" not in line:
            continue
        code = line.partition(";")[0].strip()
        if not _PRINT.search(code) or code.startswith("extern "):
            continue
        fields = code.split()
        if len(fields) != 2 or fields[0] != "call" or not _PRINT.fullmatch(fields[1]):
            return False
        count -= 1
    return count == 0


def library_text(assembly: str, user_text: str, seeds: set[str], defined: set[str],
                 selective: bool, integer_print_calls: int) -> str:
    requested = {s[1:] for s in seeds} - defined
    if requested & {"vprintf", "vfprintf", "printf_legacy", "printf_legacy_va"}:
        requested.add("__uc_format_float")
    elif requested & {"printf", "fprintf", "__builtin_printf", "__builtin_fprintf"}:
        # A valid floating conversion needs a double argument. Keep all
        # conversions for indirect calls and for assembly without type data.
        if selective and _direct_print_only(user_text, integer_print_calls):
            start = assembly.index(".float_formats:")
            end = assembly.index(".unknown_format:", start)
            assembly = assembly[:start] + assembly[end:]
        else:
            requested.add("__uc_format_float")
    return assembly + "".join(
        "\n" + _compile(name) for name, symbols in _PARTS.items()
        if not selective or requested & symbols
    )
