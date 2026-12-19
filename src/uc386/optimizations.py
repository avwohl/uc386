"""Supply flat-32 types and instruction costs to the shared C passes."""

from dataclasses import dataclass
from types import SimpleNamespace

from uc_core import ast, ast_legacy as lt, codegen_helpers as cg, passes
from uc_core.address_reuse import AddressReuse, _unsafe
from uc_core.ast_ops import PassTypes, _integer
from uc_core.known_args import walk
from uc_core.licm import LoopMotion
from uc_core.ranges import IntegerRanges
from uc_core.type_config import WATCOM_FLAT32

from .codegen import _FuncCtx, _to_legacy_type, CodegenError

LOCAL = frozenset({"licm", "address-reuse", "range-div", "loop-ir"})
CONTROLS = passes.PASSES | LOCAL


@dataclass
class Symbol:
    name: str
    sym_type: object
    is_param: bool = False
    is_static: bool = False
    is_global: bool = False


def resolved(t):
    if isinstance(t, lt.PointerType):
        return cg.ResolvedType(kind="pointer", pointee=resolved(t.base_type))
    if isinstance(t, lt.BasicType):
        return cg.ResolvedType(kind="basic", name=t.name, is_signed=t.is_signed)
    return None


class Context(IntegerRanges):
    """Use the same expression types as the 386 instruction selector."""

    type_config = WATCOM_FLAT32
    ast_types = PassTypes(_to_legacy_type, resolved, Symbol, cg.resolve_type_from_decl,
                           cg.iter_var_decls)
    enable_chain_store = square_step = string_length = False
    range_debug = enable_char_ranges = False
    _const_int_operand = staticmethod(_integer)
    _resolve_typename = staticmethod(_to_legacy_type)

    def __init__(self, gen):
        self.gen = gen
        self._vol = gen.volatility
        self._type_size = gen._size_of
        self._is_float_type = gen._is_float_type
        self.ctx = SimpleNamespace(locals={}, globals={}, typedefs={},
                                   function_names=set(gen._func_return_types))
        self.ctx.lookup = lambda name: self.ctx.locals.get(name)
        self.frame = _FuncCtx()

    def _get_expr_type(self, e):
        self.frame.slots[0] = dict.fromkeys(self.ctx.locals, -4)
        self.frame.types[0] = {k: v.sym_type for k, v in self.ctx.locals.items()}
        try:
            return self.gen._type_of(e, self.frame)
        except CodegenError:
            return None

    def note_hoisted(self, items, loop):
        # uc386 allocates the new locals in its normal frame walk.
        pass

    def quotient(self, expr, ctx):
        """Use a shift only for a proven nonnegative 32-bit dividend."""
        if not isinstance(expr.left, ast.Identifier) or not isinstance(expr.right, ast.IntLiteral):
            return None
        name = expr.left.name.text
        if (not ctx.has_local(name) or name in ctx.local_static_labels
                or name in ctx.local_captures or self.gen._is_extern_redirect(name, ctx)
                or self._range_aborted):
            return None
        t = ctx.lookup_type(name)
        divisor = _integer(expr.right)
        if (not isinstance(t, lt.BasicType) or t.name != "int" or t.is_signed is False
                or t.is_volatile or divisor < 2 or divisor > self.type_config.int_max
                or divisor & (divisor - 1)):
            return None
        self.ctx.locals[name] = Symbol(name, t, is_param=ctx.lookup(name) > 0)
        limits = self._ival(expr.left)
        if limits and limits[0] >= 0:
            return divisor.bit_length() - 1
        return None


class Motion(LoopMotion):
    """Prefer an invariant multiply to an extra load of a simple expression."""

    min_cost = 3
    max_hoists = None
    debug = False
    unary_cost = 1

    @staticmethod
    def width_cost(size):
        return 1

    @staticmethod
    def binary_cost(op, factor, left, right):
        if op in ("<<", ">>") and (right is None or not 0 <= right < 32):
            return None
        return 3 if op == "*" else 1


class Addresses(AddressReuse):
    """The 386 can scale an index by one, two, four or eight in one address."""

    branch_weight = loop_weight = 1
    register_temp = mem_ok = debug = False
    min_gain = 1

    def gen_allows(self):
        return True

    def addr_cost(self, base, index, size):
        return 1 + (size not in (1, 2, 4, 8)) + isinstance(index, ast.BinaryOp)

    def gain_of(self, members):
        # Require two uses in one block. Do not move an address across a branch.
        if any(o.bd != depth or o.off for _, (_, depth), o in members):
            return 0
        return (len(members) - 1) * members[0][2].cost - 1


def prepare(gen, fn, ctx):
    """Run the selected analyses before the frame walk assigns local slots."""
    if _unsafe(fn.body):
        return
    names = set()
    for n in walk(fn.body):
        if isinstance(n, (ast.Member, ast.ArrowMember, ast.GenericSelection,
                          ast.TypeofExpr, ast.TypeofUnqualExpr)):
            return
        if isinstance(n, ast.Declarator):
            name = n.name.text
            if name in names or name.startswith(("__acse", "__licm")):
                return
            names.add(name)
    for control, cls in (("address-reuse", Addresses), ("licm", Motion)):
        if control in gen.local_passes:
            analysis = cls(Context(gen), fn, {"n": 0})
            analysis.run()
    if "range-div" in gen.local_passes:
        ctx.ranges = Context(gen)
        ctx.ranges._range_facts(fn)
