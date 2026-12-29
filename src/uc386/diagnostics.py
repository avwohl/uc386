"""Report integer constants against the DOS data model before AST folding."""

from collections import ChainMap
from dataclasses import replace
import sys

from uc_core import ast, ast_legacy as lt, codegen_helpers as ch, integer_types
from uc_core._const import int_value
from uc_core.volatility import children


def _element(t):
    if t and t.kind == "array":
        return t.element
    if t and t.kind == "pointer":
        return t.pointee
    return None


class _IntegerChecks:
    def __init__(self, path, pp, config, strict):
        self.path = path
        self.pp = pp
        self.config = config
        self.strict = strict
        self.errors = 0
        self.names = ChainMap()
        self.typedefs = ChainMap()
        self.tags = ChainMap()
        self.result = None

    def report(self, token, message, *, error):
        path, line = self.path, token.line
        if self.pp and 0 < line <= len(self.pp.line_map):
            path, line = self.pp.line_map[token.line - 1]
            for col, file, number in reversed(self.pp.line_breaks.get(token.line - 1, ())):
                if token.column - 1 >= col:
                    path, line = file, number
                    break
        self.errors += error
        prefix = "uc386: error: " if error else "uc386: "
        level = "" if error else "warning: "
        print(f"{prefix}{path}:{line}: {level}{message}", file=sys.stderr)

    def members(self, t):
        if not t or t.kind != "struct":
            return
        if not t.members and t.name:
            t = self.tags.get(t.name, t)
        for name, field, width in t.members:
            if width is not None:
                if not name:
                    continue
                if isinstance(width, ast.IntLiteral):
                    field = replace(field, bit_width=int_value(width))
            yield name, field

    def destination(self, expr):
        """Only use a destination when the declaration determines its type."""
        if isinstance(expr, ast.Identifier):
            return self.names.get(expr.name.text)
        if isinstance(expr, ast.UnaryOp) and expr.op.text == "*":
            return _element(self.destination(expr.operand))
        if isinstance(expr, ast.Index):
            return _element(self.destination(expr.array)) or _element(self.destination(expr.index))
        if isinstance(expr, (ast.Member, ast.ArrowMember)):
            t = self.destination(expr.obj)
            if isinstance(expr, ast.ArrowMember):
                t = _element(t)
            return dict(self.members(t)).get(expr.member.text)
        return None

    def initializer(self, t, items):
        if t.kind not in ("struct", "array"):
            if len(items) == 1:
                self.conversion(t, items[0])
            return
        fields = list(self.members(t))
        index = 0
        for item in items:
            if isinstance(item, ast.DesignatedInit):
                dest = t
                for step in item.designators:
                    if isinstance(step, ast.FieldDesignator):
                        name = step.field.text
                        if dest is t:
                            index = next((i for i, (n, _) in enumerate(fields)
                                          if n == name), len(fields))
                        dest = dict(self.members(dest)).get(name)
                    else:
                        dest = _element(dest)
                if len(item.designators) > 1:
                    index = len(fields)
                item = item.value
            elif t.kind == "array":
                dest = t.element
            elif index < len(fields):
                dest = fields[index][1]
            else:
                continue
            self.conversion(dest, item)
            # With omitted braces the next item can still belong to the
            # same member. Resume checking at the next designator.
            if t.is_union or (dest and dest.kind in ("struct", "array")
                              and not isinstance(item, ast.InitializerList)):
                index = len(fields)
            else:
                index += 1

    def conversion(self, t, expr):
        if not t or expr is None:
            return
        if isinstance(expr, ast.InitializerList):
            self.initializer(t, expr.values or ())
            return
        if t.kind != "basic" or t.name not in (
                "char", "short", "int", "long", "long long", "bool", "_Bool"):
            return
        negative = False
        while isinstance(expr, ast.UnaryOp) and expr.op.text in ("+", "-"):
            negative ^= expr.op.text == "-"
            expr = expr.operand
        if not isinstance(expr, ast.IntLiteral):
            return
        source = integer_types.classify(expr, self.config)
        if source is None:
            return  # The literal itself gets an error in visit().
        value, name, signed = source
        if negative:
            value = -value
            if not signed:
                value %= 1 << (8 * self.config.sizeof_basic(name))
        if t.name in ("bool", "_Bool"):
            converted = int(value != 0)
            description = "bool"
        else:
            width = 8 * self.config.sizeof_basic(t.name)
            bits = min(t.bit_width or width, width)
            modulus = 1 << bits
            converted = value % modulus
            if t.is_signed is not False and converted >= modulus // 2:
                converted -= modulus
            prefix = "unsigned " if t.is_signed is False else ""
            description = f"{bits}-bit {prefix}{t.name}"
        if converted != value:
            self.report(expr.value, f"implicit conversion to {description} changes "
                        f"{value} to {converted} [-Wconstant-conversion]", error=self.strict)

    def visit(self, node):
        if isinstance(node, ast.IntLiteral):
            if integer_types.classify(node, self.config) is None:
                self.report(node.value, "integer literal is too large for the target", error=True)
            return
        scoped = isinstance(node, (ast.FunctionDef, ast.CompoundStmt, ast.ForStmt))
        if isinstance(node, ast.FunctionDef):
            name, fn = ch.resolve_type_from_decl(node.decl_specs, node.declarator)
            self.names[name] = fn
        if scoped:
            self.names = self.names.new_child()
            self.typedefs = self.typedefs.new_child()
            self.tags = self.tags.new_child()
        if isinstance(node, ast.FunctionDef):
            old_result, self.result = self.result, fn.return_type
            for p in ch.function_params(node):
                if isinstance(p, ast.ParamDecl):
                    name, t = ch.resolve_type_from_decl(p.decl_specs, p.declarator)
                    self.names[name] = t
        elif isinstance(node, ast.Declaration):
            for spec in node.decl_specs:
                if isinstance(spec, ast.StructDef):
                    self.tags[spec.name.text] = ch.resolve_base_type([spec])
            typedef = ch.decl_storage_class(node.decl_specs) == "typedef"
            for name, t, init, _ in ch.iter_var_decls(node):
                if typedef:
                    self.typedefs[name] = t
                else:
                    self.names[name] = t
                    self.conversion(t, init)
        elif isinstance(node, ast.BinaryOp) and node.op.text == "=":
            self.conversion(self.destination(node.left), node.right)
        elif isinstance(node, ast.ReturnStmtValue):
            self.conversion(self.result, node.value)
        elif isinstance(node, ast.Call):
            fn = self.destination(node.func)
            if fn and fn.kind == "pointer":
                fn = fn.pointee
            if fn and fn.kind == "function":
                for t, arg in zip(fn.param_types, node.args):
                    self.conversion(t, arg)
        elif isinstance(node, ast.CompoundLiteral):
            # uc_core converts compound literal type names to legacy types.
            t = node.target_type
            if isinstance(t, lt.BasicType):
                target = self.typedefs.get(t.name) or ch.ResolvedType(
                    "basic", name=t.name, is_signed=t.is_signed)
                self.initializer(target, node.items)
            elif isinstance(t, lt.StructType) and t.name in self.tags:
                self.initializer(self.tags[t.name], node.items)
        for child in children(node, skip_params=False):
            self.visit(child)
        if isinstance(node, ast.FunctionDef):
            self.result = old_result
        if scoped:
            self.names = self.names.parents
            self.typedefs = self.typedefs.parents
            self.tags = self.tags.parents


def check_integers(unit, path, pp, config, strict):
    checks = _IntegerChecks(path, pp, config, strict)
    with ch.typedef_resolver_scope(lambda name: checks.typedefs.get(name)):
        checks.visit(unit)
    return checks.errors
