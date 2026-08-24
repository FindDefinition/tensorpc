"""Static parser for ADV global scripts.

Builds a name → binding map from imports and simple type aliases without
executing the script. Later annotation parsing can look up the root name of a
type expr (e.g. ``np`` in ``np.ndarray``) and copy the original statements onto
a symbol-group parse result so a ref can emit them in another flow.
"""
from __future__ import annotations

import ast
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import NoReturn


class GlobalScriptStaticError(ValueError):
    """lineno is 1-based ast lineno, or None if not applicable."""

    lineno: int | None

    def __init__(self, message: str, *, lineno: int | None = None):
        self.lineno = lineno
        if lineno is not None:
            super().__init__(f"line {lineno}: {message}")
        else:
            super().__init__(message)


@dataclass(frozen=True, kw_only=True)
class ImportBinding:
    name: str
    source: str
    module: str
    imported_name: str | None
    asname: str | None
    level: int


@dataclass(frozen=True, kw_only=True)
class TypeAliasBinding:
    name: str
    source: str
    value_src: str
    used_names: tuple[str, ...]


Binding = ImportBinding | TypeAliasBinding

_AstTypeAlias = getattr(ast, "TypeAlias", None)

_CONTROL_FLOW_TYPES: tuple[type[ast.stmt], ...] = (
    ast.If,
    ast.Try,
    ast.With,
    ast.AsyncWith,
    ast.For,
    ast.AsyncFor,
    ast.While,
    ast.Match,
)


def _error(message: str, node: ast.AST | None = None) -> NoReturn:
    lineno = getattr(node, "lineno", None) if node is not None else None
    raise GlobalScriptStaticError(message, lineno=lineno)


def _stmt_source(code: str, node: ast.AST) -> str:
    src = ast.get_source_segment(code, node)
    if src is None:
        return ast.unparse(node)
    return src


def _contains_import(node: ast.AST) -> bool:
    for child in ast.walk(node):
        if isinstance(child, (ast.Import, ast.ImportFrom)):
            return True
    return False


def _validate_type_expr(expr: ast.expr) -> None:
    if isinstance(expr, ast.Name):
        return
    if isinstance(expr, ast.Attribute):
        root = expr
        while isinstance(root, ast.Attribute):
            root = root.value
        if not isinstance(root, ast.Name):
            _error("attribute type expressions must start from a name", expr)
        return
    if isinstance(expr, ast.Subscript):
        _validate_type_expr(expr.value)
        _validate_type_expr(expr.slice)
        return
    if isinstance(expr, ast.BinOp):
        if not isinstance(expr.op, ast.BitOr):
            _error("only | is allowed as a binary operator in type expressions", expr)
        _validate_type_expr(expr.left)
        _validate_type_expr(expr.right)
        return
    if isinstance(expr, ast.Constant):
        return
    if isinstance(expr, ast.Tuple):
        for elt in expr.elts:
            _validate_type_expr(elt)
        return
    if isinstance(expr, ast.List):
        for elt in expr.elts:
            _validate_type_expr(elt)
        return
    if isinstance(expr, ast.Starred):
        _validate_type_expr(expr.value)
        return
    if isinstance(expr, ast.Slice):
        for part in (expr.lower, expr.upper, expr.step):
            if part is not None:
                _validate_type_expr(part)
        return
    if isinstance(expr, ast.UnaryOp):
        if isinstance(expr.op, ast.Not):
            _error("unary not is not a valid type expression", expr)
        if isinstance(expr.op, (ast.UAdd, ast.USub)):
            _validate_type_expr(expr.operand)
            return
        _error("unary operators are not allowed in type expressions", expr)
    if isinstance(expr, ast.Call):
        _error(
            "call expressions are not allowed in type aliases; "
            "define TypeVar/NewType in an external module and import it",
            expr,
        )
    if isinstance(expr, ast.IfExp):
        _error("conditional expressions are not allowed in type aliases", expr)
    if isinstance(expr, ast.BoolOp):
        _error(
            "boolean operators are not allowed in type aliases; use | for unions",
            expr,
        )
    _error(f"unsupported type expression ({type(expr).__name__})", expr)


def root_names_in_type_expr(expr: ast.expr) -> list[str]:
    """Root names in a type expression, stable order, de-duped.

    ``np.ndarray`` -> ``["np"]``.
    ``Optional[Device]`` -> ``["Optional", "Device"]``.
    ``list[int]`` -> ``["list", "int"]`` (include builtins; caller filters).
    ``int | None`` -> ``["int"]`` (None is Constant, not Name).
    ``Literal["cpu", "cuda"]`` -> ``["Literal"]``.
    ``Annotated[np.ndarray, "x"]`` -> ``["Annotated", "np"]``.
    """
    seen: set[str] = set()
    names: list[str] = []

    def add(name: str) -> None:
        if name not in seen:
            seen.add(name)
            names.append(name)

    def visit(node: ast.AST | None) -> None:
        if node is None:
            return
        if isinstance(node, ast.Name):
            add(node.id)
        elif isinstance(node, ast.Attribute):
            root = node
            while isinstance(root, ast.Attribute):
                root = root.value
            if isinstance(root, ast.Name):
                add(root.id)
        elif isinstance(node, ast.Subscript):
            visit(node.value)
            visit(node.slice)
        elif isinstance(node, ast.BinOp) and isinstance(node.op, ast.BitOr):
            visit(node.left)
            visit(node.right)
        elif isinstance(node, ast.Constant):
            return
        elif isinstance(node, (ast.Tuple, ast.List)):
            for elt in node.elts:
                visit(elt)
        elif isinstance(node, ast.Starred):
            visit(node.value)
        elif isinstance(node, ast.Slice):
            visit(node.lower)
            visit(node.upper)
            visit(node.step)
        elif isinstance(node, ast.UnaryOp):
            visit(node.operand)

    visit(expr)
    return names


def parse_type_expr(code: str) -> ast.expr:
    """Parse a type expression (eval mode) and return the expr node."""
    tree = ast.parse(code, mode="eval")
    assert isinstance(tree, ast.Expression)
    return tree.body


def _alias_used_names(name: str, value: ast.expr) -> tuple[str, ...]:
    return tuple(n for n in root_names_in_type_expr(value) if n != name)


@dataclass
class GlobalScriptNameMap:
    imports: dict[str, ImportBinding] = field(default_factory=dict)
    type_aliases: dict[str, TypeAliasBinding] = field(default_factory=dict)

    def resolve(self, name: str) -> Binding | None:
        """Alias takes precedence if both exist (should not happen if rebind is rejected)."""
        if name in self.type_aliases:
            return self.type_aliases[name]
        return self.imports.get(name)

    def collect_stmts_for_names(self, names: Iterable[str]) -> list[str]:
        """Return original source statements needed so ``names`` (and nested alias deps) exist
        in another module. Imports first (stable: first-seen order in the script), then
        type aliases in topological order (dependencies first; definition order among
        ready aliases). Deduplicate statements (one ``from typing import A, B``
        should appear once even if both A and B are requested).
        Unknown names are skipped here (the symbol-group layer will error); do not raise.
        """
        needed_imports: set[str] = set()
        needed_aliases: set[str] = set()
        visiting: set[str] = set()
        done: set[str] = set()
        stack: list[str] = []

        def walk(name: str) -> None:
            if name in visiting:
                cycle = " -> ".join([*stack, name])
                raise GlobalScriptStaticError(f"cyclic type alias: {cycle}")
            if name in done:
                return
            binding = self.resolve(name)
            if binding is None:
                done.add(name)
                return
            if isinstance(binding, ImportBinding):
                needed_imports.add(name)
                done.add(name)
                return
            visiting.add(name)
            stack.append(name)
            for dep in binding.used_names:
                walk(dep)
            stack.pop()
            visiting.remove(name)
            done.add(name)
            needed_aliases.add(name)

        for name in names:
            walk(name)

        stmts: list[str] = []
        seen_src: set[str] = set()
        for name, binding in self.imports.items():
            if name in needed_imports and binding.source not in seen_src:
                stmts.append(binding.source)
                seen_src.add(binding.source)
        remaining = [n for n in self.type_aliases if n in needed_aliases]
        remaining_set = set(remaining)
        while remaining:
            ready = [
                n for n in remaining
                if all(
                    dep not in remaining_set
                    for dep in self.type_aliases[n].used_names
                    if dep in needed_aliases
                )
            ]
            if not ready:
                cycle = " -> ".join(remaining)
                raise GlobalScriptStaticError(f"cyclic type alias: {cycle}")
            name = ready[0]
            remaining.remove(name)
            remaining_set.remove(name)
            src = self.type_aliases[name].source
            if src not in seen_src:
                stmts.append(src)
                seen_src.add(src)
        return stmts


def _check_unbound(name_map: GlobalScriptNameMap, name: str, node: ast.AST) -> None:
    if name in name_map.imports or name in name_map.type_aliases:
        _error(f"cannot rebind name {name!r}", node)


def parse_global_script_name_map(code: str) -> GlobalScriptNameMap:
    tree = ast.parse(code)
    name_map = GlobalScriptNameMap()
    for stmt in tree.body:
        _handle_stmt(code, stmt, name_map)
    return name_map


def _handle_stmt(code: str, stmt: ast.stmt, name_map: GlobalScriptNameMap) -> None:
    if isinstance(stmt, ast.Import):
        source = _stmt_source(code, stmt)
        for alias in stmt.names:
            local = alias.asname if alias.asname is not None else alias.name.split(".", 1)[0]
            _check_unbound(name_map, local, stmt)
            name_map.imports[local] = ImportBinding(
                name=local,
                source=source,
                module=alias.name,
                imported_name=None,
                asname=alias.asname,
                level=0,
            )
        return
    if isinstance(stmt, ast.ImportFrom):
        if stmt.level != 0:
            _error("relative imports are not allowed; they are not portable to a ref flow", stmt)
        if any(alias.name == "*" for alias in stmt.names):
            _error("star imports are not allowed", stmt)
        if stmt.module == "__future__":
            return
        source = _stmt_source(code, stmt)
        module = stmt.module if stmt.module is not None else ""
        for alias in stmt.names:
            local = alias.asname if alias.asname is not None else alias.name
            _check_unbound(name_map, local, stmt)
            name_map.imports[local] = ImportBinding(
                name=local,
                source=source,
                module=module,
                imported_name=alias.name,
                asname=alias.asname,
                level=0,
            )
        return
    if isinstance(stmt, ast.Pass):
        return
    if isinstance(stmt, ast.Expr):
        if isinstance(stmt.value, ast.Constant):
            return
        if isinstance(stmt.value, ast.Lambda):
            _error("lambda expressions are not allowed in global scripts", stmt)
        if isinstance(stmt.value, ast.NamedExpr):
            _error("walrus operator is not allowed in global scripts", stmt)
        _error("expression statements are not allowed except constants", stmt)
    if isinstance(stmt, ast.Assign):
        if len(stmt.targets) != 1:
            _error("multiple assignment targets are not allowed", stmt)
        target = stmt.targets[0]
        if not isinstance(target, ast.Name):
            _error("tuple unpacking / non-name assignment is not allowed", stmt)
        _check_unbound(name_map, target.id, stmt)
        _validate_type_expr(stmt.value)
        name_map.type_aliases[target.id] = TypeAliasBinding(
            name=target.id,
            source=_stmt_source(code, stmt),
            value_src=ast.unparse(stmt.value),
            used_names=_alias_used_names(target.id, stmt.value),
        )
        return
    if isinstance(stmt, ast.AnnAssign):
        if not isinstance(stmt.target, ast.Name):
            _error("annotated assignment target must be a simple name", stmt)
        if stmt.value is None:
            _error("annotated assignment without a value is not allowed", stmt)
        _check_unbound(name_map, stmt.target.id, stmt)
        _validate_type_expr(stmt.annotation)
        _validate_type_expr(stmt.value)
        used = list(_alias_used_names(stmt.target.id, stmt.value))
        for n in root_names_in_type_expr(stmt.annotation):
            if n != stmt.target.id and n not in used:
                used.append(n)
        name_map.type_aliases[stmt.target.id] = TypeAliasBinding(
            name=stmt.target.id,
            source=_stmt_source(code, stmt),
            value_src=ast.unparse(stmt.value),
            used_names=tuple(used),
        )
        return
    if _AstTypeAlias is not None and isinstance(stmt, _AstTypeAlias):
        target = stmt.name
        if not isinstance(target, ast.Name):
            _error("PEP 695 type alias name must be a simple name", stmt)
        type_params = getattr(stmt, "type_params", None) or ()
        if type_params:
            _error(
                "generic PEP 695 type aliases are not allowed; "
                "define them in an external module and import the name",
                stmt,
            )
        _check_unbound(name_map, target.id, stmt)
        _validate_type_expr(stmt.value)
        name_map.type_aliases[target.id] = TypeAliasBinding(
            name=target.id,
            source=_stmt_source(code, stmt),
            value_src=ast.unparse(stmt.value),
            used_names=_alias_used_names(target.id, stmt.value),
        )
        return
    if isinstance(stmt, _CONTROL_FLOW_TYPES):
        if _contains_import(stmt):
            _error(
                "conditional imports are not allowed; "
                "import an alias from an external file instead",
                stmt,
            )
        _error("control-flow statements are not allowed in global scripts", stmt)
    _error(f"{type(stmt).__name__} is not allowed in global scripts", stmt)
