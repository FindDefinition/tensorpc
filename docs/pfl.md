# PFL (Python Frontend Language)

PFL is a statically typed subset of Python. You write ordinary Python functions; the parser turns them into a PFL AST that backends can compile (most often JavaScript for DataModel / frontend handlers) or interpret (`PFLAsyncRunner`, `pflpath.search`).

Installing TensorPC also installs the `pflang` compiler from PyPI (version
0.1.0 or later). To work on both projects locally, install the sibling
checkout with `python -m pip install -e ../pflang`.
Existing imports such as `from tensorpc.core import pfl` use that compiler.
TensorPC registers its JS, Motion Canvas, NumPy, Perfetto and path bindings
from `tensorpc/core/pfl_extensions`. Both import paths share one registry.

Run `python -m pytest -q test/pfl test/apps/adv test/pfl_extensions` to check
the compiler integration.

## Why it exists

Frontend bindings and some compilers need logic that is:

- readable as Python next to dataclasses and UI models
- typed enough to generate JS / other backends without a full Python runtime
- small: expressions, assignments, `if` / `for` / `while`, calls, dataclasses

It is **not** a general Python compiler. Unsupported syntax fails at parse time with a Python-style diagnostic (`PFLAstParseError`).

## Typing rules

- Types come from annotations, literals, and inference. There is no duck typing.
- **Unions are not supported** except:
  - `T | None` (optional) and `T | Undefined`
  - union **only on function arguments** in some cases
- `int` and `float` both map to PFL `number`.
- Empty `[]` / `{}` need a contextual type (annotation, parameter, or `allow_dynamic_container_literal`).
- Variables keep one type. Reassigning a different type requires `allow_var_type_override`.
- `isinstance` is compile-time (no runtime union dispatch).

Optional narrowing (`x is not None`, `and` / `or` short-circuit, `not`, `while`, assignment) is enabled on the JS backend via `PFLParseConfig.allow_remove_optional_based_on_cond`. After a write to a path, descendant refinements are invalidated. See `test/pfl/test_type_narrowing.py`.

## Supported Python (typical)

**OK:** `if` / `else` / ternary, `for` (`range`, list, `dict.items()`), `while`, `break` / `continue`, assign / aug-assign / ann-assign, binops (including bitwise), compare, `and` / `or` / `not`, calls, attributes, subscript, slices (JS backend), list / dict / tuple literals, f-strings, dataclass field access and method calls, `len` / `print` / `int` / `str` / `bool` / `float` / `range`, string methods (`startswith`, `split`, …), list/dict methods (`append`, `pop`, `keys`, …).

**Not OK (examples):** `set` literals, `try` / `with` / `async`, comprehensions, generators, `lambda`, arbitrary imports inside the function, most stdlib, runtime unions.

Parse config lives in `PFLParseConfig` (`pflang.core`). The JS backend (`pflang.backends.js`) sets slice, dynamic empty containers, tuple-assign homogeneity, and optional narrowing.

## How to write PFL functions

Mark callables the parser should treat as compilable units:

```python
from tensorpc.core import pfl

@pfl.mark_pfl_compilable
def add(x: int, y: int) -> int:
    return x + y
```

`is_template=True` marks a generic/template function (argument types come from the call site). `userdata` is an opaque dict for host code.

DataModel wrappers in `tensorpc/dock/core/datamodel.py` are thin aliases of `mark_pfl_compilable`:

| Decorator | Meaning |
| --- | --- |
| `mui.DataModel.mark_pfl_func` | helper used by other PFL functions |
| `mui.DataModel.mark_pfl_query_func` | cached query: `self` only; return a dict (or value) bound in the UI |
| `mui.DataModel.mark_pfl_query_nested_func` | query with `paths: list[Any]`; **path entries may be invalid** — bounds-check before indexing |
| `mui.DataModel.mark_pfl_update_func` | frontend update: `self` + event payload |

Real examples: `tensorpc/examples/tutorials/01-basic/1.10-Data Model.md`, `tensorpc/apps/adv/model.py`, `tensorpc/dock/templates/d3/tensor.py`, `tensorpc/apps/dbg/components/perfmonitor.py`.

Typical query shape:

```python
@dataclasses.dataclass
class Model:
    text1: str
    datas: list[dict[str, Any]]

    @pfl.mark_pfl_compilable  # or mark_pfl_query_func
    def get_complex_query(self) -> dict[str, Any]:
        return {"text1": self.text1}

    @pfl.mark_pfl_compilable  # or mark_pfl_query_nested_func
    def get_nested_query(self, paths: list[Any]) -> dict[str, Any]:
        index: int = paths[0]
        if index >= len(self.datas):
            return {}
        row = self.datas[index]
        name: str = row["name"]
        return {"value": name}
```

Frontend stdlib is namespaced like JS: `pfl.js.Math.floor(...)`, `pfl.js.MathUtil.clamp(...)`, `pfl.js.Common.getItemPath(tree, path)`. Annotate `getItemPath` results (`Node | None`) then narrow with `is not None`.

## Parser / runner APIs

```python
lib = pfl.parse_func_to_pfl_library(fn)          # fn + callees in the same library
fn_ast = lib.get_compiled_unit_specs(fn)[0]
pfl.unparse_pfl_ast(fn_ast)

expr = pfl.parse_expr_string_to_pfl_ast("a + 1", {}, {"a": int})
pfl.pflpath.search("root.a + 5", {"root": obj})  # typed-ish path query (DataModel bind)
```

`parse_func_to_pfl_library` reads the **whole source file** of `fn` (needs `linecache` for dynamically generated code). Default backend is `"js"`.

`mark_meta_infer` attaches shape/dtype (or other) inference to stdlib operators; that is a compiler extension, not needed for DataModel queries.

## Mental model for agents

1. Write a typed Python function using only the supported subset.
2. Mark it (`mark_pfl_compilable` or a DataModel decorator).
3. If it fails to parse, the diagnostic points at **user code first**, then parser internals.
4. Do not introduce `Union` locals, set literals, or untyped empty containers without context.
5. For optional fields, use `is not None` (and the JS parse config) rather than hoping the backend inserts null checks.
