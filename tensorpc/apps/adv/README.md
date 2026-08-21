# ADV (Automatic Dependency Variable) flow

ADV flow aims to manage large codebases easier by reuse symbols/functions, generate functions by user connections and generate signature automatically.

Since it requires to specify markers and node positions, we usually use it as a knowledge base with native code support, you can develop prototype inside a ADV flow, or use ADV flow as a library.

Agents should always modify ADV code via `ADVProjectBackendManager` API instead of modifying code directly.

## ADV Nodes

each adv node have a unique id and a position (2D), these nodes will shown in ADV editor (frontend). for code agents, you should assume all nodes have atleast `150 * 150` width/height to properly determine positions.


| Nodes  | description |Named |
| ------------- | ------------- |------------- |
| Symbols  | Content Cell  |✅  |
| Fragment  | Content Cell  |✅  |
| Sub Flow  | Content Cell  |✅  |
| Out Indicator  | Content Cell  |❌  |
| Global Script  | Content Cell  |✅  |
| Markdown  | Content Cell  |❌  |

### Process Order

Some feature, such as symbol dependency, require to define a stable process order. e.g. if we have two symbol node that contains same symbol name, we need a stable rule.

in ADV flow, we always preprocess nodes in following order:

1. sort nodes by `(position.x, position.y, name, id)` to get a stable order.

2. do heap sort by node dependency (e.g. local ref nodes), nodes with dependency will be processed after their dependencies.

### Symbols

ADV use `dataclasses` to create symbols. a symbol need to have a name, a type and a optional default value (currently only base type default, e.g. int/bool/str, is supported). note that Symbol dataclass use `kw_only=True` by default.


```Python

@ADV.mark_symbol_group(node_id="sym_def", position=(0, 0))
@dataclasses.dataclass(kw_only=True)
class SymbolGroup0:
    a: int 
    b: float
    c: str = "default_c"

```

symbols above will generate these symbols and store to flow global symbol scope:

| Name  | Type | Default |
| ------------- | ------------- |------------- |
| `a`  | `int`  | N/A  |
| `b`  | `float`  | N/A  |
| `c`  | `str`  | `"default_c"`  |

Symbols in flow global symbol scope are used in code fragment, user can declare symbols used in code fragment, ADV manager will generate function signature automatically based on the symbols used in code fragment.

when your symbol class have a field which is also a symbol class, we will generate nested fields, the problem is we need to have a unique name for nested field, so you need to ensure every nested field have same name, otherwise will be overrided. 

WARNING: when you use nested symbols, you need to add that symbol as ref node first.

```Python

@ADV.mark_symbol_group(node_id="sym_def", position=(0, 0))
@dataclasses.dataclass(kw_only=True)
class SymbolGroup1:
    a_ok: int 
    b: int # overrided
    n: SymbolGroup0

```

symbols above will generate these symbols to flow global symbol scope:

| Name  | Type | Default |
| ------------- | ------------- |------------- |
| `a_ok`  | `float`  | N/A  |
| ~~`b`~~  | ~~`float`~~  | N/A  |
| `n`  | `SymbolGroup0`  | N/A  |
| `a`  | `int`  | N/A  |
| `b`  | `float`  | N/A  |
| `c`  | `str`  | `"default_c"`  |

since we expand nested symbols but only use name (or alias) instead of qualname, `b` in `SymbolGroup1` will be overrided by `b` in `SymbolGroup0`. note that we can't use qualname here because it's impossible to generate unique qualname in simple form, e.g. a field named `cfg_a`, and a nested field with qualname `cfg.a` will have same qualname.

### Code Fragments

we don't write `def` functions in ADV flow code, instead we only write/modify code fragments, ADV manager will scan variables used in code fragments, if we find one in imported symbols, we will generate function definition automatically. for returned value, user need to use API to mark returned symbol explicitly.

```Python
# WARNING: you actually don't need to write func arguments, ADV manager will generate for you (trigger a change event).
@ADV.mark_fragment_def(node_id="func", position=(200, 0), flags=0)
def mul_func(
    a: int, 
    b: float, 
) -> float:
    
    ADV.mark_outputs("c")
    return a * b

```

each time we modify fragment code, signature may change, if we want to keep the signature stable, we can use `mark_stable_symbols` to mark symbols used in code fragment, ADV manager will use these symbols to generate function signature instead of scanning free variables, and **ignore** missing symbols in code fragment.

```Python
@ADV.mark_fragment_def(node_id="func", position=(200, 0), flags=0)
def mul_func(
    a: int, 
    b: float, 
) -> float:
    ADV.mark_stable_symbols(a, b)
    ADV.mark_outputs("c")
    return a * b
```

#### Output (`mark_outputs`)

We support three kind of output types for a fragment node:

1. single output: access exactly one output by `c = func(...)`, usage: `ADV.mark_outputs("res_symbol")`.

2. tuple output: access multiple outputs by `c, d = func(...)`, usage: `ADV.mark_outputs(("res_symbol1", "res_symbol_2"))`.

3. dict output: access multiple outputs by `out = func(...)`, then access by `out["c"]` or `out.c`

when we specify output, we need to specify its symbol. if we want a different alias (used in inline flow, talk later), use `"symbol_name->alias"`

in dict output, the value of dict specified in `mark_outputs` is same as single/tuple output items, the key of the dict is the real key used in your returned dict. e.g. you return a dict `{"output": a + b}`, with a symbol scope `a,b,c`. assume output type (symbol) is `c`, so you need to use `ADV.mark_outputs(output="c")` to mark dict output.

* Example

```Python
# single
ADV.mark_outputs("res_symbol")
# tuple
ADV.mark_outputs(("res_symbol1", "res_symbol_2"))
# dict 
ADV.mark_outputs(output="res_symbol")
# single with alias
ADV.mark_outputs("res_symbol->alias")
# tuple with alias
ADV.mark_outputs(("res_symbol1->alias1", "res_symbol_2->alias2"))
# dict with alias
ADV.mark_outputs(output="res_symbol->alias")
```
### Out Indicator

Out Indicator is a simple node that have only out input handle and no output handle. it is used in inline flow, which will be talked later.

### Flow

#### structure

When you write a standard python project, you may create some nested folders with `__init__.py` and other python files. 

a `ADV Project` is a folder that managed by ADV manager, each python file (except `__init__.py`) is a ADV flow. we have two kind of python files to store flow: 

* `__adv_flow__.py` 

* other python files (e.g. `my_flow.py`)

`__adv_flow__.py` is required when your flow contain subflows. this kind of flow usually have three parts: 1. folder `xx_flow`, 2. `__adv_flow__.py` file in folder, this file stores contents of this parent flow, 3. other python files/folders in same folder. 

ADV manager will switch your flow to `__adv_flow__.py` automatically when you create a subflow inside that flow. don't create 

#### Ref Node

you may use `import` to import functions/classes in python files. these symbol dependency may construct a DAG. in our ADV flow, we also can create `reference` of nodes from other via `ADV.mark_ref_node`. when you try to create a reference node, ADV manager will validate DAG to avoid circular dependency.

Since ref node is still a node, you also need to specify a unique `node_id` and a `position` for it.

we usually need to import ref node in three cases: 

* use function inside fragment code.

* reuse symbols to current flow.

* use node to construct inline flow.

### Inline Flow (Codeless function) inside a ADV flow

since we define code as a flow graph, we can create function without writing code by connecting nodes in flow graph.

For all fragment nodes, when we set its `inlinesf_name`, it will be added to a inline flow function with name `inlinesf_name` generated by ADV manager. we construct main flow function from these nodes.

each non-class subflow may have a `main` flow function which have same name as the flow name. a ADV flow with a main flow function can be used as a fragment-like functional node in other flow.

note that class subflow don't support `main` flow since it use its `__init__` as main function when used as a ref.

#### Inline Flow Parsing

* Inputs

We will iterate all symbols in current flow, if one symbol connects to a node inside current subflow, use these symbol as inline flow function input. inline function argument name will use symbol name, so ensure no conflict between symbol names.

* Outputs

output of inline flow is always dict. we must create a out indicator node and connect output handles of fragment nodes to out indicator node. if you want a different name for this indicator, change node name.

* Body nodes

User need to connect fragment nodes manually to construct inline flow body. we will generate function call code for each fragment node in post-order.

Assume we have some user connected edges, recall the node preprocess order, we will do post-order sort based on connections, then generate inputs/outputs for this inline flow. during code generation, we will generate function call code for each fragment node in post-order.


#### Fragment Node Output Mapping

when we use inline flow, we need a way to rename output names of a fragment node. for non-ref node, we can just use alias in `ADV.mark_outputs`. For ref node, since we can't use `ADV.mark_outputs`, we need to set node attribute `alias_map`


### global script

global script is used to import global external symbols, don't use it to import ref nodes. since it's a named node, you need to specify `node_id`, `name` and `position` for it.

If you need to use external type in Symbols, you need to import it in global script. also ADV manager will try to execute your global script to parse types in symbols. if failed, we will leave type strings without parse, which will cause nested symbols not work.

### Agent Usage

Since ADV is stored as python project, we can directly modify code to change adv flow, but this may cause many inconsistent problems such as circular dependency, so agents should always use adv project manager API (`ADVProjectBackendManager`) to do all modify operations.