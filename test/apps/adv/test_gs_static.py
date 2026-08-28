import ast

import pytest

from tensorpc.apps.adv.codemgr.gs_static import (
    GlobalScriptStaticError,
    ImportBinding,
    TypeAliasBinding,
    parse_global_script_name_map,
    parse_type_expr,
    root_names_in_type_expr,
)


def test_import_numpy_as_np_and_from_import_ndarray():
    nm = parse_global_script_name_map(
        "import numpy as np\nfrom numpy import ndarray\n"
    )
    assert set(nm.imports) == {"np", "ndarray"}
    assert nm.type_aliases == {}

    np_b = nm.imports["np"]
    assert np_b.name == "np"
    assert np_b.module == "numpy"
    assert np_b.imported_name is None
    assert np_b.asname == "np"
    assert np_b.level == 0
    assert np_b.source == "import numpy as np"
    assert nm.resolve("np") is np_b

    nd = nm.imports["ndarray"]
    assert nd.name == "ndarray"
    assert nd.module == "numpy"
    assert nd.imported_name == "ndarray"
    assert nd.asname is None
    assert nd.source == "from numpy import ndarray"
    assert nm.collect_stmts_for_names(["np"]) == ["import numpy as np"]


def test_import_numpy_linalg_binds_numpy_only():
    nm = parse_global_script_name_map("import numpy.linalg\n")
    assert set(nm.imports) == {"numpy"}
    b = nm.imports["numpy"]
    assert b.name == "numpy"
    assert b.module == "numpy.linalg"
    assert b.imported_name is None
    assert b.asname is None
    assert "linalg" not in nm.imports

    aliased = parse_global_script_name_map("import numpy.linalg as npl\n")
    assert set(aliased.imports) == {"npl"}
    assert aliased.imports["npl"].module == "numpy.linalg"
    assert aliased.imports["npl"].asname == "npl"


def test_from_import_multiple_names_collect_stmts_dedupes():
    nm = parse_global_script_name_map(
        "from typing import Literal, Optional\n"
    )
    assert set(nm.imports) == {"Literal", "Optional"}
    src = "from typing import Literal, Optional"
    assert nm.imports["Literal"].source == src
    assert nm.imports["Optional"].source == src
    assert nm.collect_stmts_for_names(["Literal", "Optional"]) == [src]
    assert nm.collect_stmts_for_names(["Optional", "Literal"]) == [src]


def test_future_annotations_allowed_not_in_map():
    nm = parse_global_script_name_map(
        "from __future__ import annotations\nimport numpy as np\n"
    )
    assert "annotations" not in nm.imports
    assert "__future__" not in nm.imports
    assert set(nm.imports) == {"np"}


def test_type_aliases_and_nested_alias_deps():
    code = """\
import numpy as np
from typing import Literal, Optional
Device = Literal["cpu", "cuda"]
OptDev = Optional[Device]
"""
    nm = parse_global_script_name_map(code)
    assert set(nm.type_aliases) == {"Device", "OptDev"}
    device = nm.type_aliases["Device"]
    assert device.value_src == ast.unparse(parse_type_expr('Literal["cpu", "cuda"]'))
    assert device.used_names == ("Literal",)
    opt = nm.type_aliases["OptDev"]
    assert opt.used_names == ("Optional", "Device")
    assert isinstance(nm.resolve("OptDev"), TypeAliasBinding)

    assert nm.collect_stmts_for_names(["np"]) == ["import numpy as np"]
    assert nm.collect_stmts_for_names(["OptDev"]) == [
        "from typing import Literal, Optional",
        'Device = Literal["cpu", "cuda"]',
        "OptDev = Optional[Device]",
    ]
    assert nm.collect_stmts_for_names(["int"]) == []


def test_root_names_union_and_optional_ndarray():
    assert root_names_in_type_expr(parse_type_expr("int | None")) == ["int"]
    assert root_names_in_type_expr(parse_type_expr("Optional[np.ndarray]")) == [
        "Optional",
        "np",
    ]
    assert root_names_in_type_expr(parse_type_expr("list[int]")) == ["list", "int"]
    assert root_names_in_type_expr(parse_type_expr("np.ndarray")) == ["np"]


def test_root_names_annotated():
    assert root_names_in_type_expr(
        parse_type_expr('Annotated[np.ndarray, "x"]')
    ) == ["Annotated", "np"]
    assert root_names_in_type_expr(
        parse_type_expr('Literal["cpu", "cuda"]')
    ) == ["Literal"]


def test_reject_if_type_checking_import():
    code = "if TYPE_CHECKING:\n    import foo\n"
    with pytest.raises(GlobalScriptStaticError, match="conditional import"):
        parse_global_script_name_map(code)


def test_reject_try_except_import():
    code = "try:\n    import foo\nexcept ImportError:\n    foo = None\n"
    with pytest.raises(GlobalScriptStaticError, match="conditional import"):
        parse_global_script_name_map(code)


def test_reject_function_and_class_def():
    with pytest.raises(GlobalScriptStaticError, match="FunctionDef is not allowed"):
        parse_global_script_name_map("def foo():\n    pass\n")
    with pytest.raises(GlobalScriptStaticError, match="ClassDef is not allowed"):
        parse_global_script_name_map("class Foo:\n    pass\n")


def test_reject_relative_import():
    with pytest.raises(GlobalScriptStaticError, match="relative import"):
        parse_global_script_name_map("from .foo import bar\n")


def test_reject_star_import():
    with pytest.raises(GlobalScriptStaticError, match="star import"):
        parse_global_script_name_map("from numpy import *\n")


def test_reject_typevar_call():
    with pytest.raises(GlobalScriptStaticError, match="TypeVar"):
        parse_global_script_name_map('T = TypeVar("T")\n')


def test_reject_rebind():
    with pytest.raises(GlobalScriptStaticError, match="rebind"):
        parse_global_script_name_map("import numpy as np\nnp = 1\n")
    with pytest.raises(GlobalScriptStaticError, match="rebind"):
        parse_global_script_name_map(
            "import numpy as np\nfrom foo import np\n"
        )


def test_empty_code_returns_empty_map():
    for code in ("", "  \n\t  "):
        nm = parse_global_script_name_map(code)
        assert nm.imports == {}
        assert nm.type_aliases == {}
        assert nm.resolve("np") is None
        assert nm.collect_stmts_for_names(["np"]) == []


def test_literal_device_alias_collect():
    nm = parse_global_script_name_map(
        'from typing import Literal\nDevice = Literal["cpu", "cuda"]\n'
    )
    assert nm.collect_stmts_for_names(["Device"]) == [
        "from typing import Literal",
        'Device = Literal["cpu", "cuda"]',
    ]
    assert isinstance(nm.resolve("Device"), TypeAliasBinding)
    assert isinstance(nm.resolve("Literal"), ImportBinding)


@pytest.mark.skipif(
    getattr(ast, "TypeAlias", None) is None,
    reason="PEP 695 TypeAlias not available",
)
def test_pep695_type_alias():
    nm = parse_global_script_name_map("type X = int\n")
    assert set(nm.type_aliases) == {"X"}
    alias = nm.type_aliases["X"]
    assert alias.value_src == "int"
    assert alias.used_names == ("int",)
    assert alias.source == "type X = int"
    assert nm.collect_stmts_for_names(["X"]) == ["type X = int"]


def test_syntax_error_propagates():
    with pytest.raises(SyntaxError):
        parse_global_script_name_map("import numpy as")


def test_annotated_typealias_assign():
    nm = parse_global_script_name_map(
        'from typing import TypeAlias, Literal\nDevice: TypeAlias = Literal["cpu"]\n'
    )
    assert "Device" in nm.type_aliases
    assert nm.type_aliases["Device"].used_names == ("Literal", "TypeAlias")
    assert nm.collect_stmts_for_names(["Device"]) == [
        "from typing import TypeAlias, Literal",
        'Device: TypeAlias = Literal["cpu"]',
    ]


def test_annassign_annotation_import_is_collected_when_split():
    nm = parse_global_script_name_map(
        "from typing import TypeAlias\n"
        "from typing import Literal\n"
        'Device: TypeAlias = Literal["cpu"]\n'
    )
    assert nm.collect_stmts_for_names(["Device"]) == [
        "from typing import TypeAlias",
        "from typing import Literal",
        'Device: TypeAlias = Literal["cpu"]',
    ]


def test_collect_stmts_emits_alias_deps_before_use():
    nm = parse_global_script_name_map(
        "from typing import Optional, Literal\n"
        "OptDev = Optional[Device]\n"
        'Device = Literal["cpu"]\n'
    )
    assert nm.collect_stmts_for_names(["OptDev"]) == [
        "from typing import Optional, Literal",
        'Device = Literal["cpu"]',
        "OptDev = Optional[Device]",
    ]


def test_docstring_and_pass_allowed():
    nm = parse_global_script_name_map('"""gs"""\npass\nimport numpy as np\n')
    assert set(nm.imports) == {"np"}


def test_reject_control_flow_without_import():
    with pytest.raises(GlobalScriptStaticError, match="control-flow"):
        parse_global_script_name_map("if True:\n    pass\n")


def test_collect_stmts_raises_on_alias_cycle():
    nm = parse_global_script_name_map("A = B\nB = A\n")
    with pytest.raises(GlobalScriptStaticError, match="cyclic type alias"):
        nm.collect_stmts_for_names(["A"])
