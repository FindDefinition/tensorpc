import dataclasses

import pytest

from tensorpc.core import pfl
from tensorpc.core.pfl import parser as pfl_parser
from tensorpc.core.pfl.pfl_ast import PFLAstParseError


def _unsupported_set_literal(value: int) -> int:
    values = {value}
    return value if values else 0


@dataclasses.dataclass
class _NoBool:
    value: int


def _invalid_bool_op(value: _NoBool, flag: bool) -> int:
    if flag and value:
        return 1
    return 0


def test_parse_error_uses_python_style_frames(capsys: pytest.CaptureFixture[str]):
    with pytest.raises(PFLAstParseError) as exc_info:
        pfl.parse_func_to_pfl_library(_unsupported_set_literal)

    diagnostic = exc_info.value.formatted_diagnostic
    assert diagnostic is not None
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err.rstrip() == diagnostic

    user_frame = f'File "{__file__}"'
    parser_frame = f'File "{pfl_parser.__file__}"'
    assert diagnostic.startswith(
        "PFL user code traceback (most recent call last):\n")
    assert "PFL parser traceback (most recent call last):\n" in diagnostic
    assert user_frame in diagnostic
    assert "values = {value}" in diagnostic
    assert "^^^^^^^" in diagnostic
    assert parser_frame in diagnostic
    assert "raise PFLAstParseError" in diagnostic
    assert diagnostic.rstrip().endswith(
        "PFLAstParseError: not support <class 'ast.Set'>")
    assert diagnostic.index(user_frame) < diagnostic.index(parser_frame)


def test_expression_parse_error_uses_same_format(
        capsys: pytest.CaptureFixture[str]):
    with pytest.raises(PFLAstParseError) as exc_info:
        pfl.parse_expr_string_to_pfl_ast("{value}", {}, {"value": int})

    diagnostic = exc_info.value.formatted_diagnostic
    assert diagnostic is not None
    assert capsys.readouterr().err.rstrip() == diagnostic
    assert 'File "<pfl-expression>", line 1, in <expression>' in diagnostic
    assert "{value}\n    ^^^^^^^" in diagnostic
    assert f'File "{pfl_parser.__file__}"' in diagnostic


def test_wrapped_parser_error_suppresses_duplicate_cause(
        capsys: pytest.CaptureFixture[str]):
    with pytest.raises(PFLAstParseError) as exc_info:
        pfl.parse_func_to_pfl_library(_invalid_bool_op)

    error = exc_info.value
    assert error.__cause__ is None
    assert error.__suppress_context__
    assert isinstance(error.original_error, AssertionError)
    assert error.formatted_diagnostic is not None
    assert "PFLAstParseError: AssertionError" in error.formatted_diagnostic
    assert "Unknown error" not in error.formatted_diagnostic
    assert "PFL user code traceback" in error.formatted_diagnostic
    assert "PFL parser traceback" in error.formatted_diagnostic
    assert "res.check_and_infer_type()" in error.formatted_diagnostic
    assert "vst.support_bool_op()" in error.formatted_diagnostic
    assert error.formatted_diagnostic.index(
        "res.check_and_infer_type()") < error.formatted_diagnostic.index(
            "vst.support_bool_op()")
    assert error.formatted_diagnostic.index(
        "PFL user code traceback") < error.formatted_diagnostic.index(
            "PFL parser traceback")
    assert capsys.readouterr().err.rstrip() == error.formatted_diagnostic
