from typing import Any, Generator, Iterator

import pytest

from tensorpc.core import pfl
from tensorpc.core.pfl.core import PFLExprType
from tensorpc.core.pfl.pfl_ast import (PFLAssign, PFLAstParseError, PFLCall,
                                      PFLFor, PFLYield, PFLYieldFrom)


def _parse(fn):
    lib = pfl.parse_func_to_pfl_library(fn)
    return lib.get_compiled_unit_specs(fn)[0], lib


def _typed_generator(n: int) -> Generator[int, None, str]:
    yield n
    yield n + 1
    return "done"


def _iterator_generator(n: int) -> Iterator[int]:
    yield n


def _inferred_generator(n: int):
    yield n
    yield n + 1


def _delegating_generator(n: int) -> Generator[int, None, None]:
    yield from [n, n + 1]
    yield from _typed_generator(n)


def _generator_loop(values: Generator[int, None, None]) -> int:
    total = 0
    for value in values:
        total += value
    return total


def _generator_next(values: Generator[int, None, None]) -> int:
    return next(values)


def _generator_native_next(values: Generator[int, None, None]) -> Any:
    return values.next()


def _generator_send() -> Generator[int, int, None]:
    received = yield 1
    yield received


def _bad_typed_generator() -> Generator[int, None, None]:
    yield 1
    yield "bad"


def _bad_generator_return() -> Generator[int, None, str]:
    yield 1
    return 2


def test_typed_generator_ast_and_return_type():
    fn, _ = _parse(_typed_generator)
    assert fn.is_generator
    assert fn.st.get_func_info_checked().is_generator
    assert fn.ret_st is not None
    assert fn.ret_st.type == PFLExprType.GENERATOR
    assert [child.type for child in fn.ret_st.childs] == [
        PFLExprType.NUMBER,
        PFLExprType.NONE_TYPE,
        PFLExprType.STRING,
    ]
    assert len([node for node in pfl.walk(fn) if isinstance(node, PFLYield)]) == 2
    dumped = pfl.pfl_ast_to_dict(fn)
    assert dumped["is_generator"] is True
    assert "yield" in pfl.unparse_pfl_ast(fn)


def test_generator_requires_explicit_generator_annotation(capsys):
    with pytest.raises(AssertionError, match="explicit Generator"):
        _parse(_inferred_generator)
    with pytest.raises(AssertionError,
                       match=r"Generator\[yield, send, return\]"):
        _parse(_iterator_generator)
    capsys.readouterr()


def test_yield_from_and_generator_for_loop():
    delegated_fn, _ = _parse(_delegating_generator)
    loop_fn, _ = _parse(_generator_loop)
    assert any(isinstance(node, PFLYieldFrom)
               for node in pfl.walk(delegated_fn))
    assert len([node for node in pfl.walk(delegated_fn)
                if isinstance(node, PFLYieldFrom)]) == 2
    loop = next(node for node in pfl.walk(loop_fn)
                if isinstance(node, PFLFor))
    assert loop.iter.st.type == PFLExprType.GENERATOR
    assert loop.target.st.type == PFLExprType.NUMBER


def test_generator_next_and_send_type():
    next_fn, _ = _parse(_generator_next)
    send_fn, _ = _parse(_generator_send)
    next_call = next(node for node in pfl.walk(next_fn)
                     if isinstance(node, PFLCall))
    assert next_call.st.type == PFLExprType.NUMBER
    assignment = next(node for node in pfl.walk(send_fn)
                      if isinstance(node, PFLAssign))
    assert assignment.value.st.type == PFLExprType.NUMBER


def test_generator_native_next_is_not_supported(capsys):
    with pytest.raises(PFLAstParseError):
        _parse(_generator_native_next)
    capsys.readouterr()


def test_generator_yield_and_return_use_declared_scope_types(capsys):
    with pytest.raises(PFLAstParseError):
        _parse(_bad_typed_generator)
    with pytest.raises(PFLAstParseError):
        _parse(_bad_generator_return)
    capsys.readouterr()
