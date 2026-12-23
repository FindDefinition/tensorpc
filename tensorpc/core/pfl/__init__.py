"""Compatibility imports for pflang with TensorPC's JS and path extensions.

The submodules alias their implementations at runtime so deep imports share
the same classes, registries and source paths. Static imports remain available
to type checkers.
"""

from pflang import (
    PFL_COMPILE_META_ATTR, PFL_FUNC_ANNO_META_ATTR, PFL_STDLIB_FUNC_META_ATTR,
    PFLCompileFuncMeta, PFLExprInfo, PFLExprType, PFLInlineRunEnv,
    PFLMetaInferResult, PFLParseConfig, PFLVariableMeta, PFLProcessedVarMeta,
    configure_std_func, get_parse_cache_checked, get_parse_context, mark_meta_infer,
    mark_pfl_compilable, register_backend, get_compilable_meta,
    PFLTemplateFnSpecMeta, PFLTemplateFnSpecArgsMeta, PFLAsyncRunner,
    PFLRunnerStateType, PFLStaticEvaluator, consteval_expr, ast_dump,
    format_pfl_ast_parse_error, iter_child_nodes, parse_expr_string_to_pfl_ast,
    parse_func_to_pfl_ast, parse_func_to_pfl_library, pfl_ast_to_dict,
    default_pfl_var_proc, compile_dataclass_to_pfllibrary, PFLParser, PFLLibrary,
    BinOpType, BoolOpType, CompareType, NodeTransformer, NodeVisitor, PFLAnnAssign,
    PFLArg, PFLArray, PFLAssign, PFLAstNodeBase, PFLAstStmt, PFLASTType,
    PFLAttribute, PFLAugAssign, PFLBinOp, PFLBoolOp, PFLCall, PFLCompare,
    PFLConstant, PFLDict, PFLExpr, PFLExprStmt, PFLFor, PFLFunc, PFLIf, PFLIfExp,
    PFLModule, PFLName, PFLReturn, PFLSlice, PFLStaticVar, PFLSubscript,
    PFLTreeNodeFinder, PFLUnaryOp, PFLWhile, UnaryOpType, unparse_pfl_ast,
    unparse_pfl_ast_to_lines, unparse_pfl_expr, walk, SourceLocType,
    PFLTreeExprFinder, PFLClass, PFLYield, PFLYieldFrom, register_pfl_std,
    register_pfl_builtin_proxy, register_pfl_compiler_func,
)

from . import (backends, compiler, constants, core, evaluator, loggers, parser,
               passes, pfl_ast, pfl_reg, pflpath, typedefs, utils)
from .backends import js as js
from .pflpath import (PFLPathEvaluator, compile_pflpath,
                      compile_pflpath_to_compact_str, dump_pflpath)
