"""Compatibility imports for function and source helpers."""

from pflang.funcid import (
    NodeFoldingTransformer as NodeFoldingTransformer,
    ast_constant_expr_to_value as ast_constant_expr_to_value,
    clean_source_code as clean_source_code,
    determine_code_common_indent as determine_code_common_indent,
    find_toplevel_func_node_by_lineno as find_toplevel_func_node_by_lineno,
    find_toplevel_func_node_container_by_lineno as find_toplevel_func_node_container_by_lineno,
    fold_func_node_with_target_identifier as fold_func_node_with_target_identifier,
    fold_func_node_with_target_identifier_to_code as fold_func_node_with_target_identifier_to_code,
    from_constant as from_constant,
    get_all_comments as get_all_comments,
    get_attribute_name as get_attribute_name,
    get_attribute_name_parts as get_attribute_name_parts,
    get_body_blocks_from_code as get_body_blocks_from_code,
    get_tokens as get_tokens,
    get_toplevel_class_node as get_toplevel_class_node,
    get_toplevel_func_node as get_toplevel_func_node,
    remove_common_indent_from_code as remove_common_indent_from_code,
    split_func_id as split_func_id,
)
