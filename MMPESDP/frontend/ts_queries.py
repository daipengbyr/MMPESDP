

QUERIES = {
    "python": r"""
      (function_definition
        name: (identifier) @name
      ) @func
    """,
    "java": r"""
      (method_declaration
        name: (identifier) @name
      ) @func
      (constructor_declaration
        name: (identifier) @name
      ) @func
    """,
    "c": r"""
      (function_definition
        declarator: (function_declarator
          declarator: (identifier) @name
        )
      ) @func
    """,
    "cpp": r"""
      (function_definition
        declarator: (function_declarator
          declarator: (identifier) @name
        )
      ) @func
      (function_definition
        declarator: (qualified_identifier) @name
      ) @func
    """,
    "javascript": r"""
      (function_declaration
        name: (identifier) @name
      ) @func
      (method_definition
        name: (property_identifier) @name
      ) @func
      (arrow_function) @func
    """,
    "go": r"""
      (function_declaration
        name: (identifier) @name
      ) @func
      (method_declaration
        name: (field_identifier) @name
      ) @func
    """,
}