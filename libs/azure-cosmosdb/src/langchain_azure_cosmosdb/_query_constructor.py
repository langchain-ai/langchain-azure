"""Translator that converts a StructuredQuery into a CosmosDB NoSQL query."""

from typing import Any, Dict, List, Tuple

from langchain_core.structured_query import (
    Comparator,
    Comparison,
    Operation,
    Operator,
    StructuredQuery,
    Visitor,
)

from langchain_azure_cosmosdb._vectorstore import _validate_sql_identifier

SQL_COMPARATOR = {
    Comparator.EQ: "=",
    Comparator.NE: "!=",
    Comparator.GT: ">",
    Comparator.GTE: ">=",
    Comparator.LT: "<",
    Comparator.LTE: "<=",
    Comparator.LIKE: "LIKE",
    Comparator.IN: "IN",
    Comparator.NIN: "NOT IN",
}

SQL_OPERATOR = {
    Operator.AND: "AND",
    Operator.OR: "OR",
    Operator.NOT: "NOT",
}


class AzureCosmosDbNoSQLTranslator(Visitor):
    """A visitor that converts a StructuredQuery into a CosmosDB NoSQL query.

    Filter values are never inlined into the query text. Each value is bound
    to a ``@filter_value_<n>`` placeholder and returned in
    ``where_parameters``, which the vector store sends as query parameters.
    """

    PARAMETER_PREFIX = "@filter_value_"

    def __init__(self, table_name: str = "c") -> None:
        """Initialize the translator with the table name."""
        _validate_sql_identifier(table_name, "table_name")
        self.table_name = table_name
        self.parameters: List[Dict[str, Any]] = []

    def _bind(self, value: Any) -> str:
        name = f"{self.PARAMETER_PREFIX}{len(self.parameters)}"
        self.parameters.append({"name": name, "value": value})
        return name

    def visit_comparison(self, comparison: Comparison) -> str:
        """Visit a comparison operation and convert it into an SQL condition."""
        _validate_sql_identifier(comparison.attribute, "comparison.attribute")
        operator = SQL_COMPARATOR.get(comparison.comparator)
        value = comparison.value
        field = f"{self.table_name}.{comparison.attribute}"

        if operator is None:
            raise ValueError(f"Unsupported operator: {comparison.comparator}")

        if value is None:
            if comparison.comparator == Comparator.EQ:
                return f"IS_NULL({field})"
            elif comparison.comparator == Comparator.NE:
                return f"NOT IS_NULL({field})"
            else:
                raise ValueError(
                    f"Cannot use comparator {comparison.comparator} with None value"
                )
        if isinstance(value, (list, tuple)):  # Handle IN clause
            if comparison.comparator not in [Comparator.IN, Comparator.NIN]:
                raise ValueError(
                    f"Invalid comparator for list value: {comparison.comparator}"
                )
            placeholders = ", ".join(self._bind(v) for v in value)
            return f"{field} {operator} ({placeholders})"

        return f"{field} {operator} {self._bind(value)}"

    def visit_operation(self, operation: Operation) -> str:
        """Visit logical operations and convert them into SQL expressions.

        Uses parentheses to ensure correct precedence.
        """
        operator = SQL_OPERATOR.get(operation.operator)
        if operator is None:
            raise ValueError(f"Unsupported operator: {operation.operator}")

        expressions = [arg.accept(self) for arg in operation.arguments]

        if operation.operator == Operator.NOT:
            return f"NOT ({expressions[0]})"

        return f"({f' {operator} '.join(expressions)})"

    def visit_structured_query(
        self, structured_query: StructuredQuery
    ) -> Tuple[str, Dict[str, Any]]:
        """Visit a structured query and convert it into parameter for vectorstore."""
        kwargs: Dict[str, Any] = {}
        if structured_query.filter is not None:
            # Fresh visitor keeps a shared translator safe across threads.
            visitor = type(self)(self.table_name)
            kwargs["where"] = structured_query.filter.accept(visitor)
            kwargs["where_parameters"] = visitor.parameters
        return structured_query.query, kwargs
