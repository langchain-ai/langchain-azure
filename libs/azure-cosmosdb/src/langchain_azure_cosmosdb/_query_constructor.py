"""Translator that converts a StructuredQuery into a CosmosDB NoSQL query."""

from typing import Any, Dict, Tuple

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


def _quote_string(value: str) -> str:
    """Return ``value`` as a single-quoted Cosmos DB NoSQL string literal.

    Cosmos DB NoSQL uses backslash escapes (not ANSI ``''`` doubling), so the
    backslash must be escaped before the single quote.
    """
    escaped = value.replace("\\", "\\\\").replace("'", "\\'")
    return f"'{escaped}'"


class AzureCosmosDbNoSQLTranslator(Visitor):
    """A visitor that converts a StructuredQuery into a CosmosDB NoSQL query."""

    def __init__(self, table_name: str = "c") -> None:
        """Initialize the translator with the table name."""
        _validate_sql_identifier(table_name, "table_name")
        self.table_name = table_name

    def visit_comparison(self, comparison: Comparison) -> str:
        """Visit a comparison operation and convert it into an SQL condition."""
        _validate_sql_identifier(comparison.attribute, "comparison.attribute")
        operator = SQL_COMPARATOR.get(comparison.comparator)
        value = comparison.value
        field = f"{self.table_name}.{comparison.attribute}"

        if operator is None:
            raise ValueError(f"Unsupported operator: {comparison.comparator}")

        # Correct value formatting
        if value is None:
            if comparison.comparator == Comparator.EQ:
                return f"IS_NULL({field})"
            elif comparison.comparator == Comparator.NE:
                return f"NOT IS_NULL({field})"
            else:
                raise ValueError(
                    f"Cannot use comparator {comparison.comparator} with None value"
                )
        elif isinstance(value, str):
            value = _quote_string(value)
        elif isinstance(value, (list, tuple)):  # Handle IN clause
            if comparison.comparator not in [Comparator.IN, Comparator.NIN]:
                raise ValueError(
                    f"Invalid comparator for list value: {comparison.comparator}"
                )
            value = (
                "("
                + ", ".join(
                    _quote_string(v) if isinstance(v, str) else str(v) for v in value
                )
                + ")"
            )

        return f"{field} {operator} {value}"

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
        if structured_query.filter is None:
            kwargs = {}
        else:
            kwargs = {"where": structured_query.filter.accept(self)}
        return structured_query.query, kwargs
