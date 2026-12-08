
from mcp.server.fastmcp import FastMCP

mcp = FastMCP("StudentTools")


@mcp.tool()
def calculator(a: float, b: float, operation: str) -> float:
    if operation == "+":
        return a + b

    if operation == "-":
        return a - b

    if operation == "*":
        return a * b

    if operation == "/":
        if b == 0:
            raise ValueError("Ділення на нуль неможливе")
        return a / b

    raise ValueError("Невідома операція")


@mcp.tool()
def average(numbers: list[float]) -> float:
    if not numbers:
        raise ValueError("Список чисел порожній")

    return sum(numbers) / len(numbers)


if __name__ == "__main__":
    mcp.run(transport="stdio")
