"""07 | Model Context Protocol MCP

Expose read-only system metrics over MCP using standard input and output.
The client launches this file in server mode, discovers the tool and calls it.
Keep stdout free of debug prints in server mode because it carries messages.

Run from the repository root
    python 01_agents/07_model_context_protocol_mcp.py
    python 01_agents/07_model_context_protocol_mcp.py --client

Try it yourself
    Add the logical CPU count to the returned dictionary.

Original teaching example. Reading from GeeksforGeeks
https://www.geeksforgeeks.org/artificial-intelligence/model-context-protocol-mcp/
"""

import asyncio
import sys
from pathlib import Path


def metrics():
    """Return a snapshot of local CPU and RAM utilization as percentages."""
    import psutil

    return {
        "cpu": psutil.cpu_percent(interval=0.1),
        "ram": psutil.virtual_memory().percent,
    }


async def client():
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    params = StdioServerParameters(
        command=sys.executable, args=[str(Path(__file__).resolve()), "--server"]
    )
    async with stdio_client(params) as streams:
        async with ClientSession(*streams) as session:
            await session.initialize()
            print([tool.name for tool in (await session.list_tools()).tools])
            result = await session.call_tool("metrics", {})
            assert not result.isError
            print(result.content[0].text)


if __name__ == "__main__":
    if "--server" in sys.argv:
        from mcp.server.fastmcp import FastMCP

        server = FastMCP("System monitor")
        server.tool()(metrics)
        server.run(transport="stdio")
    elif "--client" in sys.argv:
        asyncio.run(client())
    else:
        print(metrics())
