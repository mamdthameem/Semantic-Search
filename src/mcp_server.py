# The MCP (Model Context Protocol) server.
#
# Until now, "which tool to call and when" was decided by rag.py's own Python
# loop (see the old version: `for _ in range(MAX_TOOL_ROUNDS): ... if call.function.name
# == "search_documents": ...`). MCP moves the *offering* of tools behind a
# standard protocol boundary: this file defines what tools exist and what they
# do, a client (rag.py) connects to it, asks "what tools do you have?", and
# gets back JSON-schema descriptions the LLM reads to decide for itself when to
# call them. The LLM never touches this file's Python directly — every call
# goes through a request/response handshake, same as it would if this server
# were a separate process on the network (which, in a real deployment, it
# could be, unchanged).
#
# FastMCP is the class that does the protocol bookkeeping for us: `@mcp.tool()`
# reads a function's type hints and docstring and turns them into the same
# kind of JSON-schema tool description the old SEARCH_TOOL dict in rag.py had
# to be written out by hand.

import json

from mcp.server.fastmcp import FastMCP

from vectorize_query import search
from retrieval import get_highlighted_chunk as _get_highlighted_chunk

mcp = FastMCP("semantic-search")

# How many chunks each search pulls back for the model to read.
SEARCH_TOP_K = 5


@mcp.tool()
def search_documents(query: str, pdf_id: str | None = None) -> str:
    """
    Search the user's uploaded PDF library for passages relevant to a query.
    Returns the most relevant text chunks, each labelled with its source
    filename and page number. Call this whenever you need facts from the
    documents to answer the user. Optionally pass pdf_id to search only one
    document instead of the whole library.
    """
    raw_results = search(query, top_k=SEARCH_TOP_K, pdf_id=pdf_id)
    matches = raw_results.get("result", {}).get("matches", [])

    results = []
    for match in matches:
        meta = match["metadata"]
        results.append({
            "score": match["score"],
            "source_filename": meta.get("source_filename", "unknown.pdf"),
            "page_number": meta["page_number"],
            "char_start": meta["char_start"],
            "char_end": meta["char_end"],
            "text": meta.get("text", ""),
        })

    # A plain string, not a Python dict — MCP tool results travel as text
    # (or other content blocks) over the protocol, so we encode our own
    # structure as JSON and the caller (rag.py) decodes it back on the other
    # side. This is the same shape the old rag.py's run_search_tool()
    # returned to the model, just JSON instead of hand-formatted text blocks.
    return json.dumps({"results": results})


@mcp.tool()
def get_highlighted_chunk(pdf_id: str, page_number: int, char_start: int, char_end: int) -> str:
    """
    Re-fetch the exact wording of a passage you already found via
    search_documents, given its pdf_id, page_number, char_start and char_end
    (all returned by search_documents). Use this if you want to double-check
    or quote a citation precisely rather than relying on memory of the search
    result text.
    """
    result = _get_highlighted_chunk(pdf_id, page_number, char_start, char_end)
    return json.dumps(result)


if __name__ == "__main__":
    # Standalone manual test: connect to this server the same way rag.py's
    # real agent will (an in-memory session, no network, no LLM in the loop
    # here) and call search_documents once to confirm the tool wiring works.
    import asyncio

    from mcp.shared.memory import create_connected_server_and_client_session
    from langchain_mcp_adapters.tools import load_mcp_tools

    async def main():
        # create_connected_server_and_client_session already performs the
        # MCP "initialize" handshake for us before handing back the session.
        async with create_connected_server_and_client_session(mcp) as session:
            tools = await load_mcp_tools(session)
            print(f"Discovered tools: {[t.name for t in tools]}")

            query = input("Enter a search query to test: ").strip()
            search_tool = next(t for t in tools if t.name == "search_documents")
            result = await search_tool.ainvoke({"query": query})
            print(result)

    asyncio.run(main())
