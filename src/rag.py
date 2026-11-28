# RAG via LangGraph agent: this is a chatbot which can answer questions and remeber conversations which has 3 LLMs with fallback mechanism

# The old version of QnA RAG was swapped with LangGraph for better state managemetn and learning the SDK
# The Langgraph create_agent function is not used and agents are build by hand for the fallback ladder since langgraph create agent does not support the fallback ladder in a single agent.
# The tools like vectorize_search and accessing the LLMs are provided as MCP tools for the LLMs to handle themselves.

import json

from contextlib import AsyncExitStack

from google.genai import errors as genai_errors
from langchain_google_genai.chat_models import ChatGoogleGenerativeAIError
from openai import OpenAIError

from langchain_core.messages import SystemMessage, HumanMessage, AIMessage, AIMessageChunk, ToolMessage
from langgraph.graph import StateGraph, MessagesState, START
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.config import get_stream_writer

from mcp.shared.memory import create_connected_server_and_client_session
from langchain_mcp_adapters.tools import load_mcp_tools

from mcp_server import mcp as mcp_server_instance
from llm_providers import get_gemini, get_cloudflare_workers_ai, get_ollama, fix_ollama_tool_call_args
from config import OLLAMA_ONLY


SYSTEM_PROMPT = (
    "You are a helpful assistant that answers questions about the user's "
    "uploaded PDF documents. To find information, call the search_documents "
    "tool — do not answer from your own prior knowledge. Base your answer only "
    "on the passages the tool returns, and mention the page number(s) you used. "
    "If the passages do not contain the answer, say you could not find it in the "
    "documents. Call search_documents at most twice for a single question — try "
    "one query, and if needed one differently-worded retry. If neither call turns "
    "up the answer, tell the user you couldn't find it rather than searching again."
)

# The same job the old MAX_TOOL_ROUNDS constant did — a hard cap on how many
# times the agent↔tools loop can go around — just expressed as LangGraph's
# built-in recursion_limit instead of our own counter. Each round is 2 graph
# steps (agent, then tools), plus 1 final agent step to write the answer, so
# MAX_TOOL_ROUNDS rounds costs 2 * MAX_TOOL_ROUNDS + 1 steps.

MAX_TOOL_ROUNDS = 4
RECURSION_LIMIT = 2 * MAX_TOOL_ROUNDS + 1


class RagSession:
    """
    Everything that has to stay alive for the app's whole lifetime, not
    rebuilt per request: the MCP connection (see mcp_server.py — this is the
    client side of that server) and the compiled graph built from its tools.
    main.py creates exactly one of these in its FastAPI `lifespan`.
    """

    def __init__(self):
        # create_connected_server_and_client_session is an async context
        # manager — normally you'd "with" it and it closes at the end of a
        # block. We want it open for the app's whole lifetime instead, so we
        # enter it via an AsyncExitStack, which lets us close it later (in
        # stop()) rather than immediately.
        self._exit_stack = AsyncExitStack()
        self.graph = None

    async def start(self):
        session = await self._exit_stack.enter_async_context(
            create_connected_server_and_client_session(mcp_server_instance)
        )
        tools = await load_mcp_tools(session)
        self.graph = build_graph(tools)

    async def stop(self):
        await self._exit_stack.aclose()


def build_graph(tools):
    gemini = get_gemini().bind_tools(tools)
    cloudflare = get_cloudflare_workers_ai().bind_tools(tools)
    ollama = get_ollama().bind_tools(tools)

    async def call_with_fallback(messages):
        # A stream_writer lets a node emit an event mid-run that isn't part
        # of the conversation state — here, "we're switching providers" — so
        # the SSE stream (see stream_answer below) can tell the frontend why
        # things paused, instead of the UI just going quiet for a few seconds.
        writer = get_stream_writer()

        # Catch broadly and always move to the next provider — including
        # auth errors. Earlier this only caught rate-limit/connection-style
        # exceptions and let auth errors propagate uncaught, on the theory
        # that "a bad request would fail identically everywhere, so don't
        # waste two more calls." Real testing broke that theory: Cloudflare's
        # token was missing a permission (401, AuthenticationError) and the
        # whole app crashed instead of trying Ollama — but a broken
        # Cloudflare credential says nothing about whether Ollama (a
        # completely separate, local provider) would also fail. Only a
        # genuinely malformed request would recur everywhere, and that's
        # rare enough, and hard enough to detect reliably across three
        # different SDKs' exception shapes, that it's not worth the
        # complexity here — simpler and more correct to just try the next
        # provider on any failure.

        # Dev-time escape hatch (config.OLLAMA_ONLY): when Gemini/Cloudflare
        # are known to be down for a while (e.g. still waiting on the
        # Cloudflare token's Workers AI permission), skip straight to Ollama
        # instead of waiting through two guaranteed failures on every single
        # question. Doesn't touch the actual fallback order below — flip
        # OLLAMA_ONLY back off in .env and Gemini goes back to being primary.
        if OLLAMA_ONLY:
            return fix_ollama_tool_call_args(await ollama.ainvoke(messages))

        # 1. Gemini — primary.
        try:
            return await gemini.ainvoke(messages)
        except (genai_errors.APIError, ChatGoogleGenerativeAIError) as e:
            writer({"type": "provider_switch", "from": "gemini", "to": "cloudflare", "reason": type(e).__name__})

        # 2. Cloudflare Workers AI — middle fallback.
        try:
            return await cloudflare.ainvoke(messages)
        except OpenAIError as e:
            writer({"type": "provider_switch", "from": "cloudflare", "to": "ollama", "reason": type(e).__name__})

        # 3. Ollama — local, last resort.
        return fix_ollama_tool_call_args(await ollama.ainvoke(messages))

    async def agent_node(state, config):
        # config carries per-call settings (which document, if any, the UI
        # has scoped this conversation to) — separate from `state`, which is
        # the actual conversation history LangGraph persists across turns.
        pdf_id = config.get("configurable", {}).get("pdf_id")
        system_content = SYSTEM_PROMPT
        if pdf_id:
            system_content += (
                f'\n\nThe user has scoped this conversation to one document '
                f'(pdf_id="{pdf_id}"). Always pass pdf_id="{pdf_id}" when calling search_documents.'
            )

        # The system message is rebuilt fresh every turn from SYSTEM_PROMPT
        # rather than ever being appended to `state["messages"]` — that way
        # it can't pile up duplicates turn after turn, and it can change
        # (e.g. a different pdf_id) between turns of the same conversation.
        messages = [SystemMessage(content=system_content), *state["messages"]]
        response = await call_with_fallback(messages)
        return {"messages": [response]}

    graph_builder = StateGraph(MessagesState)
    graph_builder.add_node("agent", agent_node)
    graph_builder.add_node("tools", ToolNode(tools))
    graph_builder.add_edge(START, "agent")
    # tools_condition reads the last message: if it has tool_calls, route to
    # "tools"; otherwise the model was done, so route to the graph's end.
    graph_builder.add_conditional_edges("agent", tools_condition)
    graph_builder.add_edge("tools", "agent")

    # InMemorySaver is the checkpointer: it's what makes conversations
    # threaded. Every invoke call passes a thread_id (see stream_answer); the
    # checkpointer loads that thread's past messages before the graph runs
    # and saves the updated list after — "memory" is just this load/append,
    # nothing fancier. It's *short-term* memory in the sense the user asked
    # for: it lives in this process's RAM and is gone on restart, on purpose.
    return graph_builder.compile(checkpointer=InMemorySaver())


async def stream_answer(rag_session: RagSession, question: str, pdf_id: str | None = None, thread_id: str = "default"):
    """
    Runs one turn of the conversation and yields SSE-ready events as they
    happen: {"event": ..., "data": {...}}. See main.py's /ask/stream for how
    these get written out as an actual text/event-stream response.
    """
    config = {
        "configurable": {"thread_id": thread_id, "pdf_id": pdf_id},
        "recursion_limit": RECURSION_LIMIT,
    }
    input_state = {"messages": [HumanMessage(content=question)]}

    final_answer = ""
    sources = []
    # Maps a tool_call_id to the tool name, so that when its result (a
    # ToolMessage) comes back a few events later, we know which tool just
    # finished — a ToolMessage only carries the id, not the name.
    pending_tool_calls = {}

    try:
        async for mode, data in rag_session.graph.astream(
            input_state, config=config, stream_mode=["messages", "updates", "custom"]
        ):
            if mode == "messages":
                chunk, _metadata = data
                if isinstance(chunk, AIMessageChunk) and chunk.text:
                    yield {"event": "token", "data": {"text": chunk.text}}

            elif mode == "custom":
                # Whatever a node passed to get_stream_writer() — currently
                # just the provider_switch events from call_with_fallback.
                yield {"event": "provider_switch", "data": data}

            elif mode == "updates":
                # Fires once per node, right after it finishes. data is
                # {node_name: <that node's return value>}.
                for node_name, node_output in data.items():
                    if not node_output:
                        continue

                    for message in node_output.get("messages", []):
                        if node_name == "agent" and isinstance(message, AIMessage):
                            if message.tool_calls:
                                for call in message.tool_calls:
                                    pending_tool_calls[call["id"]] = call["name"]
                                    yield {"event": "tool_start", "data": {"tool": call["name"], "args": call["args"]}}
                            else:
                                # No tool_calls means this was the model's
                                # final answer for this turn. Same .text vs
                                # .content note as above applies here.
                                final_answer = message.text

                        elif node_name == "tools" and isinstance(message, ToolMessage):
                            tool_name = pending_tool_calls.pop(message.tool_call_id, message.name)
                            yield {"event": "tool_end", "data": {"tool": tool_name}}

                            if tool_name == "search_documents":
                                try:
                                    parsed = json.loads(message.content)
                                    sources.extend(parsed.get("results", []))
                                except (json.JSONDecodeError, TypeError):
                                    pass

        yield {"event": "done", "data": {"answer": final_answer, "sources": sources}}

    except Exception as e:
        yield {"event": "error", "data": {"message": str(e)}}


async def answer_question(rag_session: RagSession, question: str, pdf_id: str | None = None, thread_id: str = "default") -> dict:
    """
    Blocking version of stream_answer — drains the same generator without
    streaming, for the plain JSON /ask endpoint and for quick manual testing
    (see __main__ below). One code path underneath either way.
    """
    async for event in stream_answer(rag_session, question, pdf_id, thread_id):
        if event["event"] == "done":
            return event["data"]
        if event["event"] == "error":
            raise RuntimeError(event["data"]["message"])
    return {"answer": "", "sources": []}


if __name__ == "__main__":
    # Standalone manual test — a terminal chat loop reusing one thread_id
    # across turns, so you can ask a follow-up question ("what page was that
    # on?") and confirm the checkpointer is actually remembering the earlier
    # turn, before touching the web layer at all.
    import asyncio

    async def main():
        session = RagSession()
        print("Connecting to MCP server and LLM providers...")
        await session.start()

        thread_id = "cli-test"
        print("Chat started — memory persists across turns. Type 'quit' to exit.\n")

        try:
            while True:
                question = input("You: ").strip()
                if question.lower() in ("quit", "exit"):
                    break

                result = await answer_question(session, question, thread_id=thread_id)
                print(f"\nAssistant: {result['answer']}\n")

                if result["sources"]:
                    print("Sources:")
                    for source in result["sources"]:
                        print(f"  - {source['source_filename']} (page {source['page_number']}, score {source['score']:.3f})")
                print()
        finally:
            await session.stop()

    asyncio.run(main())
