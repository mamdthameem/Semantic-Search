# Builds the three "chat model" clients used by rag.py's fallback chain.
#
# The old rag.py talked to Ollama directly (`ollama.chat(...)`) — that only
# worked because there was exactly one provider. Now that we want three
# (Gemini, then Cloudflare Workers AI, then Ollama), we use LangChain's chat
# model classes instead of each provider's raw SDK: every one of these classes
# — ChatGoogleGenerativeAI, ChatOpenAI, ChatOllama — exposes the identical
# interface (`.invoke(messages)`, `.bind_tools([...])`, same AIMessage return
# type), even though under the hood they're calling completely different
# APIs. That uniformity is the entire value LangChain adds here: rag.py's
# fallback loop can try one, catch its failure, and call the next, without
# needing three different response formats to special-case.

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_openai import ChatOpenAI
from langchain_ollama import ChatOllama

from config import (
    GEMINI_API_KEY,
    GEMINI_MODEL,
    CLOUDFLARE_ACCOUNT_ID,
    CLOUDFLARE_API_TOKEN,
    CLOUDFLARE_WORKERS_AI_MODEL,
    OLLAMA_MODEL,
    OLLAMA_BASE_URL,
)


# Both ChatGoogleGenerativeAI and ChatOpenAI wrap their calls in their own
# internal retry-with-backoff loop, *underneath* our own fallback ladder in
# rag.py — Gemini's SDK defaults to 6 retries with growing waits (1.66s,
# 2.84s, 4.61s, 8.35s, 16.4s, ...). Diagnosed from a real run: a single
# rate-limited call took 94.9s, and another took 282s, entirely inside that
# retry loop — our call_with_fallback() never even got a turn, because no
# exception reached it until all 6 attempts were exhausted. Lowering this to
# 1 retry means a genuinely down/rate-limited provider fails fast and hands
# control to the next provider in seconds, not minutes — 1 (not 0) so a
# single random blip still gets one immediate retry before we give up on it.
PROVIDER_MAX_RETRIES = 1


def get_gemini() -> ChatGoogleGenerativeAI:
    return ChatGoogleGenerativeAI(
        model=GEMINI_MODEL, google_api_key=GEMINI_API_KEY, temperature=0, max_retries=PROVIDER_MAX_RETRIES
    )


def get_cloudflare_workers_ai() -> ChatOpenAI:
    # Cloudflare Workers AI exposes an "OpenAI-compatible" endpoint — same
    # request/response shape as OpenAI's own API, just a different URL and
    # API key. So instead of a bespoke Cloudflare integration, we reuse
    # LangChain's generic ChatOpenAI class and simply point it elsewhere.
    base_url = f"https://api.cloudflare.com/client/v4/accounts/{CLOUDFLARE_ACCOUNT_ID}/ai/v1"
    return ChatOpenAI(
        model=CLOUDFLARE_WORKERS_AI_MODEL,
        api_key=CLOUDFLARE_API_TOKEN,
        base_url=base_url,
        temperature=0,
        max_retries=PROVIDER_MAX_RETRIES,
    )


def get_ollama() -> ChatOllama:
    return ChatOllama(model=OLLAMA_MODEL, base_url=OLLAMA_BASE_URL, temperature=0)


def fix_ollama_tool_call_args(response):
    """
    A known qwen2.5:3b quirk: instead of sending a plain value for a tool
    argument, it sometimes sends back the argument's own JSON-schema
    description — e.g. {"type": "string", "value": "diabetic retinopathy"}
    instead of just "diabetic retinopathy". Confirmed reproducible (same
    shape, different questions) via direct testing, not a one-off fluke.
    That fails our tools' schema validation (they expect a plain str/int),
    so this unwraps that specific {"type", "value"} shape wherever it shows
    up in a tool call's arguments before the tool ever sees it. Scoped
    narrowly to that exact shape (not "any dict") so it can't accidentally
    swallow a legitimately dict-shaped argument if one is ever added.
    Called on Ollama's response only — Gemini/Cloudflare haven't shown this
    behavior, so there's no reason to pay this check on their responses too.
    """
    for call in response.tool_calls:
        for key, value in call["args"].items():
            if isinstance(value, dict) and value.keys() == {"type", "value"}:
                call["args"][key] = value["value"]
    return response


if __name__ == "__main__":
    # Standalone manual test — confirms each provider actually responds
    # before rag.py's fallback chain depends on all three being wired up
    # correctly. Run this after adding GEMINI_API_KEY to .env.
    providers = [
        ("Gemini", get_gemini),
        ("Cloudflare Workers AI", get_cloudflare_workers_ai),
        ("Ollama", get_ollama),
    ]

    for name, build in providers:
        print(f"--- {name} ---")
        try:
            model = build()
            response = model.invoke("Say hello in exactly five words.")
            print(response.content)
        except Exception as e:
            print(f"FAILED: {e}")
