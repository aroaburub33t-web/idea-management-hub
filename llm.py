"""
LLM provider layer.

This is the ONLY file in the application that knows which AI provider is being
used. Everything else calls the neutral functions at the bottom of this file
and never sees a provider SDK, a model name, or a provider-specific response
shape.

To move the application to a different provider, implement a new Provider
subclass here and set LLM_PROVIDER in the environment. No other file changes.

WHAT PORTS CLEANLY
  - structured()  Every score, verdict, SWOT and decision in the application is
                  produced by this one function. It asks the model to return
                  data matching a JSON schema. Any provider with tool/function
                  calling can implement it.
  - chat()        Free conversation, optionally able to finish by returning
                  structured data. Used by the submission and refinement chats.

WHAT DOES NOT PORT AUTOMATICALLY, AND MUST BE DECIDED RATHER THAN ASSUMED
  - research()    Needs live web search. Anthropic provides this server-side.
                  A self-hosted model has no internet access by definition, so
                  a replacement needs a separate search provider, or the market
                  research stage is removed. supports_web_search() reports
                  whether the active provider can do it, so callers can degrade
                  instead of failing.
  - Prompt caching. Provider-specific, and currently unused. The board's six
                  member calls run in parallel, so no call can read an entry
                  another is still writing. The plumbing is kept (a caller may
                  pass cache_first=True) but no caller sets it.
"""

import os
import re
import threading
import time


# ---------------------------------------------------------------------------
# Model roles
# ---------------------------------------------------------------------------
# The application asks for a ROLE, never a model name. Which concrete model
# serves each role is decided here and nowhere else, so re-pointing a role at a
# different model, or at a different provider entirely, is a one-line change.

ROLE_ENV = {
    "scoring":   "MODEL_SCORING",
    "member":    "MODEL_MEMBER",
    "skeptic":   "MODEL_SKEPTIC",
    "chair":     "MODEL_CHAIR",
    "narrative": "MODEL_NARRATIVE",
    "challenge": "MODEL_CHALLENGE",
    "budget":    "MODEL_BUDGET",
    "research":  "MODEL_RESEARCH",
    "chat":      "MODEL_CHAT",
}

ANTHROPIC_DEFAULTS = {
    "scoring":   "claude-sonnet-4-6",
    "member":    "claude-sonnet-4-6",
    "skeptic":   "claude-opus-4-6",
    "chair":     "claude-opus-4-6",
    "narrative": "claude-sonnet-4-6",
    "challenge": "claude-opus-4-6",
    "budget":    "claude-sonnet-4-6",
    "research":  "claude-sonnet-4-6",
    "chat":      "claude-sonnet-4-6",
}


def _env_int(name, default):
    try:
        return max(1, int(os.getenv(name, default)))
    except ValueError:
        return default


API_MAX_INFLIGHT = _env_int("API_MAX_INFLIGHT", 40)
_INFLIGHT = threading.Semaphore(API_MAX_INFLIGHT)


# ---------------------------------------------------------------------------
# Usage accounting
# ---------------------------------------------------------------------------
# Kept here because token counts arrive on the provider's own response object.
# The rest of the application reads only the neutral report.

_USAGE_LOCK = threading.Lock()
_USAGE = {}

PRICE_PER_MTOK = {
    "claude-sonnet-4-6": {"in": float(os.getenv("PRICE_SONNET_IN", 3.0)),
                          "out": float(os.getenv("PRICE_SONNET_OUT", 15.0))},
    "claude-opus-4-6":   {"in": float(os.getenv("PRICE_OPUS_IN", 15.0)),
                          "out": float(os.getenv("PRICE_OPUS_OUT", 75.0))},
}
_DEFAULT_PRICE = {"in": 3.0, "out": 15.0}


def _record_usage(model, counts):
    with _USAGE_LOCK:
        e = _USAGE.setdefault(model, {"calls": 0, "input": 0, "output": 0,
                                      "cacheRead": 0, "cacheWrite": 0})
        e["calls"] += 1
        for k in ("input", "output", "cacheRead", "cacheWrite"):
            e[k] += counts.get(k, 0)


def usage_report():
    with _USAGE_LOCK:
        snapshot = {m: dict(v) for m, v in _USAGE.items()}
    total = 0.0
    per_model = {}
    for model, e in snapshot.items():
        p = PRICE_PER_MTOK.get(model, _DEFAULT_PRICE)
        cost = (e["input"] * p["in"]
                + e["cacheRead"] * p["in"] * 0.10
                + e["cacheWrite"] * p["in"] * 1.25
                + e["output"] * p["out"]) / 1_000_000
        per_model[model] = {**e, "estimatedCostUsd": round(cost, 4)}
        total += cost
    return {
        "models": per_model,
        "totalCalls": sum(e["calls"] for e in snapshot.values()),
        "estimatedCostUsd": round(total, 4),
        "note": "Estimate. Verify prices against current provider pricing before quoting.",
    }


def reset_usage():
    with _USAGE_LOCK:
        _USAGE.clear()


# ---------------------------------------------------------------------------
# Provider interface
# ---------------------------------------------------------------------------

class Provider:
    """Implement these four methods to support a new provider."""

    name = "abstract"

    def model_for(self, role):
        raise NotImplementedError

    def supports_web_search(self):
        return False

    def structured(self, role, system, content, schema, tool_name, max_tokens, cache_first=False):
        """Return a dict conforming to `schema`."""
        raise NotImplementedError

    def chat(self, role, system, messages, schema=None, tool_name=None, max_tokens=900):
        """Return {"done": False, "reply": str} or {"done": True, "data": dict}."""
        raise NotImplementedError

    def research(self, role, system, content, schema, tool_name, max_tokens, max_searches=4):
        """Structured call with live web search. Raise if unsupported."""
        raise NotImplementedError


class AnthropicProvider(Provider):
    """The only provider-specific code in the application."""

    name = "anthropic"

    def __init__(self):
        self._client = None
        self._lock = threading.Lock()

    # -- plumbing ----------------------------------------------------------
    def _sdk(self):
        import anthropic
        with self._lock:
            if self._client is None:
                key = (os.getenv("ANTHROPIC_API_KEY") or "").strip()
                if not key:
                    raise RuntimeError(
                        "No API key found. Put ANTHROPIC_API_KEY=... in your .env file.")
                self._client = anthropic.Anthropic(api_key=key)
        return self._client

    def model_for(self, role):
        return os.getenv(ROLE_ENV.get(role, ""), "") or ANTHROPIC_DEFAULTS[role]

    def supports_web_search(self):
        return True

    def _call(self, max_retries=5, **kwargs):
        """Retry on rate limits, cap global concurrency, record usage."""
        import anthropic
        delay = 4.0
        with _INFLIGHT:
            for attempt in range(max_retries):
                try:
                    resp = self._sdk().messages.create(**kwargs)
                    u = getattr(resp, "usage", None)
                    if u is not None:
                        _record_usage(kwargs.get("model", "unknown"), {
                            "input": getattr(u, "input_tokens", 0) or 0,
                            "output": getattr(u, "output_tokens", 0) or 0,
                            "cacheRead": getattr(u, "cache_read_input_tokens", 0) or 0,
                            "cacheWrite": getattr(u, "cache_creation_input_tokens", 0) or 0,
                        })
                    return resp
                except anthropic.RateLimitError as e:
                    if attempt == max_retries - 1:
                        raise
                    wait = delay
                    try:
                        ra = e.response.headers.get("retry-after")
                        if ra:
                            wait = float(ra)
                    except Exception:
                        pass
                    print(f"[rate-limit] waiting {wait:.0f}s then retrying "
                          f"({attempt+1}/{max_retries})")
                    time.sleep(wait)
                    delay = min(delay * 2, 60)
        raise RuntimeError("exhausted retries")

    @staticmethod
    def _blocks(content, cache_first):
        """Turn neutral content into message blocks.

        `content` is either a string, or a list of (text, cacheable) pairs.
        Cache hints are advisory: a provider without caching ignores them.
        """
        if isinstance(content, str):
            content = [(content, cache_first)]
        out = []
        for text, cacheable in content:
            block = {"type": "text", "text": text}
            if cacheable:
                block["cache_control"] = {"type": "ephemeral"}
            out.append(block)
        return out

    @staticmethod
    def _tool_input(resp, tool_name):
        for block in resp.content:
            if getattr(block, "type", None) == "tool_use" and block.name == tool_name:
                return dict(block.input)
        raise RuntimeError(f"model did not return '{tool_name}'")

    @staticmethod
    def _text(resp):
        return "".join(b.text for b in resp.content
                       if getattr(b, "type", None) == "text")

    # -- interface ---------------------------------------------------------
    def structured(self, role, system, content, schema, tool_name, max_tokens, cache_first=False):
        resp = self._call(
            model=self.model_for(role),
            max_tokens=max_tokens,
            system=system,
            messages=[{"role": "user", "content": self._blocks(content, cache_first)}],
            tools=[{"name": tool_name, "description": f"Record the {tool_name}.",
                    "input_schema": schema}],
            tool_choice={"type": "tool", "name": tool_name},
        )
        return self._tool_input(resp, tool_name)

    def chat(self, role, system, messages, schema=None, tool_name=None, max_tokens=900):
        kwargs = dict(model=self.model_for(role), max_tokens=max_tokens,
                      system=system, messages=messages)
        if schema and tool_name:
            kwargs["tools"] = [{"name": tool_name,
                                "description": f"Record the {tool_name}.",
                                "input_schema": schema}]
            kwargs["tool_choice"] = {"type": "auto"}
        resp = self._call(**kwargs)
        for block in resp.content:
            if getattr(block, "type", None) == "tool_use":
                return {"done": True, "data": dict(block.input)}
        return {"done": False, "reply": self._text(resp)}

    def research(self, role, system, content, schema, tool_name, max_tokens, max_searches=4):
        """Two-phase: search freely, then record findings in one structured call.
        Kept in the provider because the search tool is provider-specific."""
        model = self.model_for(role)
        messages = [{"role": "user", "content": self._blocks(content, False)}]
        search_tool = {"type": "web_search_20250305", "name": "web_search",
                       "max_uses": max_searches}
        record_tool = {"name": tool_name, "description": f"Record the {tool_name}.",
                       "input_schema": schema}
        resp = self._call(model=model, max_tokens=max_tokens, system=system,
                          messages=messages, tools=[search_tool, record_tool])
        # let the model search until it is ready to record
        for _ in range(max_searches + 2):
            recorded = None
            for block in resp.content:
                if getattr(block, "type", None) == "tool_use" and block.name == tool_name:
                    recorded = dict(block.input)
            if recorded is not None:
                return recorded
            if getattr(resp, "stop_reason", None) != "tool_use":
                break
            messages.append({"role": "assistant", "content": resp.content})
            messages.append({"role": "user",
                             "content": f"Now call {tool_name} with your findings."})
            resp = self._call(model=model, max_tokens=max_tokens, system=system,
                              messages=messages, tools=[search_tool, record_tool])
        return self._tool_input(resp, tool_name)


class DemoProvider(Provider):
    """Offline demo. Returns made-up answers in exactly the shape each schema asks
    for, so the whole pipeline, dashboard and reports run with no API key and no
    network. Answers are deterministic (same idea, same result) and are NOT real
    model output. Never use for real decisions."""

    name = "demo"

    _TEXT = [
        "Clear link to a stated goal, but the scope needs a pilot before any wider rollout.",
        "The benefit is believable if the team can show a baseline first.",
        "Delivery looks realistic with current systems; the main unknown is vendor lead time.",
        "Adoption is the real risk: the people who must change how they work are not named.",
        "Cost band and claimed value roughly match; ask for one measurable target.",
        "A small, reversible first step keeps the risk low.",
    ]

    def model_for(self, role):
        return f"demo-{role}"

    def supports_web_search(self):
        return True   # pretend, so the research stage runs in the demo

    @staticmethod
    def _seed(*parts):
        import hashlib
        return int(hashlib.sha1("|".join(map(str, parts)).encode()).hexdigest(), 16)

    def _fake(self, schema, key, seed):
        t = schema.get("type")
        if "enum" in schema:
            opts = schema["enum"]
            return opts[seed % len(opts)]
        if t == "object":
            props = schema.get("properties", {})
            return {k: self._fake(v, k, self._seed(seed, k)) for k, v in props.items()}
        if t == "array":
            n = 2 + seed % 3
            return [self._fake(schema.get("items", {"type": "string"}), key, self._seed(seed, i)) for i in range(n)]
        if t in ("number", "integer"):
            lo, hi = schema.get("minimum", 0), schema.get("maximum", 5)
            span = hi - lo
            v = lo + span * (0.25 + (seed % 65) / 100)        # spread across the range
            return round(v * 2) / 2 if t == "number" else int(round(v))
        if t == "boolean":
            return bool(seed % 2)
        if key == "tags":
            return ["automation", "customer experience", "cost saving", "data", "quick win", "pilot"][seed % 6]
        return self._TEXT[seed % len(self._TEXT)]

    def structured(self, role, system, content, schema, tool_name, max_tokens, cache_first=False):
        time.sleep(0.05)
        return self._fake(schema, tool_name, self._seed(role, tool_name, str(content)[:2000]))

    def chat(self, role, system, messages, schema=None, tool_name=None, max_tokens=900):
        if schema and tool_name and len(messages) >= 4:
            return {"done": True, "data": self._fake(schema, tool_name, self._seed(str(messages)))}
        return {"done": False, "reply": "Demo mode: what is the one number that would prove this idea worked?"}

    def research(self, role, system, content, schema, tool_name, max_tokens, max_searches=4):
        return self.structured(role, system, content, schema, tool_name, max_tokens)


class UnsupportedProvider(Provider):
    """Placeholder so an unknown LLM_PROVIDER fails with a clear message at the
    point of use, rather than an AttributeError somewhere confusing."""

    def __init__(self, name):
        self.name = name

    def _fail(self, *a, **k):
        raise RuntimeError(
            f"LLM_PROVIDER is set to '{self.name}', which has no implementation. "
            f"Add a Provider subclass for it in llm.py, or set LLM_PROVIDER=anthropic.")

    model_for = structured = chat = research = _fail


# ---------------------------------------------------------------------------
# Active provider + neutral module-level API
# ---------------------------------------------------------------------------

_PROVIDERS = {"anthropic": AnthropicProvider, "demo": DemoProvider}
_active = None
_active_lock = threading.Lock()


def provider():
    global _active
    with _active_lock:
        if _active is None:
            name = (os.getenv("LLM_PROVIDER") or "anthropic").strip().lower()
            key = os.getenv("ANTHROPIC_API_KEY", "")
            if name == "anthropic" and (not key or "xxxx" in key):
                name = "demo"   # no real key: run the offline demo instead of failing
            cls = _PROVIDERS.get(name)
            _active = cls() if cls else UnsupportedProvider(name)
    return _active


def set_provider(p):
    """Swap the active provider. Used by tests and by any future runtime switch."""
    global _active
    with _active_lock:
        _active = p


def model_for(role):
    return provider().model_for(role)


def supports_web_search():
    return provider().supports_web_search()


def structured(role, system, content, schema, tool_name, max_tokens=1000, cache_first=False):
    return provider().structured(role, system, content, schema, tool_name,
                                 max_tokens, cache_first)


def chat(role, system, messages, schema=None, tool_name=None, max_tokens=900):
    return provider().chat(role, system, messages, schema, tool_name, max_tokens)


def research(role, system, content, schema, tool_name, max_tokens=2000, max_searches=4):
    return provider().research(role, system, content, schema, tool_name,
                               max_tokens, max_searches)


def active_models():
    p = provider()
    try:
        return {role: p.model_for(role) for role in ROLE_ENV}
    except Exception:
        return {}
