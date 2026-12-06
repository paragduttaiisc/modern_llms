"""Chat format for SFT, inference and evals (ChatML + tool and think tokens).

One conversation renders as:

    <|im_start|>system
    {system text}

    # Tools
    [{tool schema}, ...]                       (only when tools are given)

    /no_think                                  (or /think)<|im_end|>
    <|im_start|>user
    {text}<|im_end|>
    <|im_start|>assistant
    <think>
    {reasoning}                                (empty in no-think mode)
    </think>

    {answer}<|tool_start|>{"name": ..., "arguments": {...}}<|tool_end|><|im_end|>
    <|im_start|>tool
    <|tool_response_start|>{result}<|tool_response_end|><|im_end|>

- **System turn:** always present, because the mode flag lives there.
- **Assistant turns:** a turn may have any of an answer, tool calls (one or more, for parallel calls) and reasoning.
- **Tool turns:** consecutive tool messages (the results of parallel calls) share one turn.
- **Code execution:** a tool named `python`.
- **Reasoning:** shown only in think mode, and only for assistant turns after the last user message, as in Qwen3. Earlier turns get an empty think block, because inference doesn't keep old reasoning in the history. In think mode, those earlier turns are also left out of the loss: their stripped form isn't what the model should learn to write.

Message schema (the HF one): `{"role": "system" | "user" | "assistant" | "tool", "content": str, "reasoning_content": str, "tool_calls": [{"name", "arguments"}]}`, plus an optional `"train": False` on assistant turns to leave them out of the loss. OpenAI-style `{"type": "function", "function": {...}}` calls and JSON-string arguments are accepted too.

- **Python vs Jinja:** `render_text` (Python) is the reference, and `CHAT_TEMPLATE` (Jinja, installed in the tokenizer config for `apply_chat_template`, lm-eval and vLLM) produces the same text. `tests_chat()` checks that they agree.
- **Loss mask:** `render` tokenizes the whole text in one pass, so the ids equal `apply_chat_template`'s. The mask comes from character spans: it is 1 on assistant output, from `<think>` through the closing `<|im_end|>`, including tool calls.
"""
import json
import re
from typing import Any

IM_START, IM_END = "<|im_start|>", "<|im_end|>"
THINK, END_THINK = "<think>", "</think>"
TOOL_START, TOOL_END = "<|tool_start|>", "<|tool_end|>"
RESP_START, RESP_END = "<|tool_response_start|>", "<|tool_response_end|>"
STOP_TOKENS = (IM_END, "<|endoftext|>")
# Any special-token string inside message text would be parsed as that
# token, letting data forge turns. Such samples must be dropped or escaped.
SPECIAL_RE = re.compile(r"<\|[a-z_0-9]+\|>|</?think>")


def _call_text(c: dict) -> str:
    """One tool call as `{"name": ..., "arguments": ...}` text. Arguments
    given as a (JSON) string are inserted as is, so the text matches the
    Jinja template, which can't parse JSON; the SFT builder normalizes
    them to dicts first."""
    f = c.get("function", c)
    args = f.get("arguments", {})
    args = args if isinstance(args, str) else _dumps(args)
    return '{"name": ' + _dumps(f["name"]) + ', "arguments": ' + args + "}"


def _dumps(x: Any) -> str:
    # Same as the Jinja `tojson` filter in transformers' chat templates
    return json.dumps(x, ensure_ascii=False)


def render_text(messages: list[dict], tools: list | None = None,
                enable_thinking: bool = False,
                add_generation_prompt: bool = False,
                ) -> tuple[str, list[tuple[int, int]]]:
    """The conversation as text, and the character spans to train on."""
    out: list[str] = []
    spans: list[tuple[int, int]] = []
    pos = 0

    def emit(s: str, train: bool = False):
        nonlocal pos
        if train and s:
            spans.append((pos, pos + len(s)))
        out.append(s)
        pos += len(s)

    msgs = list(messages)
    system = ""
    if msgs and msgs[0]["role"] == "system":
        system = msgs[0].get("content") or ""
        msgs = msgs[1:]
    parts = [system] if system else []
    if tools:
        parts.append("# Tools\n" + _dumps(tools))
    parts.append("/think" if enable_thinking else "/no_think")
    emit(f"{IM_START}system\n" + "\n\n".join(parts) + f"{IM_END}\n")

    last_user = max((i for i, m in enumerate(msgs) if m["role"] == "user"),
                    default=-1)
    i = 0
    while i < len(msgs):
        m = msgs[i]
        role = m["role"]
        if role == "user":
            emit(f"{IM_START}user\n{m.get('content') or ''}{IM_END}\n")
        elif role == "assistant":
            current = i > last_user
            reasoning = (m.get("reasoning_content") or "").strip() \
                if current and enable_thinking else ""
            body = f"{THINK}\n{reasoning}\n{END_THINK}\n\n" if reasoning \
                else f"{THINK}\n\n{END_THINK}\n\n"
            body += (m.get("content") or "").strip()
            for c in m.get("tool_calls") or []:
                body += TOOL_START + _call_text(c) + TOOL_END
            emit(f"{IM_START}assistant\n")
            # "train": False keeps a turn out of the loss (e.g. in-context
            # examples in agent trajectories); Python-only, not in Jinja
            emit(body + IM_END, train=(current or not enable_thinking)
                 and m.get("train", True))
            emit("\n")
        elif role == "tool":
            emit(f"{IM_START}tool\n")
            while i < len(msgs) and msgs[i]["role"] == "tool":
                c = msgs[i].get("content")
                emit(RESP_START + (c if isinstance(c, str) else _dumps(c))
                     + RESP_END)
                i += 1
            emit(f"{IM_END}\n")
            continue
        else:
            raise ValueError(f"unknown role {role!r}")
        i += 1
    if add_generation_prompt:
        emit(f"{IM_START}assistant\n")
        if not enable_thinking:
            # The prefill stops at </think>: how the "\n\n" after it
            # tokenizes depends on what follows (one token before a tool
            # call, two before text), so the model writes it
            emit(f"{THINK}\n\n{END_THINK}")
    return "".join(out), spans


def render(tokenizer, messages: list[dict], tools: list | None = None,
           enable_thinking: bool = False, add_generation_prompt: bool = False,
           ) -> tuple[list[int], list[int]]:
    """Token ids and the 0/1 loss mask (1 = train on this token)."""
    text, spans = render_text(messages, tools, enable_thinking,
                              add_generation_prompt)
    enc = tokenizer(text, add_special_tokens=False,
                    return_offsets_mapping=True)
    mask = []
    k = 0
    for start, _ in enc["offset_mapping"]:
        while k < len(spans) and spans[k][1] <= start:
            k += 1
        mask.append(int(k < len(spans) and spans[k][0] <= start))
    return enc["input_ids"], mask


def has_special_text(messages: list[dict], tools: list | None = None) -> bool:
    """True if any text would be parsed as a special token."""
    texts = [_dumps(tools)] if tools else []
    for m in messages:
        for k in ("content", "reasoning_content"):
            v = m.get(k)
            if v:
                texts.append(v if isinstance(v, str) else _dumps(v))
        texts += [_call_text(c) for c in m.get("tool_calls") or []]
    return any(SPECIAL_RE.search(t) for t in texts)


_CALL_RE = re.compile(re.escape(TOOL_START) + r"(.*?)" + re.escape(TOOL_END),
                      re.DOTALL)


def parse_assistant(text: str) -> dict:
    """Split generated assistant text (special tokens kept) into
    {"reasoning_content", "content", "tool_calls"}. Unparseable calls are
    kept as {"raw": ...}."""
    text = text.split(IM_END)[0]
    reasoning = ""
    if THINK in text and END_THINK in text:
        pre, rest = text.split(THINK, 1)
        reasoning, text = rest.split(END_THINK, 1)
        text = pre + text
    calls = []
    for raw in _CALL_RE.findall(text):
        try:
            calls.append(json.loads(raw))
        except json.JSONDecodeError:
            calls.append({"raw": raw})
    content = _CALL_RE.sub("", text).strip()
    return {"reasoning_content": reasoning.strip(), "content": content,
            "tool_calls": calls}


# Jinja equivalent of render_text, for tokenizer.apply_chat_template.
# Variables: messages, tools, enable_thinking, add_generation_prompt. All
# text, newlines included, is emitted through {{ }} expressions, and the
# template source has no whitespace between tags, so transformers'
# trim_blocks / lstrip_blocks settings can't change the output.
CHAT_TEMPLATE = (
    "{% set think = enable_thinking is defined and enable_thinking %}"
    "{% set ns = namespace(system='', start=0, last_user=-1) %}"
    "{% if messages and messages[0]['role'] == 'system' %}"
    "{% set ns.system = messages[0]['content'] or '' %}{% set ns.start = 1 %}"
    "{% endif %}"
    "{% set msgs = messages[ns.start:] %}"
    "{% for m in msgs %}{% if m['role'] == 'user' %}"
    "{% set ns.last_user = loop.index0 %}{% endif %}{% endfor %}"
    "{{ '<|im_start|>system\n' }}"
    "{% if ns.system %}{{ ns.system }}{% endif %}"
    "{% if tools %}{% if ns.system %}{{ '\n\n' }}{% endif %}"
    "{{ '# Tools\n' }}{{ tools | tojson }}{% endif %}"
    "{% if ns.system or tools %}{{ '\n\n' }}{% endif %}"
    "{{ '/think' if think else '/no_think' }}{{ '<|im_end|>\n' }}"
    "{% for m in msgs %}"
    "{% if m['role'] == 'user' %}"
    "{{ '<|im_start|>user\n' }}{{ m['content'] or '' }}{{ '<|im_end|>\n' }}"
    "{% elif m['role'] == 'assistant' %}"
    "{% set r = '' %}"
    "{% if think and loop.index0 > ns.last_user and m['reasoning_content'] %}"
    "{% set r = m['reasoning_content'] | trim %}{% endif %}"
    "{{ '<|im_start|>assistant\n<think>\n' }}"
    "{% if r %}{{ r }}{{ '\n' }}{% else %}{{ '\n' }}{% endif %}"
    "{{ '</think>\n\n' }}{{ (m['content'] or '') | trim }}"
    "{% for c in (m['tool_calls'] or []) %}"
    "{% set f = c['function'] if c['function'] is defined else c %}"
    "{% set a = f['arguments'] if f['arguments'] is defined else {} %}"
    "{{ '<|tool_start|>{\"name\": ' }}{{ f['name'] | tojson }}"
    "{{ ', \"arguments\": ' }}{{ a if a is string else a | tojson }}"
    "{{ '}<|tool_end|>' }}"
    "{% endfor %}"
    "{{ '<|im_end|>\n' }}"
    "{% elif m['role'] == 'tool' %}"
    "{% if loop.first or msgs[loop.index0 - 1]['role'] != 'tool' %}"
    "{{ '<|im_start|>tool\n' }}{% endif %}"
    "{{ '<|tool_response_start|>' }}"
    "{{ m['content'] if m['content'] is string else m['content'] | tojson }}"
    "{{ '<|tool_response_end|>' }}"
    "{% if loop.last or msgs[loop.index0 + 1]['role'] != 'tool' %}"
    "{{ '<|im_end|>\n' }}{% endif %}"
    "{% endif %}"
    "{% endfor %}"
    "{% if add_generation_prompt %}{{ '<|im_start|>assistant\n' }}"
    "{% if not think %}{{ '<think>\n\n</think>' }}{% endif %}{% endif %}"
)
