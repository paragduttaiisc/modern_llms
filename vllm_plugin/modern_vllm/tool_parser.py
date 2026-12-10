"""OpenAI tool calls for our chat format (`vllm serve ... --enable-auto-tool-choice
--tool-call-parser modern`).

The model writes each call as `<|tool_start|>{"name": ..., "arguments": {...}}<|tool_end|>`
(utils/chat.py), which is Hermes' `<tool_call>{json}</tool_call>` with other tags, so
this reuses vLLM's Hermes parser (complete and streaming) with our tokens. The tags
are special tokens; Hermes' `adjust_request` already turns off `skip_special_tokens`
when the request has tools. `structural_tag_model` is cleared: xgrammar's built-in
Hermes structural tag would constrain generation to `<tool_call>` tags.

Reasoning: `<think>`/`</think>` are the same strings as Qwen3's, so vLLM's `qwen3`
reasoning parser works as is (`--reasoning-parser qwen3`).
"""
import regex as re
from vllm.tool_parsers.hermes_tool_parser import Hermes2ProToolParser

TOOL_START, TOOL_END = "<|tool_start|>", "<|tool_end|>"


class ModernToolParser(Hermes2ProToolParser):
    structural_tag_model = None
    supports_required_and_named = False      # required/named fall back to the auto path
    tool_call_start_token = TOOL_START
    tool_call_end_token = TOOL_END
    tool_call_regex = re.compile(
        re.escape(TOOL_START) + r"(.*?)" + re.escape(TOOL_END) + "|" + re.escape(TOOL_START) + r"(.*)",
        re.DOTALL)
