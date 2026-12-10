"""Generate text with a trained checkpoint and measure decoding throughput.

Two modes:

* Default: sample from the model through a HuggingFace `text-generation`
  pipeline (beam sampling with repetition penalties), then print the text and
  the tokens/second of a timed second run. `--use-cache` turns on the KV
  cache, which for MLA stores the compressed latent instead of full K/V.
* `--chat` (SFT checkpoints): render the prompt in the chat format
  (utils/chat.py), generate until `<|im_end|>`, and print the reasoning,
  answer and parsed tool calls. `--think` switches to reasoning mode,
  `--tools tools.json` offers tools, `--interactive` keeps a multi-turn
  conversation going (tool results are typed in when the model calls one).

    python infer.py --save-dir=outputs/checkpoint-xxx --prompt "Hello" \
        --use-cache --max-new-tokens=256 --temperature=0.9 \
        --num-return-sequences=3

    # SFT checkpoints: chat (add --think, --tools=tools.json, --interactive)
    python infer.py --save-dir=models/<SFTRun>/checkpoint-xxx --chat \
        --prompt "What is 17 * 23?" --think

Self-speculative decoding with multi-token prediction heads, Matryoshka
drafts and CUDA-graph decoding are on the `dev` branch.
"""
import argparse
import json
import time

import torch
from transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    GenerationConfig,
    pipeline,
    set_seed,
)

from model import Model, ModelConfig
from utils import get_tokenizer
from utils.chat import STOP_TOKENS, parse_assistant, render


@torch.no_grad()
def run_chat(model, tokenizer, args: argparse.Namespace):
    """Chat in the SFT format: one turn, or a loop with --interactive."""
    tools = None
    if args.tools:
        with open(args.tools) as f:
            tools = json.load(f)
    messages = [{"role": "system", "content": args.system}] \
        if args.system else []
    stop = [tokenizer.convert_tokens_to_ids(t) for t in STOP_TOKENS]
    user = args.prompt
    while True:
        if user is not None:
            messages.append({"role": "user", "content": user})
        ids, _ = render(tokenizer, messages, tools, args.think,
                        add_generation_prompt=True)
        x = torch.tensor([ids], device=args.device)
        sample = args.temperature > 0
        t0 = time.perf_counter()
        out = model.generate(
            x, max_new_tokens=args.max_new_tokens, eos_token_id=stop,
            pad_token_id=stop[-1], do_sample=sample, use_cache=True,
            temperature=args.temperature if sample else None,
            top_p=args.top_p if sample else None)
        new = out[0, x.shape[1]:].tolist()
        dt = time.perf_counter() - t0
        text = tokenizer.decode(new, skip_special_tokens=False)
        if not args.think:
            # The generation prompt prefilled the empty think block
            text = "<think>\n\n</think>" + text
        turn = parse_assistant(text)
        if turn["reasoning_content"]:
            print(f"[reasoning]\n{turn['reasoning_content']}\n")
        if turn["content"]:
            print(f"[assistant]\n{turn['content']}")
        for c in turn["tool_calls"]:
            print(f"[tool call] {json.dumps(c, ensure_ascii=False)}")
        print(f"({len(new)} tokens, {len(new) / dt:.1f} tok/s)")
        messages.append({"role": "assistant", **turn})
        if not args.interactive:
            return
        if turn["tool_calls"]:
            for c in turn["tool_calls"]:
                result = input(f"result of {c.get('name', '?')}> ")
                messages.append({"role": "tool", "content": result})
            user = None
            continue
        try:
            user = input("\nuser> ")
        except EOFError:
            return


def main(args: argparse.Namespace):
    """Load the checkpoint in `args.save_dir` and run the chosen mode."""
    # Register and load model. Registering the custom config/model classes
    # lets HF's Auto* machinery (used by the pipeline) recognize the
    # "modern_transformer" model type.
    AutoConfig.register("modern_transformer", ModelConfig)
    AutoModelForCausalLM.register(ModelConfig, Model)
    model = Model.from_pretrained(args.save_dir)
    if args.chat and args.device.startswith("cuda"):
        # the MoE grouped_mm needs bf16
        model = model.to(torch.bfloat16)  # pyright: ignore[reportArgumentType]
    model = model.to(args.device)
    model.eval()
    tokenizer = get_tokenizer()
    if args.chat:
        run_chat(model, tokenizer, args)
        return
    generation_config = GenerationConfig(
        max_new_tokens=args.max_new_tokens,
        num_return_sequences=args.num_return_sequences,
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=tokenizer.eos_token_id,
        no_repeat_ngram_size=3,
        repetition_penalty=1.2,
        num_beams=5,
        use_cache=args.use_cache,
        temperature=args.temperature,
        do_sample=True,
    )
    generator = pipeline(
        'text-generation',
        model=model,
        tokenizer=tokenizer,
        clean_up_tokenization_spaces=False,
        device=args.device,
    )
    # The first call doubles as a warm-up; the timed run comes next.
    print("Generating text " + ("with" if args.use_cache else "without") + " cache...")
    outputs = generator(args.prompt, generation_config=generation_config)
    if args.device.startswith("cuda"):
        start_event = torch.cuda.Event(enable_timing=True)
        end_event = torch.cuda.Event(enable_timing=True)

        start_event.record()
        with torch.no_grad():
            outputs = generator(args.prompt, generation_config=generation_config)
        end_event.record()

        # Force CPU to wait for GPU to finish
        torch.cuda.synchronize()
        elapsed_time_s = start_event.elapsed_time(end_event) / 1000.0
    else:
        # Fallback for CPU execution
        start_time = time.perf_counter()
        with torch.no_grad():
            outputs = generator(args.prompt, generation_config=generation_config)
        elapsed_time_s = time.perf_counter() - start_time

    # Count generated tokens by re-encoding the output text minus the prompt
    # (the pipeline returns text, not token ids).
    prompt_tokens = len(tokenizer.encode(args.prompt))
    total_generated_tokens = 0

    if args.num_return_sequences == 1:
        print(outputs[0]['generated_text'])
        total_generated_tokens = len(tokenizer.encode(outputs[0]['generated_text'])) - prompt_tokens
    else:
        for i, output in enumerate(outputs):
            print(f"Sequence {i+1}:\n{output['generated_text']}\n")
            seq_tokens = len(tokenizer.encode(output['generated_text'])) - prompt_tokens
            total_generated_tokens += seq_tokens

    print("-" * 40)
    print(f"Total Time:         {elapsed_time_s:.3f} seconds")
    print(f"Tokens Generated:   {total_generated_tokens} tokens")
    print(f"Throughput:         {total_generated_tokens / elapsed_time_s:.2f} tokens/second")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate text using a trained transformer model")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--save-dir", type=str, default="models/checkpoint-muon")
    parser.add_argument("--prompt", type=str, default="The river Mississippi")
    parser.add_argument("--max-new-tokens", type=int, default=1000)
    parser.add_argument("--use-cache", action="store_true")
    parser.add_argument("--temperature", type=float, default=0.9)
    parser.add_argument("--num-return-sequences", type=int, default=3)
    parser.add_argument("--chat", action="store_true", help="Chat format of SFT checkpoints: --prompt is the user message; stops at <|im_end|>")
    parser.add_argument("--think", action="store_true", help="With --chat: reasoning mode (the model writes a <think> block first)")
    parser.add_argument("--system", type=str, default=None, help="With --chat: system prompt")
    parser.add_argument("--tools", type=str, default=None, help="With --chat: JSON file with a list of tool schemas to offer")
    parser.add_argument("--interactive", action="store_true", help="With --chat: keep chatting (and type in tool results)")
    parser.add_argument("--top-p", type=float, default=0.95, help="With --chat and --temperature > 0")
    args = parser.parse_args()
    set_seed(args.seed)
    main(args)
