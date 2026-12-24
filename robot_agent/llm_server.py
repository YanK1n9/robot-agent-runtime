"""Small OpenAI-compatible chat server that batches concurrent requests on the CPU."""

import argparse
import json
import queue
import re
import threading
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

CALL = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.S)


def parse_message(text):
    """Turn Qwen's tool-call markup into OpenAI tool calls. Bad JSON stays in the content."""
    calls = []
    for index, body in enumerate(CALL.findall(text)):
        try:
            call = json.loads(body)
            calls.append(dict(id=f"call_{index}", type="function", function=dict(
                name=call["name"], arguments=json.dumps(call.get("arguments", {})))))
        except (json.JSONDecodeError, KeyError, TypeError):
            return dict(role="assistant", content=text)
    message = dict(role="assistant", content=CALL.sub("", text).strip())
    if calls:
        message["tool_calls"] = calls
    return message


class PrefixCache:
    """Keeps recent key-value caches so a growing conversation only pays for its new tokens."""

    def __init__(self, size):
        self.size, self.entries = size, []   # newest last: (token ids, [(key, value) per layer])

    def longest(self, ids):
        best, layers = 0, None
        for known, cached in self.entries:
            shared = 0
            for a, b in zip(known, ids):
                if a != b:
                    break
                shared += 1
            if shared > best:
                best, layers = shared, cached
        best = min(best, len(ids) - 1)       # at least one token must run to get logits
        return best, layers

    def add(self, ids, layers):
        self.entries = self.entries[-self.size + 1:] + [(ids, layers)]


def grouped_attention(module, query, key, value, attention_mask, scaling=None, **kwargs):
    """Decode without repeating the cached keys and values for every query head.

    Heads that share keys become extra query positions. The result is the same, but the
    whole cache is no longer copied at every step.
    """
    from torch.nn.functional import scaled_dot_product_attention
    from transformers.integrations.sdpa_attention import sdpa_attention_forward
    batch, heads, length, size = query.shape
    if length > 1:
        return sdpa_attention_forward(module, query, key, value, attention_mask, scaling=scaling, **kwargs)
    out = scaled_dot_product_attention(
        query.reshape(batch, key.shape[1], heads // key.shape[1], size), key, value,
        attn_mask=None if attention_mask is None else attention_mask[..., :key.shape[-2]], scale=scaling)
    return out.reshape(batch, 1, heads, size), None


def roomy_cache(lanes, width, capacity):
    """One batched cache with space for every new token, so decoding never copies old ones."""
    from transformers import DynamicCache
    from transformers.cache_utils import DynamicLayer

    class RoomyLayer(DynamicLayer):
        def update(self, key, value, *args, **kwargs):
            start = self.keys.shape[-2]
            stop = start + key.shape[-2]
            self.room[0][:, :, start:stop], self.room[1][:, :, start:stop] = key, value
            self.keys, self.values = (part[:, :, :stop] for part in self.room)
            return self.keys, self.values

    cache = DynamicCache()
    for index in range(len(lanes[0]["layers"])):
        layer, room = RoomyLayer(), []
        for part in (0, 1):
            _, heads, _, size = lanes[0]["layers"][index][part].shape
            block = lanes[0]["layers"][index][part].new_zeros(len(lanes), heads, capacity, size)
            for row, lane in enumerate(lanes):
                block[row, :, width - len(lane["ids"]):width] = lane["layers"][index][part][0]
            room.append(block)
        layer.lazy_initialization(room[0])
        layer.room = room
        layer.keys, layer.values = (part[:, :, :width] for part in room)
        cache.layers.append(layer)
    return cache


class Batcher:
    """Prefills each request from the best cached prefix, then decodes the batch greedily."""

    def __init__(self, model_path, batch_size, max_wait, cache_size):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(model_path)
        from transformers.masking_utils import ALL_MASK_ATTENTION_FUNCTIONS, sdpa_mask
        from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
        ALL_ATTENTION_FUNCTIONS.register("grouped", grouped_attention)
        ALL_MASK_ATTENTION_FUNCTIONS.register("grouped", sdpa_mask)
        self.model = AutoModelForCausalLM.from_pretrained(model_path, dtype=torch.bfloat16).eval()
        self.model.set_attn_implementation("grouped")
        for weight in self.model.parameters():      # from the shared file cache into local memory
            weight.data = weight.data.clone()
        self.stop = {self.tokenizer.eos_token_id, self.tokenizer.pad_token_id}
        self.batch_size, self.max_wait = batch_size, max_wait
        self.prefixes, self.answers = PrefixCache(cache_size), {}
        self.requests = queue.Queue()

    def run(self):
        while True:
            batch = [self.requests.get()]
            deadline = time.time() + self.max_wait
            while len(batch) < self.batch_size:
                try:
                    batch.append(self.requests.get(timeout=max(0, deadline - time.time())))
                except queue.Empty:
                    break
            try:
                with self.torch.inference_mode():
                    self.generate(batch)
            except Exception as error:  # report the failure to every waiting client
                traceback.print_exc()
                for item in batch:
                    item["error"] = repr(error)
            for item in batch:
                item["done"].set()

    def generate(self, batch):
        start = time.time()
        groups = {}
        for item in batch:
            text = self.tokenizer.apply_chat_template(
                item["messages"], tools=item["tools"], add_generation_prompt=True, tokenize=False,
                enable_thinking=False)
            ids = tuple(self.tokenizer(text)["input_ids"])
            groups.setdefault((ids, item["max_tokens"]), []).append(item)
        fresh = [key for key in groups if key not in self.answers]
        computed = self.prefill_and_decode(fresh) if fresh else 0
        for key, items in groups.items():
            tokens = self.answers[key]
            for item in items:
                item["text"] = self.tokenizer.decode(tokens, skip_special_tokens=True)
                item["usage"] = dict(prompt_tokens=len(key[0]), completion_tokens=len(tokens))
        print(f"batch={len(batch)} new_prompts={len(fresh)} computed_tokens={computed} "
              f"seconds={time.time() - start:.1f}", flush=True)

    def prefill_and_decode(self, keys):
        torch, lanes, computed, start = self.torch, [], 0, time.time()
        from transformers import DynamicCache
        for ids, _ in keys:
            shared, layers = self.prefixes.longest(ids)
            cache = DynamicCache()
            for index, (key, value) in enumerate(layers if shared else ()):
                cache.update(key[:, :, :shared], value[:, :, :shared], index)
            out = self.model(torch.tensor([ids[shared:]]), past_key_values=cache, use_cache=True,
                             logits_to_keep=1)
            computed += len(ids) - shared
            layers = [(layer.keys, layer.values) for layer in out.past_key_values.layers]
            self.prefixes.add(ids, layers)
            lanes.append(dict(ids=ids, layers=layers, next=int(out.logits[0, -1].argmax()), out=[]))

        prefilled = time.time()
        # Left-pad the caches to one length and hide the padding with the attention mask.
        width = max(len(lane["ids"]) for lane in lanes)
        cache = roomy_cache(lanes, width, width + max(limit for _, limit in keys))
        mask = torch.tensor([[0] * (width - len(l["ids"])) + [1] * len(l["ids"]) for l in lanes])
        position = torch.tensor([[len(lane["ids"])] for lane in lanes])
        limits = [limit for _, limit in keys]
        for step in range(max(limits)):
            for lane, limit in zip(lanes, limits):
                if not lane.get("over"):
                    if lane["next"] in self.stop or len(lane["out"]) >= limit:
                        lane["over"] = True
                    else:
                        lane["out"].append(lane["next"])
            if all(lane.get("over") for lane in lanes):
                break
            mask = torch.cat([mask, torch.ones(len(lanes), 1, dtype=mask.dtype)], dim=1)
            out = self.model(torch.tensor([[lane["next"]] for lane in lanes]), attention_mask=mask,
                             position_ids=position + step, past_key_values=cache, use_cache=True)
            for lane, token in zip(lanes, out.logits[:, -1].argmax(-1).tolist()):
                lane["next"] = token
        for key, lane in zip(keys, lanes):
            self.answers[key] = lane["out"]
        print(f"  prefill={prefilled - start:.1f}s decode={time.time() - prefilled:.1f}s "
              f"steps={step} width={width}", flush=True)
        return computed


def handler(batcher, name):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def reply(self, status, body):
            data = json.dumps(body).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            self.reply(200, dict(object="list", data=[dict(id=name, object="model")]))

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            item = dict(messages=body["messages"], tools=body.get("tools"),
                        max_tokens=body.get("max_tokens", 256), done=threading.Event())
            batcher.requests.put(item)
            item["done"].wait()
            if "error" in item:
                return self.reply(500, dict(error=dict(message=item["error"])))
            self.reply(200, dict(object="chat.completion", model=name, usage=item["usage"], choices=[
                dict(index=0, finish_reason="stop", message=parse_message(item["text"]))]))
    return Handler


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    parser.add_argument("--port", type=int, default=8123)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-wait", type=float, default=0.3)
    parser.add_argument("--cache-size", type=int, default=48, help="conversations kept in memory")
    args = parser.parse_args()
    batcher = Batcher(args.model, args.batch_size, args.max_wait, args.cache_size)
    name = args.model.rstrip("/").split("/")[-1]
    ThreadingHTTPServer.request_queue_size = 512      # many environments may ask at the same moment
    server = ThreadingHTTPServer(("127.0.0.1", args.port), handler(batcher, name))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    print("ready", name, flush=True)
    # All torch work stays on the main thread. A second thread would get its own OpenMP team,
    # and the runtime stops spin-waiting once there are more team threads than cores.
    batcher.run()


if __name__ == "__main__":
    main()
