"""Serve the larger model as a teacher on the CPU: how likely is each verdict, given the student's own words so far?"""

import argparse
import json
import queue
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import torch


class Teacher:
    def __init__(self, path):
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(path)
        self.model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16).eval()
        for weight in self.model.parameters():      # from the shared file cache into local memory
            weight.data = weight.data.clone()
        self.yes, self.no = (self.tokenizer(f" {w}", add_special_tokens=False)["input_ids"][0] for w in ("yes", "no"))

        first = lambda words: [self.tokenizer(w, add_special_tokens=False)["input_ids"][0] for w in words]
        self.openers = first(["yes", "Yes"]), first(["no", "No"])

    def run(self, rows, places):
        """Logits at the given places of every row of tokens."""
        width = max(map(len, rows))
        tokens = torch.tensor([r + [self.tokenizer.pad_token_id] * (width - len(r)) for r in rows])
        mask = torch.tensor([[1] * len(r) + [0] * (width - len(r)) for r in rows])
        hidden = self.model.model(tokens, attention_mask=mask, use_cache=False).last_hidden_state
        return [self.model.lm_head(hidden[row, spots]).float() for row, spots in enumerate(places)]

    def head(self, question):
        return self.tokenizer(self.tokenizer.apply_chat_template([dict(role="user", content=question)], add_generation_prompt=True,
                                                                 tokenize=False, enable_thinking=False), add_special_tokens=False)["input_ids"]

    @torch.inference_mode()
    def ask(self, questions):
        """P(yes) for plain yes-or-no questions."""
        rows = [self.head(q) for q in questions]
        found = []
        for logits in self.run(rows, [[len(r) - 1] for r in rows]):
            yes, no = (logits[0].softmax(-1)[ids].sum() for ids in self.openers)
            found.append(round(float(yes / (yes + no)), 4))
        return found

    @torch.inference_mode()
    def score(self, items):
        """items: (question, [(name, student said yes)]). Returns P(yes) for every name, each given the earlier verdicts."""
        rows, places = [], []
        for question, verdicts in items:
            ids, spots = self.head(question), []
            for name, said in verdicts:
                ids = ids + self.tokenizer(f"{name} | wanted", add_special_tokens=False)["input_ids"]
                spots.append(len(ids) - 1)
                ids = ids + [self.yes if said else self.no] + self.tokenizer("\n", add_special_tokens=False)["input_ids"]
            rows.append(ids)
            places.append(spots)
        found = []
        for logits in self.run(rows, places):
            found.append([round(v, 4) for v in logits[:, [self.yes, self.no]].softmax(-1)[:, 0].tolist()])
        return found


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    parser.add_argument("--port", type=int, default=8140)
    args = parser.parse_args()
    teacher, waiting = Teacher(args.model), queue.Queue()

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            job = dict(items=json.loads(self.rfile.read(int(self.headers["Content-Length"]))), done=threading.Event())
            waiting.put(job)
            job["done"].wait()
            body = json.dumps(job["found"]).encode()
            self.send_response(200 if job["found"] is not None else 500)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *_):
            pass
    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    print("ready", flush=True)
    while True:      # torch stays on the main thread
        job, start = waiting.get(), time.time()
        try:
            job["found"] = (teacher.ask if isinstance(job["items"][0], str) else teacher.score)(job["items"])
        except Exception as error:
            print(repr(error), flush=True)
            job["found"] = None
        job["done"].set()
        print(f"{len(job['items'])} scored in {time.time() - start:.1f} s", flush=True)


if __name__ == "__main__":
    main()
