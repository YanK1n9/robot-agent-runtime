"""Serve the completion checker on the CPU. One model answers with or without its adapter."""

import argparse
import base64
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
import torch

from .checker_model import LoRA, chat, generate, load, resize


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    parser.add_argument("adapter")
    parser.add_argument("--port", type=int, default=8130)
    args = parser.parse_args()
    import cv2
    model, processor = load(args.model, adapter=args.adapter)
    lock = threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            pictures = [resize(cv2.imdecode(np.frombuffer(base64.b64decode(p), np.uint8), cv2.IMREAD_COLOR)[:, :, ::-1])
                        for p in body["images"]]
            inputs = processor(text=[chat(processor, body["prompt"], len(pictures))], images=pictures, return_tensors="pt")
            inputs["pixel_values"] = inputs["pixel_values"].to(torch.bfloat16)
            start = time.time()
            with lock:
                LoRA.enabled = bool(body["tuned"])
                text = generate(model, processor, inputs)[0]
            answer = json.dumps(dict(text=text, seconds=round(time.time() - start, 2))).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(answer)))
            self.end_headers()
            self.wfile.write(answer)

        def log_message(self, *_):
            pass
    ThreadingHTTPServer.request_queue_size = 512
    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    print("ready", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
