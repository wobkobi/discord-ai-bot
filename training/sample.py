# Send held-out eval prompts to local llama-servers and write a page with each model's reply
# beside the real one, for reading epochs or runs against each other.
#   "fine tuning/train/bin/llama-server.exe" -m "fine tuning/train/gguf/aidan-e1.gguf" --jinja -c 4096 -ngl 99 --port 8101
#   python training/sample.py --person abuffaloherd e1=8101 e2=8102 [--n 40]
# Two 8B servers at once need about 11 GB of VRAM; on a 10 GB card run one name at a time.
# Writes <dir>/samples.html. Uses only the standard library, so any Python runs it.
import argparse
import html
import json
import os
import random
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def ask(port: int, messages: list[dict]) -> str:
    """One chat completion from a llama-server on localhost, at the bot's temperature."""
    body = json.dumps({"messages": messages, "temperature": 0.8, "max_tokens": 200}).encode()
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=body,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=120) as res:
        return json.load(res)["choices"][0]["message"]["content"].strip()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--person", required=True)
    ap.add_argument("--dir", help='folder holding eval.jsonl (default "fine tuning/train/<person>")')
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("models", nargs="+", help="name=port for each running llama-server")
    args = ap.parse_args()
    models = [(m.split("=")[0], int(m.split("=")[1])) for m in args.models]
    work = os.path.abspath(args.dir or os.path.join(ROOT, "fine tuning", "train", args.person))

    with open(os.path.join(work, "eval.jsonl"), encoding="utf-8") as f:
        rows = [json.loads(line) for line in f]
    # Fixed seed, so every model and every run answers the same prompts
    picks = random.Random(7).sample(rows, min(args.n, len(rows)))

    cards = []
    for i, r in enumerate(picks):
        prompt = r["messages"][:-1]
        real = r["messages"][-1]["content"]
        said = prompt[-1]["content"]
        history = next((m["content"] for m in prompt if m["content"].startswith("<channel_history>")), "")
        replies = []
        for name, port in models:
            try:
                replies.append((name, ask(port, prompt)))
            except OSError as e:
                replies.append((name, f"(error: {e})"))
        print(f"[{i + 1}/{len(picks)}] {said[:60]!r}")
        rows_html = "".join(
            f"<tr><th>{html.escape(name)}</th><td>{html.escape(text)}</td></tr>" for name, text in replies
        )
        cards.append(
            f"<section><details><summary>history</summary><pre>{html.escape(history[-1500:])}</pre></details>"
            f"<p class=said>{html.escape(said)}</p><table><tr><th>real</th><td>{html.escape(real)}</td></tr>"
            f"{rows_html}</table></section>"
        )

    page = (
        "<!DOCTYPE html><meta charset=utf-8><title>samples</title><style>"
        "body{font:15px system-ui;max-width:820px;margin:2em auto;background:#111;color:#ddd}"
        "section{border:1px solid #333;padding:.8em;margin:1em 0;border-radius:6px}"
        ".said{color:#9cf}th{text-align:left;padding-right:1em;color:#888;vertical-align:top}"
        "pre{white-space:pre-wrap;font-size:12px;color:#999}</style>" + "".join(cards)
    )
    out = os.path.join(work, "samples.html")
    with open(out, "w", encoding="utf-8") as f:
        f.write(page)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
