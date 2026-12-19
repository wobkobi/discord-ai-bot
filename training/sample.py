# Send held-out eval prompts to local llama-servers and write a page with each model's reply
# beside the real one, for reading epochs or runs against each other.
#   "fine tuning/train/bin/llama-server.exe" -m "fine tuning/train/gguf/alice-e1.gguf" --jinja -c 4096 -ngl 99 --port 8101
#   python training/sample.py --person alice e1=8101 e2=8102 [--n 40]
# A target can also be a server URL, such as llama-swap on the NAS, with --model naming the model
# it serves; --temps answers each prompt once per temperature, to compare sampling settings:
#   python training/sample.py --person alice live=http://nas:8091/v1 --model alice-persona --temps 0.5,0.8
# Two 8B servers at once need about 11 GB of VRAM; on a 10 GB card run one name at a time.
# Writes <dir>/samples.html. Uses only the standard library, so any Python runs it.
import argparse
import html
import json
import os
import random
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def ask(base: str, messages: list[dict], temperature: float, model: str | None) -> str:
    """One chat completion from an OpenAI-style server at `base` (ending in /v1)."""
    payload = {"messages": messages, "temperature": temperature, "max_tokens": 200}
    if model:
        payload["model"] = model
    body = json.dumps(payload).encode()
    req = urllib.request.Request(
        f"{base}/chat/completions",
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
    ap.add_argument("--model", help="model name to request, for a server that serves several")
    ap.add_argument("--temps", default="0.8", help="comma-separated temperatures (default the bot's 0.8)")
    ap.add_argument("--out", default="samples.html", help="page name, written beside eval.jsonl")
    ap.add_argument("models", nargs="+", help="name=port of a local llama-server, or name=URL")
    args = ap.parse_args()
    temps = [float(t) for t in args.temps.split(",")]
    models = []
    for spec in args.models:
        name, target = spec.split("=", 1)
        base = target.rstrip("/") if "://" in target else f"http://127.0.0.1:{int(target)}/v1"
        for t in temps:
            models.append((f"{name} t{t}" if len(temps) > 1 else name, base, t))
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
        for name, base, temperature in models:
            try:
                replies.append((name, ask(base, prompt, temperature, args.model)))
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
    out = os.path.join(work, args.out)
    with open(out, "w", encoding="utf-8") as f:
        f.write(page)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
