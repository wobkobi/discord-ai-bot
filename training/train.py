# QLoRA fine-tune of Llama 3.1 8B Instruct on one person's training set from
# scripts/build-training-set.ts. Loss covers only the assistant reply; the prompt (system
# messages, history, current turn) is context.
#
#   python training/train.py --person alice
#   python training/train.py --person alice --max-steps 30 --limit 2000   (timing trial)
#
# Reads <dir>/train.jsonl and eval.jsonl; writes <dir>/checkpoints (one per epoch, all kept),
# <dir>/lora (the adapter) and <dir>/merged (16-bit weights for export.sh). <dir> defaults to
# "fine tuning/train/<person>".
import argparse
import json
import os
import time

from unsloth import FastLanguageModel  # must import before transformers/trl
from unsloth.chat_templates import train_on_responses_only

from datasets import Dataset
# trl exports these lazily, which Pylance reads as private
from trl import SFTConfig, SFTTrainer  # pyright: ignore[reportPrivateImportUsage]

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BASE = "unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit"
# Requests run up to ~2,200 tokens; leave room for the template and the reply
MAX_LEN = 2560
# Eval records scored each time: 100 takes about a minute on a 3080
EVAL_RECORDS = 100


def load(path: str, limit: int | None) -> list[dict]:
    """Read a JSONL file of {messages: [...]} records, the first `limit` when given."""
    with open(path, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    return rows[:limit] if limit else rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--person", required=True)
    ap.add_argument("--dir", help='data and output folder (default "fine tuning/train/<person>")')
    # One epoch: on the first full run eval loss rose through epoch 2 (3.72, 3.76, 3.80) while
    # train loss fell, so the second pass mostly memorised the person's lines
    ap.add_argument("--epochs", type=float, default=1)
    ap.add_argument("--max-steps", type=int, default=-1)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--no-merge", action="store_true")
    args = ap.parse_args()

    out = os.path.abspath(args.dir or os.path.join(ROOT, "fine tuning", "train", args.person))
    model, tok = FastLanguageModel.from_pretrained(BASE, max_seq_length=MAX_LEN, load_in_4bit=True)
    model = FastLanguageModel.get_peft_model(
        model,
        r=args.rank,
        lora_alpha=args.rank,
        lora_dropout=0,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        use_gradient_checkpointing="unsloth",
        random_state=3407,
    )

    # Rendered with the model's own chat template, which llama-server also applies from the
    # GGUF at inference, so training text and live prompts tokenise the same
    def render(rows: list[dict]) -> Dataset:
        texts = [tok.apply_chat_template(r["messages"], tokenize=False) for r in rows]
        # A record past MAX_LEN would be cut from the end, which is the reply the loss falls on,
        # so it is dropped whole instead. One token spare in case the trainer adds a second BOS.
        kept = [t for t in texts if len(tok(t, add_special_tokens=False).input_ids) < MAX_LEN]
        if len(kept) < len(texts):
            print(f"dropped {len(texts) - len(kept)} records over {MAX_LEN} tokens")
        return Dataset.from_dict({"text": kept})

    train = render(load(os.path.join(out, "train.jsonl"), args.limit))
    evals = render(load(os.path.join(out, "eval.jsonl"), EVAL_RECORDS))
    print(f"train {len(train)}  eval {len(evals)}  > {out}")

    trainer = SFTTrainer(
        model=model,
        processing_class=tok,
        train_dataset=train,
        eval_dataset=evals,
        args=SFTConfig(
            dataset_text_field="text",
            max_length=MAX_LEN,
            # 16 records a step; batch 2 fits a 10 GB card beside the desktop
            per_device_train_batch_size=2,
            gradient_accumulation_steps=8,
            per_device_eval_batch_size=2,
            num_train_epochs=args.epochs,
            max_steps=args.max_steps,
            learning_rate=args.lr,
            lr_scheduler_type="cosine",
            # A float under 1 is a share of all steps (transformers 5 dropped warmup_ratio)
            warmup_steps=0.03,
            logging_steps=10,
            eval_strategy="steps",
            eval_steps=400,
            # A checkpoint per epoch, all kept, so epochs can be compared with merge.py
            save_strategy="epoch",
            optim="adamw_8bit",
            bf16=True,
            output_dir=os.path.join(out, "checkpoints"),
            report_to="none",
            # Windows can't fork; worker processes re-import unsloth and stall
            dataset_num_proc=1,
            dataloader_num_workers=0,
            seed=3407,
        ),
    )
    # Mask everything up to the assistant header, so loss falls on the reply alone. Records hold
    # one assistant turn, so the last user header marks where the reply starts.
    trainer = train_on_responses_only(
        trainer,
        instruction_part="<|start_header_id|>user<|end_header_id|>\n\n",
        response_part="<|start_header_id|>assistant<|end_header_id|>\n\n",
    )

    start = time.time()
    stats = trainer.train()
    print(f"trained in {(time.time() - start) / 60:.1f} min, {stats.global_step} steps")
    print(json.dumps(trainer.evaluate()))

    model.save_pretrained(os.path.join(out, "lora"))
    tok.save_pretrained(os.path.join(out, "lora"))
    if not args.no_merge and args.max_steps < 0:
        model.save_pretrained_merged(os.path.join(out, "merged"), tok, save_method="merged_16bit")


if __name__ == "__main__":
    main()
