# Merge a saved LoRA adapter (a train.py checkpoint or <dir>/lora) into 16-bit weights that
# export.sh converts to GGUF. The first merge downloads the full-precision base (~16 GB).
#   python training/merge.py "fine tuning/train/abuffaloherd/checkpoints/checkpoint-759" "fine tuning/train/abuffaloherd/merged-e1"
import sys

from unsloth import FastLanguageModel


def main() -> None:
    if len(sys.argv) != 3:
        sys.exit("usage: merge.py <adapter dir> <out dir>")
    adapter, out = sys.argv[1], sys.argv[2]
    # The adapter's config names its base, so this loads base and LoRA together
    model, tok = FastLanguageModel.from_pretrained(adapter, max_seq_length=2560, load_in_4bit=True)
    model.save_pretrained_merged(out, tok, save_method="merged_16bit")
    print(f"merged {adapter} > {out}")


if __name__ == "__main__":
    main()
