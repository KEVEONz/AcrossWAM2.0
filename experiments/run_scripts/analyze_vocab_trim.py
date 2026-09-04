#!/usr/bin/env python3
"""Stage 3-L3 assessment: what would trimming `embed_tokens` actually cost?

`embed_tokens` is 311.2M of the 2144M deployment model purely because Qwen ships a
151,936-row vocabulary. The plan's L3 lever is to re-embed onto a ~32k vocabulary for
about -246M. The risk it trades against is open-vocabulary generalization: a smaller
vocabulary is only free if it still tokenizes instructions the model was never trained
on.

So measure the demand side. Tokenize every instruction template RoboTwin ships, over all
tasks and both the `seen` and `unseen` pools, and ask:

  - how many distinct token ids does the benchmark actually touch
  - how high do those ids reach into the 151,936 rows
  - what would a frequency-ranked vocabulary have to keep to cover them
  - does the `unseen` pool reach for anything the `seen` pool does not

The last question is the one that matters: if `unseen` needs no ids beyond `seen`, then
this benchmark cannot detect a vocabulary trim at all, and "validated on unseen" would
be a vacuous claim rather than evidence.
"""
import json
import re
from collections import Counter
from pathlib import Path

TASK_DIR = Path("/9950backfile/zhangyafei/RoboTwin/description/task_instruction")
VLM_DIR = "/9950backfile/zhangyafei/LaWAM/results/Checkpoints/qwen3_weights"
SLOT = re.compile(r"\{[^}]*\}")
# Slots are filled at runtime with object names from the scene, so include a
# representative sample rather than dropping them.
SLOT_FILLERS = ["the mug", "the microwave", "the left arm", "the right arm", "the block"]


def expand(template: str) -> list[str]:
    out = []
    for filler in SLOT_FILLERS:
        out.append(SLOT.sub(filler, template))
    return out


def main() -> int:
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(VLM_DIR, trust_remote_code=True)
    vocab_rows = 151936

    pools = {"seen": Counter(), "unseen": Counter()}
    n_templates = {"seen": 0, "unseen": 0}
    tasks = sorted(p.stem for p in TASK_DIR.glob("*.json"))
    words = {"seen": set(), "unseen": set()}
    for task in tasks:
        data = json.loads((TASK_DIR / f"{task}.json").read_text())
        for pool in ("seen", "unseen"):
            for template in data.get(pool, []):
                n_templates[pool] += 1
                words[pool] |= set(re.findall(r"[a-z']+", SLOT.sub(" ", template).lower()))
                for text in expand(template):
                    pools[pool].update(tokenizer(text, add_special_tokens=False)["input_ids"])

    seen_ids, unseen_ids = set(pools["seen"]), set(pools["unseen"])
    all_ids = seen_ids | unseen_ids
    print(f"tasks: {len(tasks)}   templates: seen={n_templates['seen']} unseen={n_templates['unseen']}")
    print(f"unique English words: seen={len(words['seen'])} unseen={len(words['unseen'])} "
          f"union={len(words['seen'] | words['unseen'])}")
    print()
    print(f"vocabulary rows in the checkpoint      : {vocab_rows:,}")
    print(f"distinct token ids the benchmark uses  : {len(all_ids):,} "
          f"({100 * len(all_ids) / vocab_rows:.2f}% of rows)")
    print(f"highest token id reached               : {max(all_ids):,}")
    print(f"ids below 32,768                       : {sum(1 for i in all_ids if i < 32768)}/{len(all_ids)}")
    above = sorted(i for i in all_ids if i >= 32768)
    print(f"ids at or above 32,768                 : {len(above)} {above[:12]}")

    print()
    only_unseen = unseen_ids - seen_ids
    print(f"token ids used by `unseen` but not `seen`: {len(only_unseen)}")
    if only_unseen:
        decoded = [tokenizer.decode([i]) for i in sorted(only_unseen)]
        print(f"  {decoded}")

    print(
        "\nreading:\n"
        f"  - the benchmark exercises {len(all_ids)} of {vocab_rows:,} embedding rows, so the\n"
        "    311.2M embedding table is almost entirely dead weight *for this benchmark*\n"
        "  - a trim is therefore free to measure here and would look free, which is exactly\n"
        "    why RoboTwin cannot license the change: the rows a trim removes are the ones\n"
        "    that would carry a genuinely new instruction at deployment, and this task suite\n"
        f"    never asks for them ({len(only_unseen)} ids separate `unseen` from `seen`)\n"
        "  - so L3's -246M is real but its risk is unfalsifiable on RoboTwin; it needs an\n"
        "    out-of-distribution instruction set to be decidable"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
