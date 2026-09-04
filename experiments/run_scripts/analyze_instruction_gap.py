#!/usr/bin/env python3
"""How far apart are RoboTwin's `seen` and `unseen` instruction pools, really?

Stage 0 measured no success-rate gap between the two pools. Two very different
conclusions fit that observation:

  (a) the model's language pathway generalizes well, or
  (b) the benchmark's `unseen` axis is too easy to distinguish the two.

The pools themselves settle it. If every `unseen` word already appears in `seen`, then
`unseen` is a paraphrase-robustness test, and nothing about it probes open-vocabulary
generalization -- so a flat result says nothing about the language pathway and cannot
justify the language-CFG project.

Reported per task, over the 8 tasks stage 0 evaluated:
  - vocabulary of each pool, and how much of `unseen` is out-of-vocabulary w.r.t. `seen`
  - nearest-neighbour token Jaccard of each `unseen` template against all `seen` ones
"""
import json
import re
from pathlib import Path

TASK_DIR = Path("/9950backfile/zhangyafei/RoboTwin/description/task_instruction")
TASKS = [
    "turn_switch", "place_phone_stand", "place_mouse_pad", "place_fan",
    "move_stapler_pad", "pick_diverse_bottles", "place_a2b_left", "place_a2b_right",
]
# {A}/{B}/{a} are slot fillers substituted at runtime, identical across both pools.
SLOT = re.compile(r"\{[^}]*\}")


def tokens(text: str) -> set[str]:
    return set(re.findall(r"[a-z']+", SLOT.sub(" ", text).lower()))


def best_jaccard(target: set[str], pool: list[set[str]]) -> float:
    best = 0.0
    for other in pool:
        union = target | other
        if not union:
            continue
        best = max(best, len(target & other) / len(union))
    return best


def main() -> int:
    header = f"{'task':22} {'|seen|':>7} {'|unseen|':>9} {'OOV words':>10} {'mean best-J':>12} {'exact dup':>10}"
    print(header)
    print("-" * len(header))

    all_oov: set[str] = set()
    jaccards: list[float] = []
    total_unseen = total_dup = 0
    for task in TASKS:
        data = json.loads((TASK_DIR / f"{task}.json").read_text())
        seen, unseen = data.get("seen", []), data.get("unseen", [])
        seen_vocab = set().union(*(tokens(s) for s in seen)) if seen else set()
        unseen_vocab = set().union(*(tokens(s) for s in unseen)) if unseen else set()
        oov = unseen_vocab - seen_vocab
        all_oov |= oov

        seen_tok = [tokens(s) for s in seen]
        seen_norm = {frozenset(t) for t in seen_tok}
        best = [best_jaccard(tokens(u), seen_tok) for u in unseen]
        dup = sum(1 for u in unseen if frozenset(tokens(u)) in seen_norm)
        jaccards += best
        total_unseen += len(unseen)
        total_dup += dup

        mean_best = sum(best) / len(best) if best else 0.0
        print(f"{task:22} {len(seen):7} {len(unseen):9} {len(oov):10} {mean_best:12.2f} {dup:10}")

    print("-" * len(header))
    mean_all = sum(jaccards) / len(jaccards)
    print(f"{'POOLED':22} {'':7} {total_unseen:9} {len(all_oov):10} {mean_all:12.2f} {total_dup:10}")
    print(f"\nwords appearing in `unseen` but never in `seen`, across all 8 tasks: "
          f"{sorted(all_oov) if all_oov else 'none'}")
    print(f"`unseen` templates whose word set exactly matches some `seen` template: "
          f"{total_dup}/{total_unseen}")
    print(f"mean nearest-neighbour token Jaccard of `unseen` vs `seen`: {mean_all:.2f}")
    print(
        "\nreading: a mean Jaccard near 1.0 with no out-of-vocabulary words means the\n"
        "`unseen` split re-orders and swaps synonyms inside the vocabulary the model\n"
        "already trained on. That is paraphrase robustness, not open-vocabulary\n"
        "generalization, so a flat seen-vs-unseen result is uninformative about the\n"
        "language pathway."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
