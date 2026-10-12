"""Open-loop parity of the RoboTwin deploy path on held-out dataset frames.

Feeds validation-episode frames (3 cameras + 16D EEF state + instruction) through the
deploy ModelClient -> policy server, and compares the returned raw action chunk with the
dataset ground truth. A deploy-path contract bug shows up as an error far above the
training-time val/action_mse.
"""
import argparse
import json
import sys
from pathlib import Path

import av
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "examples/Robotwin/eval_files")]
from model2robotwin_interface import ModelClient  # noqa: E402

CAMS = ("cam_high", "cam_left_wrist", "cam_right_wrist")


def decode_frame(path: Path, ts: float) -> np.ndarray:
    with av.open(str(path)) as c:
        s = c.streams.video[0]
        c.seek(max(int((ts - 0.5) / s.time_base), 0), stream=s, backward=True)
        best = None
        for f in c.decode(s):
            t = float(f.pts * s.time_base)
            if t > ts + 1e-3:
                break
            best = f
        return best.to_ndarray(format="rgb24")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--port", type=int, default=6700)
    ap.add_argument("--episodes", type=int, default=12)
    ap.add_argument("--task-filter", default="")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    data = ROOT / "dataset/robotwin_merged"
    manifest = json.loads((ROOT / "manifests/robotwin_merged_task_stratified_seed2026.json").read_text())
    val = [e for e in manifest["episodes"] if e["split"] != "train" and a.task_filter in e["task"]]
    rng = np.random.default_rng(0)
    val = [val[i] for i in rng.choice(len(val), size=min(a.episodes, len(val)), replace=False)]
    meta = pd.concat(pd.read_parquet(f) for f in sorted((data / "meta/episodes").glob("*/*.parquet"))).set_index("episode_index")

    client = ModelClient(a.ckpt, host="127.0.0.1", port=a.port, replan_steps=12, action_ensemble=False)
    horizon = 12
    rows = []
    for e in val:
        m = meta.loc[e["episode_id"]]
        d = pd.read_parquet(data / f"data/chunk-{m['data/chunk_index']:03d}/file-{m['data/file_index']:03d}.parquet")
        ep = d[d.episode_index == e["episode_id"]].sort_values("frame_index")
        s = np.stack(ep["observation.state"]).astype(np.float32)
        act = np.stack(ep["action"]).astype(np.float32)
        lang = str(m["tasks"][0])
        for t in (0, len(ep) // 3, 2 * len(ep) // 3):
            if t + horizon > len(ep):
                continue
            imgs = []
            for cam in CAMS:
                key = f"videos/observation.images.{cam}"
                vp = data / f"videos/observation.images.{cam}/chunk-{m[key + '/chunk_index']:03d}/file-{m[key + '/file_index']:03d}.mp4"
                imgs.append(decode_frame(vp, float(m[key + "/from_timestamp"]) + t / 30.0))
            example = {"lang": lang, "image": imgs, "state": s[t]}
            client.reset_slots([0])
            client.step_batch([example], slot_ids=[0])
            pred = client._get_slot_state(0).raw_actions[:horizon]
            gt = act[t : t + horizon]
            pos = np.r_[0, 1, 2, 8, 9, 10]
            rows.append({
                "episode": int(e["episode_id"]), "t": int(t), "task": lang,
                "pos_err_m_mean": float(np.linalg.norm((pred[:, pos] - gt[:, pos]).reshape(horizon, 2, 3), axis=-1).mean()),
                "pos_err_m_last": float(np.linalg.norm((pred[-1, pos] - gt[-1, pos]).reshape(2, 3), axis=-1).mean()),
                "hold_err_m_last": float(np.linalg.norm((s[t, pos] - gt[-1, pos]).reshape(2, 3), axis=-1).mean()),
                "grip_err": float(np.abs(pred[:, [7, 15]] - gt[:, [7, 15]]).mean()),
                "quat_abs_dot_min": float(np.abs((pred[:, 3:7] * gt[:, 3:7]).sum(-1)).min()),
            })
    keys = ["pos_err_m_mean", "pos_err_m_last", "hold_err_m_last", "grip_err", "quat_abs_dot_min"]
    summary = {k: float(np.mean([r[k] for r in rows])) for k in keys}
    summary["n"] = len(rows)
    Path(a.out).write_text(json.dumps({"summary": summary, "rows": rows}, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
