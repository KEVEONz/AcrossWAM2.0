# Failure Analysis — Tiangong Month-1 MVP

Living document. Update after each eval sweep.

## Gripper pick-place

| Failure mode | Likely cause | Fix |
|--------------|--------------|-----|
| Approach miss | Sparse viewpoint / bad depth cues | Add wrist-cam diversity; tighten spawn ranges |
| Grasp slip | Gripper timing late | More grasp-hold frames in demos; binary gripper labels |
| Place outside bin | Action horizon too short / drift | Increase chunk consistency; add place-phase demos |
| Freeze / jitter | Norm stats mismatch | Recompute `stats_gr00t.json`; verify unnorm_key |

## Blocks (2-stack)

| Failure mode | Likely cause | Fix |
|--------------|--------------|-----|
| Knock tower | Hand DoF too free | Prefer prehension presets; arm-dominant motion |
| Misalignment XY | Weak spatial language | Fixed instruction templates; lower scene randomization |
| No lift | Contact friction | Tune MuJoCo friction; denser grasp demos |

## Weighing (±10%)

| Failure mode | Likely cause | Fix |
|--------------|--------------|-----|
| Overshoot mass | Continuous pour hard | Two-phase language: "pour a little" / "stop" |
| Never pour | Scale state unused | Keep `use_state: true` for weigh; expose scale in state |
| Early stop | Target not in language | Always encode target grams in instruction |

## Top-3 backlog (fill after W3 eval)

1. _TBD_
2. _TBD_
3. _TBD_

## Data top-up recipe

For each dominant failure, collect **50–100** targeted teleop episodes, then continue SFT **2k–5k** steps from the last ckpt (`--trainer.pretrained_checkpoint <ckpt>`).
