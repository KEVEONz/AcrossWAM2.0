# Real-Robot Smoke Checklist — Tiangong

Goal: ≥3 successful demos per task (video), not statistical SR.

## Safety

- [ ] E-stop tested
- [ ] Joint / Cartesian velocity limits set (conservative)
- [ ] Workspace collision boxes enabled
- [ ] Operator within reach of estop during all runs

## Calibration

- [ ] Primary camera extrinsics recorded
- [ ] Wrist camera (if used) timestamp sync < 50ms
- [ ] Action units match training (m / rad / gripper open-close convention)
- [ ] `action_hz` matches deployment control rate (default 20)

## Domain alignment

- [ ] Table texture / color roughly matches sim or demos
- [ ] Objects used in demos available on table
- [ ] Lighting avoids hard saturation on wrist cam

## Per-task procedure

### Gripper (priority)

1. Home pose → policy server up → single-step dry run
2. 10 attempts, log successes
3. Save ≥3 success videos under `results/demos/tiangong/.../gripper/videos/`

### Blocks

1. Allow assisted reset between trials
2. Policy may own only grasp→stack phase if needed
3. Save ≥3 best videos (success preferred)

### Weigh

1. External scale readout visible to operator (and to state channel if wired)
2. Target weight announced in language instruction
3. Accept ±10% as success for smoke

## Issues log

| Date | Task | Issue | Severity | Owner |
|------|------|-------|----------|-------|
|  |  |  |  |  |
