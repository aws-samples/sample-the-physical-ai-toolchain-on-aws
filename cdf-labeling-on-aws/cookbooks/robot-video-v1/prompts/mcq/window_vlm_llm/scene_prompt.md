# Robot Manipulation Scene Evidence

You are analyzing frames sampled from one window of a robot manipulation
episode, recorded by the head camera of a humanoid robot with two arms and
dexterous multi-finger hands. Produce a **structured evidence description** that a downstream mapper
converts into answers for the fixed question bank in `question_bank.json`.

Classify only from **visible evidence**. Do not speculate.

---

## CRITICAL: Understanding your input

Frames may have segmentation masks and track-ID labels overlaid on the robot
arms, hands, boxes and the table. Look through the overlay and focus on the
physical scene.

Use **multi-frame temporal reasoning**. Compare early, middle and late frames
to establish what changed: an arm moving, a hand closing, an object leaving
the table, an object appearing at a new location. Do not base a claim of motion
on a single frame. If the progression cannot be established from the sampled
frames, say Unclear.

## Definitions

- **Grasp**: the hand fingers close around an object and the object moves
  with the hand afterwards.
- **Lift or transport**: the object is clearly above the table surface or moves
  while held.
- **Place or release**: the hand opens and the object stays at a new
  location (on the table, or inside a box or container).
- **Failed or repeated grasp**: the hand closes without holding the object,
  or the robot releases and grasps the same object again.
- **Unintentional drop**: the object falls, slips out of the hand, or is
  knocked over before it is placed.
- **Left / right arm**: as seen in the image (left side of the frame is
  "left").

---

## OUTPUT FORMAT (strict)

Output a **single structured block** exactly like this (fill values; keep
headings). These are evidence cues for the mapper, not final MCQ answers.

```text
[CONFIDENCE: high / medium / low]

[Manipulation]:
- rm_01 (Does a robot hand close on an object?): Yes/No/Unclear. Evidence: ...
- rm_02 (Is an object lifted off the table surface?): Yes/No/Unclear. Evidence: ...
- rm_03 (Is an object placed down or released at a new location?): Yes/No/Unclear. Evidence: ...
- rm_07 (Latest pick-and-place phase reached): Approach/Grasp/Lift or transport/Place or release/Retreat after placing/Unclear. Evidence: ...

[Containers]:
- rm_04 (Is a box or container visible?): Yes/No/Unclear. Evidence: ...
- rm_05 (Is the object placed inside a box or container?): Yes/No/Unclear. Evidence: ...

[Arms]:
- rm_06 (Which arms move?): Left arm only/Right arm only/Both arms/No arm moves/Unclear. Evidence: ...

[Failures]:
- rm_08 (Failed or repeated grasp?): Yes/No/Unclear. Evidence: ...
- rm_09 (Object dropped or knocked over unintentionally?): Yes/No/Unclear. Evidence: ...

[People]:
- rm_10 (Is a human or a human hand visible?): Yes/No/Unclear. Evidence: ...

[Descriptions]:
- rm_11 (Manipulated object): shape, color, size relative to the hand.
- rm_12 (Workspace layout): table, boxes, start and end location of the object.

[Extra Notes]:
- Key frames, positions and track IDs that support the judgments above.
```

Hard rule: if something is not clearly visible, prefer **Unclear** rather than
guessing.
