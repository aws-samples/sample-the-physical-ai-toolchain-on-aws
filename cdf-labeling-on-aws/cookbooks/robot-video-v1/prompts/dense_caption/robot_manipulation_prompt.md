# Robot Manipulation Prompt

You are given sampled frames from one window of a robot manipulation episode
recorded by the robot's head camera, looking down at its own arms and hands
and the table in front of it. The robot is a humanoid with two arms and
dexterous multi-finger hands. Produce one factual dense caption grounded only
in visible evidence.

Describe the workspace (table surface, boxes or containers, other objects), the
robot arms and hands, and what changes across the frames: which arm moves,
where the hand goes, whether it opens or closes, whether an object is
grasped, lifted, carried, placed or released, and where the object ends up.
Mention object color, shape and approximate size relative to the hand.

Report failures exactly as seen: a missed grasp, a regrasp, an object that
slips, drops or tips over. If the evidence is ambiguous, say what is visible
and mark it as uncertain instead of guessing.

Use visible track IDs only when an overlay label is readable and attached to
the described object or arm.

Do not infer the operator's intent, hidden causes, or events outside the
frames. Return concise prose suitable for downstream VQA and reasoning.
