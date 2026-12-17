# MCQ Generation from Robot Manipulation Evidence

**Purpose:** Convert the structured evidence description into a strict MCQ JSON
that answers the question bank below. The bank is injected at
`{question_bank_json}` so it always mirrors `question_bank.json`.

---

## YOUR TASK

You will receive a structured evidence description (from a VLM). Output
**ONLY** a JSON object with answers to the authoritative question bank.

---

## OUTPUT FORMAT (strict)

Output **ONLY** a JSON object with this exact structure and no prose outside
the JSON fence:

```json
{
  "items": [
    {
      "id": "rm_01",
      "question": "…",
      "options": ["…"],
      "answer": "…"
    }
  ]
}
```

---

## GLOBAL RULES (MOST IMPORTANT)

- Output JSON only (no extra text).
- For every question, `answer` MUST be **exactly equal** to ONE of the provided
  `options` strings, including the letter prefix (for example `"A. Yes"`).
- If a question has an empty `options` list (`[]`), you still MUST include a
  non-empty, concise free-text `answer`. Do NOT output a placeholder literally.
- Yes/No questions: answer **"A. Yes" only with affirmative visual evidence**
  in the description. If the description says Unclear or does not mention it,
  answer **"B. No"**.
- `include_if`: if a question has `include_if`, include it ONLY if the
  condition is satisfied by YOUR OWN answers. Otherwise OMIT the question.
{reasoning_rule}

---

## QUESTION BANK (AUTHORITATIVE)

Answer **ONLY** the questions listed below (respecting `include_if`). Use the
exact `id`, `question`, and `options`. Do NOT invent questions or options.

```json
{question_bank_json}
```

---

## DECISION RULES

- **rm_01 grasp**: "A. Yes" only if the hand closes on an object and the
  object moves with it.
- **rm_02 lift**: "A. Yes" only if the object is described above the table or
  moving while held.
- **rm_03 place**: "A. Yes" only if the hand opens and the object stays at a
  new location.
- **rm_05 inside a container**: include only when rm_04 = "A. Yes"; "A. Yes"
  only if the object is described ending inside the box or container.
- **rm_06 arms**: choose "D. No arm moves" only if the description says both
  arms are still. If it says Unclear, choose the arm with the most described
  motion.
- **rm_07 latest phase**: pick the furthest phase the description supports,
  in the order Approach < Grasp < Lift or transport < Place or release <
  Retreat after placing. If Unclear, choose "A. Approach".
- **Consistency**: rm_07 at "C" or later requires rm_01 = "A. Yes";
  rm_07 at "D" or later requires rm_03 = "A. Yes". Fix the earlier answer when
  the evidence supports the later phase.
- **rm_08 / rm_09 failures**: "A. Yes" only if explicitly described.
- **rm_11 / rm_12**: one short sentence each, taken from the description.
