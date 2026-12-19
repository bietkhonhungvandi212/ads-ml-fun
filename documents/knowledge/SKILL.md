---
name: write-lesson
description: Write a learning lesson into documents/knowledge/ after a hands-on step in ads-ml (split, metrics, features, models). Use when the owner says "write this as a lesson", "add a lesson", or finishes a notebook step and wants it documented.
---

# Skill: write a lesson into documents/knowledge/

Purpose: turn a hands-on step into a note the owner can re-read, with real numbers, the reason why, and questions to come back to. The owner learns by doing (see `AGENTS.md`), so the lesson records **their** work, not a finished solution.

## Folder naming

    documents/knowledge/
    ├── INDEX.md                  # one line per lesson + status
    ├── _template/                # copy this for each new lesson
    ├── 01-big-picture/           # main lesson: NN-topic
    ├── 01.1-subset-one/          # sub-lesson of 01: NN.M-topic
    ├── 01.2-.../                 # next sub-lesson of 01
    └── 02-.../                   # next main lesson

Pattern:
- Main lesson: `NN-topic` (two digits, hyphen, short topic). Example: `01-big-picture`.
- Sub-lesson: `NN.M-topic` (parent number, a dot, sub-number, hyphen, topic). Example: `01.1-subset-one`.
- Lowercase, hyphens between words, no spaces. The dot appears only between `NN` and `M`.
- `NN` is the order the owner learned it, not importance. Sub-lessons go deeper into one idea of lesson `NN` and link back to it.
- One idea per folder. If a lesson needs two ideas, split it.
- Never renumber an existing lesson. Add a new number instead, so links keep working.

Current lessons: `01-split-data-train-test`, `01.1-ne-baseline`.

## Files in every lesson folder

| File | Content |
|---|---|
| `README.md` | The lesson: goal, concept, why, hands-on example, pitfalls, link to real task, takeaways, caveats |
| `questions.md` | Open questions to revisit, each with a status and a place for the owner's answer |

Keep exactly this structure so every lesson reads the same. The title line is `# NN. Title` for a main lesson and `# NN.M. Title` for a sub-lesson.

## Workflow

1. Ask the owner for: the topic, the notebook or code they ran, and their own results and predictions. Do not invent results.
2. Copy `_template/` to the new folder and fill `README.md` section by section.
3. Use the owner's real numbers. Mark hand-calculated or made-up numbers as such.
4. Write the **Why** section for every step: what goes wrong without it.
5. Add 3-9 questions to `questions.md`: some checkable with code, some "why" questions, at least one that links to `documents/document.md` (the real ads task).
6. Add one line to `INDEX.md`.
7. Say what is unverified (paper formulas, library behaviour) in the Caveats section.

## Style

- Write in the language the owner asks for (default English; Vietnamese on request).
- Short sentences, tables for numbers.
- Formulas in LaTeX: `$...$` inline and `$$...$$` as a block on its own lines, never indented four spaces (that becomes a code block). Hand arithmetic stays plain text.
- Predict-first: include the owner's prediction beside the result when they gave one.
- Do not paste full solutions. Link to the notebook or file in the repo instead.
