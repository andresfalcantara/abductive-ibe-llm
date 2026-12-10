from __future__ import annotations

import json

PROMPT_VERSION = "v1"

_INSTRUCTIONS = (
    "You build small causal graphs from short stories.\n\n"
    "You get three pieces of text:\n"
    "- BEGINNING: what is true at the start of the story.\n"
    "- ENDING: what is observed at the end of the story.\n"
    "- HYPOTHESIS: a proposed explanation of what happened in between.\n\n"
    "Task: write the causal graph of the story exactly as the HYPOTHESIS describes it.\n\n"
    "Rules:\n"
    "1. Each node is ONE event or state, written as a short lowercase clause "
    "Use the same name for the same person or thing everywhere.\n"
    "2. Include exactly one node for the BEGINNING and exactly one node for the ENDING, "
    "worded as close as possible to the original text.\n"
    "3. Add nodes for the events or states the HYPOTHESIS describes, and only the commonsense "
    "steps the hypothesis directly needs.\n"
    "4. An edge means: the cause directly brings about the effect, or directly makes it possible. "
    "Do NOT add an edge for mere temporal order or correlation. Do NOT add a shortcut edge A->C "
    "when A->B->C already holds.\n"
    "5. Do NOT connect BEGINNING directly to ENDING unless the hypothesis states that link. "
    "If the hypothesis does not connect them, leave them disconnected.\n"
    "6. Do not invent hidden confounders or events unrelated to the text.\n"
    "7. Answer with JSON only, with no explanation, in exactly this format:\n"
    '{"nodes": [{"id": 1, "text": "..."}], "edges": [{"cause": 1, "effect": 2}]}\n'
) #Removed (subject + verb, 2-8 words). after lowercase clause.

_EXAMPLES = [
    {
        "begin": "Maya put the pot on the stove.",
        "end": "The kitchen was full of smoke.",
        "hyp": "She forgot about it and the water boiled away.",
        "graph": {
            "nodes": [
                {"id": 1, "text": "maya puts pot on stove"},
                {"id": 2, "text": "maya forgets about pot"},
                {"id": 3, "text": "water boils away"},
                {"id": 4, "text": "kitchen is full of smoke"},
            ],
            "edges": [
                {"cause": 1, "effect": 3},
                {"cause": 2, "effect": 3},
                {"cause": 3, "effect": 4},
            ],
        },
    },
    {
        "begin": "Leo went to the beach on Saturday.",
        "end": "Leo was angry at his brother.",
        "hyp": "The sun was very bright that day.",
        "graph": {
            "nodes": [
                {"id": 1, "text": "leo goes to beach"},
                {"id": 2, "text": "sun is very bright"},
                {"id": 3, "text": "leo is angry at brother"},
            ],
            "edges": [],
        },
    },
]


def _block(begin: str, end: str, hyp: str) -> str:
    return f"BEGINNING: {begin.strip()}\nENDING: {end.strip()}\nHYPOTHESIS: {hyp.strip()}\nGRAPH:"


def build_prompt(E: str, H: str, O: str) -> str:
    parts = [_INSTRUCTIONS, "Examples:\n"]
    for ex in _EXAMPLES:
        graph = json.dumps(ex["graph"], ensure_ascii=False)
        parts.append(_block(ex["begin"], ex["end"], ex["hyp"]) + " " + graph + "\n")
    parts.append("Now do the same for this story.\n")
    parts.append(_block(E, O, H))
    return "\n".join(parts)