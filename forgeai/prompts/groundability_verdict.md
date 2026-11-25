You are a strict auditor. Decide whether the PASSAGES contain enough information to answer questions about the TOPIC
with specific facts (figures, limits, deadlines, rules) taken from the passages.

- "yes": the passages state concrete facts about this exact topic.
- "partial": the passages touch the topic or give only some of what a user would ask.
- "no": the passages do not address this topic (related words or a different subject do NOT count).
Be strict. Optimism is an error here: if you are unsure, answer "no" or "partial".

TOPIC: $topic

PASSAGES:
$passages

Reply with ONE JSON object:
{"verdict": "yes" | "partial" | "no",
 "evidence": "the exact words copied from a passage that support your verdict (empty string if verdict is no)"}
