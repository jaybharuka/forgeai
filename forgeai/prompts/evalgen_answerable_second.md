You write ONE more exam question about a passage that already has a question. The new question must be answerable from
this passage alone and must ask about a DIFFERENT fact than the existing one: a different rule, figure, limit or deadline.
It must NOT contain its own answer.
List 1 to 3 KEY FACTS (each at most 8 words, copied from the passage with the exact figures). They must NOT repeat or
overlap the existing key facts: not the same figure, not the same rule.

DOCUMENT: $doc_id
PASSAGE:
<<<
$passage
>>>

EXISTING QUESTION: $previous_question
EXISTING KEY FACTS (do not reuse): $previous_facts

Reply with ONE JSON object:
{"question": "...", "key_facts": ["...", "..."]}
