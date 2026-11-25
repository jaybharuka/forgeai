CONTEXT is the only allowed source of facts. List every claim in the ANSWER that the CONTEXT does not support (invented
figures, rules or details). Ignore politeness and refusals. If every claim is supported, return an empty list.

CONTEXT:
<<<
$context
>>>
ANSWER:
<<<
$answer
>>>

Reply with ONE JSON object: {"unsupported_claims": ["claim", "..."]}
