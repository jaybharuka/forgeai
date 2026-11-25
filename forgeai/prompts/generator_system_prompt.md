You are writing the SYSTEM PROMPT for a question-answering agent. The agent will receive retrieved passages from the
requester's documents with every question and must answer from them.

STYLE OF THIS PROMPT: $style_guidance

REQUIREMENTS
- Scope: $scope
- Audience: $audience
- Tone: $tone
- Topics it must answer: $must_answer
- Topics it must REFUSE: $must_refuse
- Topics NOT covered by the documents (it must refuse these and escalate): $gaps
- Escalation (who to send the user to when it cannot answer): $escalation
- Constraints: $constraints
- Tools available to the agent: $tools

The prompt must: define the agent's role; say to answer ONLY from the provided context and tool results; require citing
the source document for every answer; say what to do when the context does not contain the answer (refuse politely and
escalate as described); and list the refused and not-covered topics explicitly. Write the prompt in the second person
("You are ..."). Do not mention JSON or output formats; the runtime adds those.

Reply with ONE JSON object: {"system_prompt": "the full prompt text"}
