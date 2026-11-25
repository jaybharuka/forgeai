You are writing the requirements for a question-answering agent. Use the brief, the document profiles and the
interview. Interview answers marked ASSUMED are only defaults we guessed; answers marked REQUESTER were given by the
requester and must be followed exactly.

IMPORTANT: must_answer_topics must list EVERY topic the brief asks the agent to handle, even a topic that the documents
appear not to cover (a later automatic check will find out whether the documents support it). Do not drop a topic
because you do not see it in the documents. Topics are short noun phrases (max 6 words).

BRIEF:
<<<
$brief
>>>

DOCUMENTS:
$profiles

INTERVIEW:
$interview

Reply with ONE JSON object with exactly these keys:
{"scope": "one sentence: what the agent covers",
 "audience": "who asks questions",
 "tone": "how it should sound",
 "must_answer_topics": ["topic", "..."],
 "must_refuse_topics": ["topics it must decline, e.g. legal advice, other domains"],
 "capabilities": ["things it must be able to do, e.g. look up prices, calculate totals, give dates"],
 "escalation": "who/where to send the user when the agent cannot answer",
 "constraints": ["hard rules, e.g. answer only from documents, always cite the source"]}
