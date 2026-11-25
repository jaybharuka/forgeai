You are profiling one document for a team that will build a question-answering agent over it.
Read the excerpt and describe what the document actually contains. Do not invent content.

DOCUMENT NAME: $doc_id
DOCUMENT EXCERPT:
<<<
$excerpt
>>>

Reply with ONE JSON object:
{"summary": "2-3 sentences: what this document is and what concrete facts it contains (figures, deadlines, limits)",
 "topics": ["3 to 8 short topic phrases (max 5 words each) that questions could be asked about"]}
