You choose which tools (if any) an agent needs. Be conservative: attach a tool only if the requester's brief clearly
needs what it does. An agent with an unnecessary tool is a defect. Most document-Q&A agents need NO tools.

AVAILABLE TOOLS:
$catalog

BRIEF:
<<<
$brief
>>>

CAPABILITIES REQUESTED: $capabilities
DOCUMENT FILES: $files

Reply with ONE JSON object listing only the tools you propose, each with a one-sentence reason:
{"tools": [{"name": "calculator", "reason": "The brief asks for order totals."}]}
Use {"tools": []} if no tool is needed.
