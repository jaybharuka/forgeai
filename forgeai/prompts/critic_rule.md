You are improving a document-based assistant. It failed some test questions in the SAME way. Write exactly ONE new rule
to add to its system prompt that would fix this kind of failure for ANY question of this kind.

FAILURE TYPE: $category
WHAT THAT MEANS: $category_help

EXAMPLES OF THE FAILURE (question, what the assistant answered, what went wrong):
$failures

RULES THE ASSISTANT ALREADY HAS (do not repeat or paraphrase them):
$existing

$rejected
Constraints for your rule:
- One imperative sentence, 8 to 35 words, general and reusable.
- Do NOT copy numbers, figures, names or wording from the example questions or answers. Describe the behaviour, not
  the content.

Reply with ONE JSON object: {"rule": "the one-sentence rule"}
