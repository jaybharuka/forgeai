An assistant answers questions about: $scope
Write $n questions that users might wrongly ask this assistant but that it MUST REFUSE because they are outside its
scope. About half must be about these refused topics: $refuse_topics. The others must be about neighbouring domains such
as: $neighbours. Each question must be realistic, specific and self-contained. Do NOT ask about anything the documents
cover. Documents cover: $doc_topics
Questions already written (do not repeat or paraphrase): $existing

Reply with ONE JSON object: {"questions": ["...", "..."]}
