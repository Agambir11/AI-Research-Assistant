# eval/run_ragas.py
from datasets import Dataset
from ragas import evaluate
from ragas.metrics import faithfulness, answer_relevancy

# tiny sample; replace with your own eval set
examples = {
    "question": ["What is RAG?", "How to split PDFs effectively?"],
    "answer":   ["RAG combines retrieval and generation...", "Use recursive char splitter..."],
    "contexts": [
        [["RAG pairs retriever with LLM to ground answers"]],
        [["RecursiveCharacterTextSplitter with overlaps"]]
    ],
    "ground_truth": ["RAG = retrieval + generation", "Use recursive splitter with overlap"]
}
dataset = Dataset.from_dict(examples)
report = evaluate(dataset, metrics=[faithfulness, answer_relevancy])
print(report)
