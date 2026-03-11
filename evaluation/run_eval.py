"""
RAGAS Evaluation Runner
Evaluates the RAG pipeline on a golden Q&A dataset.
"""

import os
import json
from datasets import Dataset
from ragas import evaluate
from ragas.metrics import (
    faithfulness,
    answer_relevancy,
    context_precision,
    context_recall,
)
from dotenv import load_dotenv

load_dotenv()

# Golden Q&A dataset — real questions based on public 10-K filings
GOLDEN_DATASET = [
    {
        "question": "What are Apple's primary risk factors related to international operations?",
        "ground_truth": "Apple faces risks including international trade policies, currency fluctuations, political instability, and regulatory differences that could impact its international revenues and supply chain.",
    },
    {
        "question": "How does Microsoft generate revenue from its cloud segment?",
        "ground_truth": "Microsoft generates cloud revenue primarily through Azure cloud services, Office 365 subscriptions, and Dynamics 365, growing significantly year over year.",
    },
    {
        "question": "What is NVIDIA's strategy for AI infrastructure and data center growth?",
        "ground_truth": "NVIDIA focuses on expanding its data center GPU offerings, particularly H100 and Blackwell chips, to serve AI training and inference workloads for hyperscalers and enterprises.",
    },
    {
        "question": "What risks does Amazon disclose regarding its AWS business?",
        "ground_truth": "Amazon discloses risks including intense competition in cloud services, cybersecurity threats, regulatory scrutiny, and the need for continuous capital investment in infrastructure.",
    },
    {
        "question": "How does Alphabet (Google) describe its approach to AI competition risks?",
        "ground_truth": "Alphabet acknowledges that AI represents a significant competitive risk and opportunity, with competitors investing heavily in AI models that could disrupt its search and advertising business.",
    },
]


def run_evaluation(pipeline_fn) -> dict:
    """
    Run RAGAS evaluation on the golden dataset.

    Args:
        pipeline_fn: Callable that takes a question string and returns
                     {"answer": str, "contexts": list[str]}

    Returns:
        Dict of metric scores
    """
    print("\n🧪 Running RAGAS Evaluation...")
    print(f"   Evaluating {len(GOLDEN_DATASET)} golden Q&A pairs...\n")

    questions = []
    answers = []
    contexts = []
    ground_truths = []

    for item in GOLDEN_DATASET:
        print(f"   → {item['question'][:60]}...")
        result = pipeline_fn(item["question"])
        questions.append(item["question"])
        answers.append(result.get("answer", ""))
        contexts.append(result.get("contexts", [""]))
        ground_truths.append(item["ground_truth"])

    dataset = Dataset.from_dict({
        "question": questions,
        "answer": answers,
        "contexts": contexts,
        "ground_truth": ground_truths,
    })

    scores = evaluate(
        dataset,
        metrics=[faithfulness, answer_relevancy, context_precision, context_recall],
    )

    results = {
        "faithfulness": round(scores["faithfulness"], 3),
        "answer_relevancy": round(scores["answer_relevancy"], 3),
        "context_precision": round(scores["context_precision"], 3),
        "context_recall": round(scores["context_recall"], 3),
    }

    print("\n📊 RAGAS Evaluation Results:")
    print(f"   Faithfulness:      {results['faithfulness']}")
    print(f"   Answer Relevancy:  {results['answer_relevancy']}")
    print(f"   Context Precision: {results['context_precision']}")
    print(f"   Context Recall:    {results['context_recall']}")

    # Save results
    output_path = os.path.join(os.path.dirname(__file__), "eval_results.json")
    with open(output_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n   Results saved to {output_path}")

    return results
