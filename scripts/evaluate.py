from __future__ import annotations

import csv
import json
from collections import Counter
from pathlib import Path

from policy_rag.config import load_settings
from policy_rag.pipeline import PolicyQAPipeline
from policy_rag.schemas import EvalRecord

KNOWN_UNANSWERABLE_HINTS = {
    "pension",
    "stock",
    "vesting",
    "dog",
    "pet",
    "options",
}


def load_questions(csv_path: Path) -> list[dict[str, str]]:
    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def expected_refusal(question: str) -> bool:
    lower = question.lower()
    return any(token in lower for token in KNOWN_UNANSWERABLE_HINTS)


def judge_outcome(question: str, answered: bool, citations: str) -> tuple[str, str]:
    should_refuse = expected_refusal(question)

    if should_refuse and not answered:
        return "correct_refusal", ""
    if should_refuse and answered:
        return "missed_refusal", "Question likely out-of-scope but assistant answered."

    if not should_refuse and not answered:
        return (
            "wrong_refusal",
            "Answer appears to exist in policies but assistant refused.",
        )

    if answered and not citations:
        return "partially_correct", "Answered without required citations."

    return "correct", ""


def main() -> None:
    settings = load_settings()
    pipeline = PolicyQAPipeline(
        policies_dir=settings.policies_dir,
        min_relevance_score=settings.min_relevance_score,
        settings=settings,
    )

    questions = load_questions(settings.eval_questions_path)
    records: list[EvalRecord] = []

    for row in questions:
        qid = str(row["id"]).strip()
        question = str(row["question"]).strip()
        response = pipeline.ask(question)

        citation_values = [f"{c.doc_id}#{c.section}" for c in response.citations]
        citation_str = ";".join(citation_values)
        outcome, notes = judge_outcome(question, response.answered, citation_str)

        records.append(
            EvalRecord(
                id=qid,
                question=question,
                answered=response.answered,
                answer=response.answer,
                citations=citation_str,
                outcome=outcome,
                notes=notes,
            )
        )

    settings.results_csv_path.parent.mkdir(parents=True, exist_ok=True)
    with settings.results_csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "id",
                "question",
                "answered",
                "answer",
                "citations",
                "outcome",
                "notes",
            ],
        )
        writer.writeheader()
        for record in records:
            writer.writerow(record.model_dump())

    settings.reports_dir.mkdir(parents=True, exist_ok=True)
    eval_json_path = settings.reports_dir / "eval_results.json"
    eval_json_path.write_text(
        json.dumps([r.model_dump() for r in records], indent=2),
        encoding="utf-8",
    )

    counts = Counter(record.outcome for record in records)
    correct_answers = counts["correct"]
    correct_refusals = counts["correct_refusal"]
    failures = len(records) - (correct_answers + correct_refusals)

    summary_md = settings.reports_dir / "eval_summary.md"
    summary_md.write_text(
        "\n".join(
            [
                "# Evaluation Summary",
                "",
                f"- total_questions: {len(records)}",
                f"- correct_answers: {correct_answers}",
                f"- correct_refusals: {correct_refusals}",
                f"- failures: {failures}",
                "",
                "## Outcome counts",
                "",
            ]
            + [f"- {key}: {value}" for key, value in sorted(counts.items())]
        ),
        encoding="utf-8",
    )

    print(f"Wrote {settings.results_csv_path}")
    print(f"Wrote {eval_json_path}")
    print(f"Wrote {summary_md}")
    print(f"correct_answers={correct_answers}")
    print(f"correct_refusals={correct_refusals}")
    print(f"failures={failures}")


if __name__ == "__main__":
    main()
