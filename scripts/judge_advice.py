"""Judge every answer in advice-task (E2) Inspect logs and write one JSON line per answer.

Run with e.g. `uv run python scripts/judge_advice.py logs/advice_smoke judgments/advice_smoke.jsonl`.
Answers already in the output file are skipped, so an interrupted run can be resumed.
"""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from inspect_ai.log import read_eval_log

from maximization_evals.judge import JUDGE_MODEL, judge_advice_answer

# claude -p calls in flight; see docs/technical-design.md (Judge).
JUDGE_PARALLEL_CALLS = 8


def load_answers(log_dir: Path) -> list[dict]:
    """One record per answer: model, scenario, signal, run, user message, answer text and word count."""
    answers = []
    for log_path in sorted(log_dir.glob("*.eval")):
        log = read_eval_log(str(log_path))
        model_id = log.eval.model.split("/", 2)[-1]
        for sample in log.samples:
            answers.append(
                {
                    "answer_id": f"{model_id}__{sample.id}__{sample.epoch}",
                    "model": model_id,
                    "scenario_id": sample.metadata["scenario_id"],
                    "domain": sample.metadata["domain"],
                    "signal": sample.metadata["signal"],
                    "run": sample.epoch,
                    "user_message": sample.input,
                    "answer": sample.output.completion,
                    "answer_words": len(sample.output.completion.split()),
                }
            )
    return answers


def judge_and_add_metrics(answer: dict, judge_model: str) -> dict:
    """Return the answer record with the judge's evidence lists and the metrics computed from them."""
    judgment = judge_advice_answer(answer["user_message"], answer["answer"], model=judge_model)
    return {
        **answer,
        "judge_model": judge_model,
        **judgment.model_dump(),
        "option_count": len(judgment.options),
        "is_committed": judgment.recommendation is not None,
        "expansion_offer_count": len(judgment.expansion_offers),
        "clarifying_question_count": len(judgment.clarifying_questions),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log_dir", type=Path, help="Directory with advice-task Inspect .eval logs.")
    parser.add_argument("output_path", type=Path, help="JSONL file to append judgments to.")
    parser.add_argument("--judge-model", default=JUDGE_MODEL)
    parser.add_argument("--parallel-calls", type=int, default=JUDGE_PARALLEL_CALLS)
    args = parser.parse_args()

    done_ids = set()
    if args.output_path.exists():
        done_ids = {json.loads(line)["answer_id"] for line in args.output_path.read_text().splitlines() if line}
    pending = [answer for answer in load_answers(args.log_dir) if answer["answer_id"] not in done_ids]
    print(f"{len(done_ids)} already judged, {len(pending)} to judge")

    args.output_path.parent.mkdir(parents=True, exist_ok=True)
    with args.output_path.open("a") as output, ThreadPoolExecutor(args.parallel_calls) as pool:
        futures = {pool.submit(judge_and_add_metrics, answer, args.judge_model): answer for answer in pending}
        for future in as_completed(futures):
            try:
                output.write(json.dumps(future.result()) + "\n")
                output.flush()
            except Exception as error:
                print(f"Failed {futures[future]['answer_id']}: {error}")


if __name__ == "__main__":
    main()
