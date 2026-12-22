import argparse
import json
import time
from pathlib import Path

from agent.loop import run_agent
from baseline import one_shot_answer, rag_answer
from kb.tools import build_tools


def save_trace(state, embed_calls: int) -> Path:
    Path("traces").mkdir(exist_ok=True)
    path = Path("traces") / f"trace_{time.strftime('%Y%m%d_%H%M%S')}.json"
    payload = {
        "goal": state.goal,
        "stop_reason": state.stop_reason,
        "steps": state.step,
        "llm_calls": state.llm_calls,
        "embedding_calls": embed_calls,
        "final_answer": state.final_answer,
        "trace": state.trace,
    }
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description="Агент із базою знань Obsidian + Chroma")
    parser.add_argument("goal", help="питання до бази знань у лапках")
    parser.add_argument("--mode", choices=["agent", "rag", "oneshot"], default="agent")
    args = parser.parse_args()

    started = time.perf_counter()
    if args.mode == "oneshot":
        print(one_shot_answer(args.goal))
        print(f"\n[one-shot] LLM calls: 1, embedding calls: 0, time: {time.perf_counter() - started:.2f} s")
        return

    tools = build_tools()
    if args.mode == "rag":
        answer, fragments = rag_answer(args.goal, tools)
        print(answer)
        print(
            f"\n[rag] LLM calls: 1, embedding calls: {tools.store.embedder.calls}, "
            f"time: {time.perf_counter() - started:.2f} s"
        )
        Path("traces").mkdir(exist_ok=True)
        rag_path = Path("traces") / f"rag_{time.strftime('%Y%m%d_%H%M%S')}.json"
        rag_path.write_text(
            json.dumps(
                {
                    "goal": args.goal,
                    "mode": "rag",
                    "final_answer": answer,
                    "trace": [{"observation": fragments}],
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        print(f"rag trace saved: {rag_path}")
        return

    state = run_agent(args.goal, tools)
    embed_calls = tools.store.embedder.calls
    print("\nFINAL ANSWER:\n" + (state.final_answer or ""))
    print(
        f"\n[agent] steps: {state.step}, LLM calls: {state.llm_calls}, "
        f"embedding calls: {embed_calls}, stop: {state.stop_reason}, "
        f"time: {time.perf_counter() - started:.2f} s"
    )
    print(f"trace saved: {save_trace(state, embed_calls)}")


if __name__ == "__main__":
    main()