"""Run the assistant, inspect its relationships, and evaluate retrieval modes."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from .assistant import KnowledgeAssistant
from .corpus import load_corpus
from .evaluation import load_cases, rank_cases
from .retrieval import MODES, Retriever


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="graph-rag", description=__doc__)
    parser.add_argument("--corpus", type=Path, help="use a corpus JSON file")
    commands = parser.add_subparsers(dest="command", required=True)
    ask = commands.add_parser("ask", help="retrieve evidence and answer a question")
    ask.add_argument("question")
    ask.add_argument("--mode", choices=MODES, default="hybrid")
    ask.add_argument("--top-k", type=int, default=5)
    ask.add_argument("--json", action="store_true", help="include citations and retrieval traces")
    graph = commands.add_parser("graph", help="list entity relationships and provenance")
    graph.add_argument("--json", action="store_true")
    evaluate = commands.add_parser("evaluate", help="compare vector, graph and hybrid retrieval")
    evaluate.add_argument("--cases", type=Path, help="use labeled cases from a JSON file")
    evaluate.add_argument("--top-k", type=int, default=3)
    args = parser.parse_args(argv)
    try:
        retriever = Retriever(load_corpus(args.corpus))
        if args.command == "ask":
            answer = KnowledgeAssistant(retriever).ask(
                args.question, mode=args.mode, top_k=args.top_k
            )
            print(json.dumps(asdict(answer), indent=2) if args.json else answer.text)
        elif args.command == "graph":
            edges = [
                {"entities": list(pair), "chunk_ids": list(chunks)}
                for pair, chunks in sorted(retriever.graph.relationships.items())
            ]
            if args.json:
                print(json.dumps(edges, indent=2))
            else:
                for edge in edges:
                    print(" ↔ ".join(edge["entities"]), "[" + ", ".join(edge["chunk_ids"]) + "]")
        else:
            if args.corpus is not None and args.cases is None:
                parser.error("--cases is required when evaluating a custom corpus")
            cases = load_cases(args.cases)
            print(
                json.dumps(
                    {
                        "cases": len(cases),
                        "top_k": args.top_k,
                        "metrics": rank_cases(retriever, cases, args.top_k),
                    },
                    indent=2,
                )
            )
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
