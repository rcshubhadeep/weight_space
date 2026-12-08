"""Ask a writer for numeric child weights, validate them and save a CPU predictor."""

import argparse
import sys
from importlib import import_module

from .strategies import WrittenChild, read_jsonl


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output")
    parser.add_argument("--task", required=True)
    parser.add_argument("--labels", nargs="+", required=True)
    parser.add_argument(
        "--origin", required=True, help="Writer model or author identifier"
    )
    parser.add_argument(
        "--examples", help="Optional small training JSONL supplied to the writer"
    )
    parser.add_argument(
        "--writer", help="Python module:function accepting a prompt and returning JSON"
    )
    args = parser.parse_args()

    def manual(prompt):
        print(prompt, file=sys.stderr, flush=True)
        print(
            "Paste the writer's JSON, then send EOF (Ctrl-Z, Enter on Windows).",
            file=sys.stderr,
        )
        return sys.stdin.read()

    writer = manual
    if args.writer:
        module, attr = args.writer.split(":", 1)
        writer = getattr(import_module(module), attr)
    child = WrittenChild.from_writer(
        args.task,
        args.labels,
        writer,
        origin=args.origin,
        examples=read_jsonl(args.examples) if args.examples else (),
    )
    child.save(args.output)


if __name__ == "__main__":
    main()
