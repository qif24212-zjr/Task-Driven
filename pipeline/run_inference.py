import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description="Run visual token pruning on one image and question.")
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--question", required=True)
    parser.add_argument("--choice", action="append", default=[], help="Repeat for each multiple-choice option.")
    parser.add_argument("--hint", default="")
    parser.add_argument("--predictor", type=Path, required=True, help="Trained V2 Predictor state dict.")
    parser.add_argument("--keep-tokens", type=int, default=230)
    args = parser.parse_args()
    if not args.question.strip() or not 1 <= args.keep_tokens <= 576:
        parser.error("Provide a nonempty question and keep-tokens between 1 and 576.")
    if args.choice and not 2 <= len(args.choice) <= 5:
        parser.error("Provide two to five options, or omit all options.")
    if not args.image.is_file() or not args.predictor.is_file():
        parser.error("Image and Predictor checkpoint must exist.")
    from pipeline.inference import infer
    result = infer(args.image.resolve(), args.question, args.hint, args.choice,
                   args.predictor, args.keep_tokens)
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
