"""DeepForge CLI. Owner: Adarsh Kumar. Usage: python -m deepforge.models.cli.main train --config configs/resnet50.yaml"""
import argparse, sys
def main():
    p = argparse.ArgumentParser(prog="deepforge"); sub = p.add_subparsers(dest="cmd")
    t = sub.add_parser("train"); t.add_argument("--config", default="configs/resnet50.yaml")
    e = sub.add_parser("evaluate"); e.add_argument("--checkpoint", default="checkpoints/best.pth")
    s = sub.add_parser("serve"); s.add_argument("--port", type=int, default=8000)
    b = sub.add_parser("benchmark"); b.add_argument("--model", default="resnet50")
    args = p.parse_args()
    if args.cmd == "train": print(f"Training with {args.config}..."); print("Run: python scripts/train_classification.py --config", args.config)
    elif args.cmd == "evaluate": print(f"Evaluating {args.checkpoint}..."); print("Run: python scripts/evaluate.py --checkpoint", args.checkpoint)
    elif args.cmd == "serve": print(f"Serving on :{args.port}..."); print("Run: uvicorn api.main:app --port", args.port)
    elif args.cmd == "benchmark": print(f"Benchmarking {args.model}...")
    else: p.print_help()
if __name__ == "__main__": main()
