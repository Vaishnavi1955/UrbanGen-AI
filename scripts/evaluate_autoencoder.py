import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from models.autoencoder.evaluate import evaluate_autoencoder

def main():
    parser = argparse.ArgumentParser(description="Evaluate UrbanGen AI Autoencoder on test patches.")
    parser.add_argument("--checkpoint", type=str, default=None, help="Path to best_autoencoder.pt checkpoint")
    parser.add_argument("--device", type=str, default=None, help="Computation device (cuda/cpu)")

    args = parser.parse_args()

    print("============================================================")
    print("  URBANGEN AI — AUTOENCODER MODEL EVALUATION")
    print("============================================================")

    result = evaluate_autoencoder(
        checkpoint_path=Path(args.checkpoint) if args.checkpoint else None,
        device=args.device
    )

    if result.get("status") != "success":
        print(f"\nEvaluation failed: {result.get('message')}")

if __name__ == "__main__":
    main()
