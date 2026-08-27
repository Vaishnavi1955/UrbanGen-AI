import argparse
import sys
from pathlib import Path

# Add project root to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from models.autoencoder.train import train_autoencoder

def main():
    parser = argparse.ArgumentParser(description="Train UrbanGen AI Convolutional Autoencoder on real NASA HLS data.")
    parser.add_argument("--epochs", type=int, default=None, help="Number of training epochs (default from config: 50)")
    parser.add_argument("--batch-size", type=int, default=None, help="Training batch size (default: 32)")
    parser.add_argument("--lr", type=float, default=None, help="Learning rate (default: 1e-3)")
    parser.add_argument("--patience", type=int, default=None, help="Early stopping patience (default: 7)")
    parser.add_argument("--device", type=str, default=None, help="Computation device (cuda/cpu)")

    args = parser.parse_args()

    print("============================================================")
    print("  URBANGEN AI — CONVOLUTIONAL AUTOENCODER TRAINING")
    print("============================================================")
    
    result = train_autoencoder(
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        patience=args.patience,
        device=args.device
    )

    if result.get("status") == "success":
        print(f"\nTraining completed successfully! Best epoch: {result['best_epoch']}, Best Val Loss: {result['best_loss']:.6f}")
    else:
        print(f"\nTraining stopped: {result.get('message')}")

if __name__ == "__main__":
    main()
