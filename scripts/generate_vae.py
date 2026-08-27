import argparse
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from models.vae.generate import load_trained_vae, generate_candidates

def main():
    parser = argparse.ArgumentParser(description="Generate VAE Spatial Candidates from learned latent space.")
    parser.add_argument("--candidates", "-n", type=int, default=5, help="Number of candidate representations to generate (default: 5)")
    parser.add_argument("--seed", "-s", type=int, default=42, help="Random seed for latent sampling")
    parser.add_argument("--checkpoint", type=str, default=None, help="Path to best_vae.pt checkpoint")
    parser.add_argument("--output-dir", "-o", type=str, default="experiments/vae/results", help="Directory to save generated candidates")

    args = parser.parse_args()

    print("============================================================")
    print("  URBANGEN AI — VAE SPATIAL CANDIDATE GENERATOR")
    print("============================================================")

    try:
        model, meta = load_trained_vae(checkpoint_path=args.checkpoint)
    except FileNotFoundError as e:
        print(f"\nVAE checkpoint not found. Train the model first.")
        print(f"Details: {e}")
        return

    print(f"Generating {args.candidates} VAE Generated Spatial Candidates (Seed: {args.seed})...")
    candidates = generate_candidates(model, n_candidates=args.candidates, seed=args.seed)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    for c in candidates:
        cid = c["candidate_id"]
        stats = c["stats"]
        print(f"\n-> Candidate #{cid}:")
        print(f"   Latent Norm : {c['latent_norm']:.4f}")
        print(f"   Mean Reflectance: {stats['mean']:.4f} | Std: {stats['std']:.4f}")
        print(f"   NIR Channel Mean: {stats['nir_mean']:.4f} | NDVI Proxy: {stats['ndvi_proxy']:.4f}")

        # Save candidate npz
        save_file = out_dir / f"vae_candidate_{cid:02d}.npz"
        np.savez_compressed(
            save_file,
            candidate_id=cid,
            data=c["data"],
            latent_vector=c["latent_vector"],
            latent_norm=c["latent_norm"],
            stats=stats
        )

    print(f"\nAll candidates saved to {out_dir}")

if __name__ == "__main__":
    main()
