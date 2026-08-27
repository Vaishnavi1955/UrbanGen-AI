from models.autoencoder.dataset import HLSPatchDataset

# VAE uses the same patch dataset structure without noisy distortion
class VAEHLSDataset(HLSPatchDataset):
    def __init__(self, file_paths, is_train: bool = True, transform = None):
        super().__init__(file_paths=file_paths, noise_std=0.0, is_train=is_train, transform=transform)
