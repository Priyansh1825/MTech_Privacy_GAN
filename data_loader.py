import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

def get_data_loader(batch_size=64):
    """
    Prepares the MNIST dataset for the DP-GAN.
    
    Why MNIST?
    We use MNIST (handwritten digits) as the 'Control Experiment'. 
    Once the Privacy Engine works here, we will swap this function 
    to load your Webcam images in Phase 2.
    """
    
    # 1. Define the transformations (standardize data to [-1, 1])
    transform = transforms.Compose([
        transforms.Resize(28),      # Resize to standard 28x28
        transforms.ToTensor(),      # Convert image to PyTorch Tensor
        transforms.Normalize((0.5,), (0.5,)) # Normalize to range [-1, 1]
    ])

    # 2. Download and Load MNIST Data
    # 'train=True' because we are training the GAN
    dataset = datasets.MNIST(root='./data', train=True, download=True, transform=transform)

    # 3. Create the Loader
    # CRITICAL: 'drop_last=True' is required for Opacus Privacy Engine.
    # It ensures every batch has the exact same size, which is needed for the math.
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, drop_last=True)
    
    return loader

# --- Simple Test Block ---
# This runs only if you execute this file directly (python data_loader.py)
if __name__ == "__main__":
    loader = get_data_loader(batch_size=64)
    images, labels = next(iter(loader))
    print(f"✅ Data Loader Successful!")
    print(f"Batch Shape: {images.shape}") # Should be [64, 1, 28, 28]
    print(f"Total Batches: {len(loader)}")