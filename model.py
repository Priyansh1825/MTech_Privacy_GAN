import torch
import torch.nn as nn

# --- 1. The Generator (The Forger) ---
# Input: Random Noise (Latent Vector z)
# Output: A 28x28 Image (Fake MNIST)
class Generator(nn.Module):
    def __init__(self, z_dim=100, channels=1):
        super(Generator, self).__init__()
        
        self.gen = nn.Sequential(
            # Input: N x z_dim x 1 x 1
            nn.ConvTranspose2d(z_dim, 256, 4, 1, 0, bias=False),
            nn.GroupNorm(32, 256), # Replaces BatchNorm for Privacy
            nn.ReLU(True),

            # State: 256 x 4 x 4
            nn.ConvTranspose2d(256, 128, 3, 2, 1, bias=False),
            nn.GroupNorm(32, 128),
            nn.ReLU(True),

            # State: 128 x 7 x 7
            nn.ConvTranspose2d(128, 64, 4, 2, 1, bias=False),
            nn.GroupNorm(32, 64),
            nn.ReLU(True),
            
            # State: 64 x 14 x 14
            nn.ConvTranspose2d(64, channels, 4, 2, 1, bias=False),
            nn.Tanh() # Output: 1 x 28 x 28 (Values between -1 and 1)
        )

    def forward(self, x):
        return self.gen(x)

# --- 2. The Discriminator (The Detective) ---
# Input: 28x28 Image
# Output: Probability (Real=1, Fake=0)
class Discriminator(nn.Module):
    def __init__(self, channels=1):
        super(Discriminator, self).__init__()
        
        self.disc = nn.Sequential(
            # Input: 1 x 28 x 28
            nn.Conv2d(channels, 64, 4, 2, 1, bias=False),
            nn.LeakyReLU(0.2, inplace=True),
            # Note: No Norm in first layer usually

            # State: 64 x 14 x 14
            nn.Conv2d(64, 128, 4, 2, 1, bias=False),
            nn.GroupNorm(32, 128), # Privacy Safe Norm
            nn.LeakyReLU(0.2, inplace=True),

            # State: 128 x 7 x 7
            nn.Conv2d(128, 256, 3, 2, 1, bias=False),
            nn.GroupNorm(32, 256),
            nn.LeakyReLU(0.2, inplace=True),

            # State: 256 x 4 x 4
            nn.Conv2d(256, 1, 4, 1, 0, bias=False),
            nn.Sigmoid() # Output: Probability
        )

    def forward(self, x):
        return self.disc(x).view(-1, 1).squeeze(1)

# --- Test Block (Verifies Shapes) ---
if __name__ == "__main__":
    z_dim = 100
    gen = Generator(z_dim)
    disc = Discriminator()
    
    # Create fake noise
    z = torch.randn(10, z_dim, 1, 1)
    fake_img = gen(z)
    pred = disc(fake_img)
    
    print(f"✅ Architecture Validated!")
    print(f"Generator Output Shape: {fake_img.shape}") # Should be [10, 1, 28, 28]
    print(f"Discriminator Output Shape: {pred.shape}") # Should be [10]