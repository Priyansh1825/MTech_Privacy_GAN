import torch
import torch.nn as nn
import torch.optim as optim
from torchvision.utils import save_image
from opacus import PrivacyEngine
import copy

# Import our custom modules
from model import Generator, Discriminator
from data_loader import get_data_loader

# --- Hyperparameters ---
LR = 0.0002
BATCH_SIZE = 64
Z_DIM = 100
EPOCHS = 5
DELTA = 1e-5
MAX_GRAD_NORM = 1.0
NOISE_MULTIPLIER = 1.1

device = "cuda" if torch.cuda.is_available() else "cpu"

def train():
    print(f"✅ Initializing Model on {device}...")
    
    # 1. Setup Models
    gen = Generator(z_dim=Z_DIM).to(device)
    disc = Discriminator().to(device) # This will be the "Private" discriminator

    # 2. Setup Optimizers
    gen_opt = optim.RMSprop(gen.parameters(), lr=LR)
    disc_opt = optim.RMSprop(disc.parameters(), lr=LR)

    # 3. Load Data
    dataloader = get_data_loader(batch_size=BATCH_SIZE)
    print(f"✅ Data Loaded. Batch size: {BATCH_SIZE}")

    # 4. Attach Privacy Engine
    privacy_engine = PrivacyEngine()
    
    # This wraps 'disc' with privacy hooks.
    # 'disc' is now a GradSampleModule (Private)
    disc, disc_opt, dataloader = privacy_engine.make_private(
        module=disc,
        optimizer=disc_opt,
        data_loader=dataloader,
        noise_multiplier=NOISE_MULTIPLIER,
        max_grad_norm=MAX_GRAD_NORM,
    )
    
    # --- THE FIX: Create a clean shadow copy for Generator training ---
    # We use this ONLY to pass gradients to the Generator.
    # It has NO privacy hooks, so it CANNOT crash.
    disc_clean = Discriminator().to(device)
    
    print(f"✅ Privacy Engine Attached! Starting Training...")

    # 5. Training Loop
    for epoch in range(EPOCHS):
        for batch_idx, (real, _) in enumerate(dataloader):
            real = real.to(device)
            current_batch_size = real.shape[0]

            # ==================================
            # 1. Train Discriminator (Use Private Model)
            # ==================================
            disc.train()
            disc_opt.zero_grad()
            
            # Real Data
            disc_real = disc(real).reshape(-1)
            loss_disc_real = -torch.mean(disc_real)
            
            # Fake Data
            noise = torch.randn(current_batch_size, Z_DIM, 1, 1).to(device)
            fake = gen(noise)
            # Detach because we are only updating Disc here
            disc_fake = disc(fake.detach()).reshape(-1)
            loss_disc_fake = torch.mean(disc_fake)
            
            loss_disc = loss_disc_real + loss_disc_fake
            loss_disc.backward()
            disc_opt.step()

            # ==================================
            # 2. Train Generator (Use Clean Shadow Model)
            # ==================================
            # SYNC: Copy weights from Private Disc -> Clean Disc
            # We access ._module because 'disc' is wrapped by Opacus
            disc_clean.load_state_dict(disc._module.state_dict())
            
            gen_opt.zero_grad()
            
            noise = torch.randn(current_batch_size, Z_DIM, 1, 1).to(device)
            fake = gen(noise)
            
            # Pass through CLEAN discriminator (No Opacus hooks = No Crash)
            output = disc_clean(fake).reshape(-1)
            loss_gen = -torch.mean(output)
            
            loss_gen.backward()
            gen_opt.step()

            # --- Logging ---
            if batch_idx % 100 == 0:
                epsilon = privacy_engine.get_epsilon(DELTA)
                print(
                    f"Epoch [{epoch}/{EPOCHS}] Batch {batch_idx} \n"
                    f"Loss D: {loss_disc.item():.4f}, Loss G: {loss_gen.item():.4f} \n"
                    f"Privacy Budget (ε): {epsilon:.2f}"
                )

                with torch.no_grad():
                    fake = gen(noise)
                    img_grid = fake * 0.5 + 0.5 
                    save_image(img_grid, f"epoch_{epoch}_batch_{batch_idx}.png")
                    print(f"📸 Image saved: epoch_{epoch}_batch_{batch_idx}.png")

if __name__ == "__main__":
    train()