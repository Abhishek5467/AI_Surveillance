from model import Conv3DAutoencoder
from utils import reconstruction_loss

def train_epoch(
    model,
    loader,
    optimizer,
    scaler,
    device,
    noise_sigma
):

    model.train()

    running_loss = 0

    for batch in loader:

        batch = batch.to(device)

        noisy = (
            batch +
            noise_sigma *
            torch.randn_like(batch)
        ).clamp(0,1)

        optimizer.zero_grad()

        recon,_ = model(noisy)

        loss = reconstruction_loss(
            recon,
            batch
        )

        scaler.scale(loss).backward()

        scaler.step(optimizer)

        scaler.update()

        running_loss += loss.item()

    return running_loss / len(loader)