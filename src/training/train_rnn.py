"""
Train the deterministic RNN latent dynamics model.

Input:
    train_loader: batches of input sequences and next-latent targets
    val_loader: validation batches
    model: RNNModel

Training objective:
    Predict next latent mu using MSE loss.

Output:
    Trained RNN model and training/validation losses.
"""

import torch
import torch.nn as nn


def train_rnn(
    model,
    train_loader,
    val_loader,
    device,
    num_epochs=5,
    learning_rate=1e-3,
    checkpoint_path=None,
):
    """
    Train and validate the RNN model.
    """

    criterion = nn.MSELoss()

    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

    history = []
    best = float("inf")
    for epoch in range(num_epochs):
        # Training
        model.train()

        total_train_loss = 0

        for inputs, targets in train_loader:
            inputs = inputs.to(device)
            targets = targets.to(device)

            optimizer.zero_grad()

            predictions = model(inputs)

            loss = criterion(predictions, targets)

            loss.backward()

            optimizer.step()

            total_train_loss += loss.item()

        average_train_loss = total_train_loss / len(train_loader)

        # Validation
        model.eval()

        total_val_loss = 0

        with torch.no_grad():
            for inputs, targets in val_loader:
                inputs = inputs.to(device)
                targets = targets.to(device)

                predictions = model(inputs)

                loss = criterion(predictions, targets)

                total_val_loss += loss.item()

        average_val_loss = total_val_loss / len(val_loader)

        print(
            f"Epoch {epoch + 1}/{num_epochs} | "
            f"Train Loss: {average_train_loss:.6f} | "
            f"Val Loss: {average_val_loss:.6f}"
        )
        history.append((average_train_loss, average_val_loss))
        if checkpoint_path is not None and average_val_loss < best:
            from pathlib import Path

            best = average_val_loss
            dest = Path(checkpoint_path)
            dest.parent.mkdir(parents=True, exist_ok=True)
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "input_size": model.rnn.input_size,
                    "hidden_size": model.rnn.hidden_size,
                    "latent_dim": model.output_layer.out_features,
                    "num_epochs": epoch + 1,
                    "val_loss": best,
                },
                dest,
            )
    if checkpoint_path is not None:
        model.load_state_dict(
            torch.load(checkpoint_path, map_location=device, weights_only=True)[
                "model_state_dict"
            ]
        )
    return history


if __name__ == "__main__":
    import argparse

    from torch.utils.data import DataLoader

    from src.data.rnn_dataset import load_rnn_datasets
    from src.models.rnn import RNNModel

    p = argparse.ArgumentParser()
    p.add_argument("--archive", default="latent_data")
    p.add_argument("--output", default="run/lstm.pt")
    p.add_argument("--epochs", type=int, default=5)
    args = p.parse_args()
    torch.manual_seed(1224)
    train, val = load_rnn_datasets(args.archive)
    if not len(train) or not len(val) or args.epochs < 1:
        p.error(
            "Need nonempty train and validation sequences and a positive epoch count."
        )
    device = "cuda" if torch.cuda.is_available() else "cpu"
    train_rnn(
        RNNModel().to(device),
        DataLoader(train, 64, shuffle=True),
        DataLoader(val, 64),
        device,
        num_epochs=args.epochs,
        checkpoint_path=args.output,
    )
