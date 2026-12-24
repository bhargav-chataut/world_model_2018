"""
Create Dataset for training the RNN.

Requirement: latent_dir containing encoded .npz episode files with mu, log_var, actions

Parameters:
    latent_dir: folder containing encoded episode files
    sequence_length: number of consecutive timesteps in one sample
    val_split: percentage of whole episodes used for validation

Output:
    train_dataset: RNNDataset containing training sequences
    val_dataset: RNNDataset containing validation sequences

Each sample contains:
    current_sequence:(sequence_length, 35) 32 mu values + 3 action values
    next_sequence: (sequence_length, 32) 32 next mu values

For now, log_var is stored in the encoded files but is not used
for the deterministic RNN baseline.
"""

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

class RNNDataset(Dataset):
    def __init__(self, episode_files, sequence_length=32):
        """
        Load encoded episodes and create valid sequence starting points.
        """
        self.sequence_length = sequence_length

        self.episodes = []
        self.samples = []

        for file_index, file in enumerate(episode_files):
            data = np.load(file)

            mu = torch.from_numpy(data["mu"]).float()
            actions = torch.from_numpy(data["actions"]).float()

            self.episodes.append(
                (mu, actions)
            )

            episode_length = len(mu)

            number_of_sequences = (
                episode_length - sequence_length
            )

            for start in range(number_of_sequences):
                self.samples.append(
                    (file_index, start)
                )

    def __len__(self):
        """
        Return total number of sequence samples.
        """
        return len(self.samples)

    def __getitem__(self, index):
        """
        Return one sequence for RNN training.
        """
        file_index, start = self.samples[index]

        mu, actions = self.episodes[file_index]

        end = start + self.sequence_length

        current_mu = mu[start:end]
        current_actions = actions[start:end]

        next_mu = mu[start + 1:end + 1]

        inputs = torch.cat(
            [current_mu, current_actions],
            dim=-1
        )

        targets = next_mu

        return inputs, targets


def load_rnn_datasets(
    latent_dir,
    sequence_length=32,
    val_split=0.1
):
    """
    Split whole episodes into training and validation datasets.
    """
    episode_files = sorted(
        Path(latent_dir).glob("episode_*.npz")
    )

    if len(episode_files) < 2 or not 0 < val_split < 1:
        raise ValueError("Use at least two episodes and a validation fraction between zero and one.")

    split_index = int(
        len(episode_files) * (1 - val_split)
    )

    split_index = max(1, split_index)
    train_files = episode_files[:split_index]
    val_files = episode_files[split_index:]

    train_dataset = RNNDataset(
        train_files,
        sequence_length=sequence_length
    )

    val_dataset = RNNDataset(
        val_files,
        sequence_length=sequence_length
    )

    return train_dataset, val_dataset

if __name__ == "__main__":

    dataset, validation = load_rnn_datasets(
        latent_dir="latent_data",
        sequence_length=32
    )

    if not len(dataset):
        raise ValueError("No training sequence fits. Shorten sequence_length.")
    print("Number of sequences:", len(dataset))

    inputs, targets = dataset[0]

    print("Input shape:", inputs.shape)
    print("Target shape:", targets.shape)
