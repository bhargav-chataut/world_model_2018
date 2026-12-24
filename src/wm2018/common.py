"""Project checkpoint loading and frozen VAE encoding."""

import hashlib
from pathlib import Path

import numpy as np
import torch

from src.data.encode_dataset import checkpoint_source, encode_frames, load_vae
from src.models.rnn import RNNModel

from .mixture import MixtureRNN


def digest(path):
    source = checkpoint_source(path)
    data = source.read_bytes() if isinstance(source, Path) else source.getvalue()
    return hashlib.sha256(data).hexdigest()


def read(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def original(path):
    c = read(path)
    assert (c["latent_dim"], c["input_size"], c["hidden_size"]) == (32, 35, 256)
    net = RNNModel()
    net.load_state_dict(c["model_state_dict"], strict=True)
    assert all(torch.isfinite(v).all() for v in net.parameters())
    return net.eval().requires_grad_(False)


def mixture(path):
    ck = read(path)
    m = MixtureRNN(**ck["config"])
    m.load_state_dict(ck["model_state_dict"], strict=True)
    return m.eval().requires_grad_(False)


def cache_split(run, folder, vae_file, device="cpu"):
    """Save means and controls in a separate cache. No frame is borrowed across episodes."""
    dest = run / "features" / folder
    dest.mkdir(exist_ok=True, parents=True)
    vae = load_vae(vae_file, device).requires_grad_(False)
    vh = digest(vae_file)
    for f in sorted((run / folder).glob("*.npz")):
        out = dest / f.name
        rh = digest(f)
        if out.exists():
            with np.load(out) as c:
                if str(c["source_sha"]) == rh and str(c["vae_sha"]) == vh:
                    continue
        with np.load(f) as data:
            z, _ = encode_frames(vae, data["frames"], device, 128)
            np.savez(
                out,
                mu=z,
                actions=data["actions"],
                labels=data["labels"],
                source_sha=rh,
                vae_sha=vh,
            )
        print("encoded", f.stem, flush=True)


def episodes(paths):
    out = []
    for p in paths:
        with np.load(p) as d:
            z, a = d["mu"], d["actions"]
            assert z.shape == (len(a), 32) and a.shape == (len(z), 3)
            seq = np.concatenate([z, a], axis=-1)
            assert np.isfinite(seq).all()
            out.append(torch.from_numpy(seq).float())
    return out


def archive_check(ck, latent, raw):
    with np.load(raw) as d, np.load(latent) as c:
        model = load_vae(ck, "cpu")
        mu, lv = encode_frames(model, d["frames"], "cpu", 128)
        np.testing.assert_array_equal(c["actions"], d["actions"])
        np.testing.assert_allclose(mu, c["mu"], atol=3e-5)
        np.testing.assert_allclose(lv, c["log_var"], atol=3e-5)
        return {
            "frames": len(mu),
            "max_abs_mu": float(abs(mu - c["mu"]).max()),
            "max_abs_log_var": float(abs(lv - c["log_var"]).max()),
        }
