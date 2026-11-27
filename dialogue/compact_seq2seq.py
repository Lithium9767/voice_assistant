"""Store the identical encoder/decoder embedding once in a course checkpoint."""

import argparse
from pathlib import Path
import tempfile

import torch


def share_equal_embedding(checkpoint: dict) -> None:
    """Change the serialization layout only after verifying tensor equality."""
    encoder = checkpoint["en"]["embedding.weight"]
    decoder = checkpoint["de"]["embedding.weight"]
    if encoder.dtype != decoder.dtype or not torch.equal(encoder, decoder):
        raise ValueError("Encoder and decoder embeddings differ; they cannot share storage")
    checkpoint["de"]["embedding.weight"] = encoder


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("input", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    if args.input.resolve() == args.output.resolve():
        p.error("Choose a separate output path to retain the original")
    cp = torch.load(args.input, map_location="cpu", weights_only=True)
    share_equal_embedding(cp)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.NamedTemporaryFile("wb", dir=args.output.parent, delete=False) as handle:
        temp = Path(handle.name)
    try:
        torch.save(cp, temp)
        saved = torch.load(temp, map_location="cpu", weights_only=True)
        if saved["de"]["embedding.weight"].data_ptr() != saved["en"]["embedding.weight"].data_ptr():
            raise RuntimeError("Saved checkpoint unexpectedly contains two embedding buffers")
        for component in ("en", "de"):
            for name, tensor in cp[component].items():
                if not torch.equal(saved[component][name], tensor):
                    raise RuntimeError(f"Round-trip mismatch in {component}.{name}")
        temp.replace(args.output)
    finally:
        temp.unlink(missing_ok=True)
    print(f"{args.input.stat().st_size:,} -> {args.output.stat().st_size:,} bytes")


if __name__ == "__main__":
    main()
