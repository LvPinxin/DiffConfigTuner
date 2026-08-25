from __future__ import annotations


def compute_fid(generated_dir: str, reference_dir: str, device: str = "cuda") -> float:
    from cleanfid import fid

    return float(fid.compute_fid(generated_dir, reference_dir, device=device))
