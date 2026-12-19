#!/usr/bin/env python3
"""Check the interpreter and libraries used by external baselines."""

from __future__ import annotations

import sys


def main():
    import faiss
    import torch
    import torch_geometric

    print(f"python={sys.executable}")
    print(f"python_version={sys.version.split()[0]}")
    print(f"torch={torch.__version__}")
    print(f"torch_cuda={torch.version.cuda}")
    print(f"cuda_available={torch.cuda.is_available()}")
    print(f"torch_geometric={torch_geometric.__version__}")
    try:
        import dgl
        print(f"dgl={dgl.__version__}")
    except Exception as exc:  # optional for the controlled PyG baselines
        print(f"dgl=unavailable ({type(exc).__name__}: {exc})")
    print(f"faiss={faiss.__version__}")


if __name__ == "__main__":
    main()
