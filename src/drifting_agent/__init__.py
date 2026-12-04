"""drifting-agent: a small self-driving car simulator and RL playground.

The package intentionally keeps heavy dependencies (torch, pygame, gymnasium)
out of ``__init__`` so the core simulator can be imported anywhere.
"""

__version__ = "2.0.0"

__all__ = ["__version__"]
