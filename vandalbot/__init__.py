"""zhwiki-vandal-bot: a neural-network assisted anti-vandalism worker.

The package is intentionally dependency-light (requests + numpy) so that it can
run on a small CPU-only VPS.  It is *not* a turn-key authority to revert: the
default configuration is read-only/shadow mode, and write mode is gated by
several independent safeguards.  See docs/SAFETY.md and docs/BRFA.md.
"""

__version__ = "0.1.0"
