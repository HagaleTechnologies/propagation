"""Size limits a v1 prediction surface must stay under (PRO-28).

docs/SPEC-contract-notes.md "Validation and limits" states these numbers; a test keeps the two in
step. Byte limits are "smaller than": the reader refuses once a count reaches the limit, so no
more than the limit is ever read or decompressed.
"""
from __future__ import annotations

# gzip input as read must be smaller than this. The largest surface MAX_CELLS allows gzips to
# about 1.38 MB (measured), so a real file is far below it; it stops a huge upload before inflating.
MAX_COMPRESSED_BYTES = 10_000_000

# The JSON text, after gzip if any, must be smaller than this (the ticket's 25 MB). 100,000 cells
# measured 7.04 MB compact and 8.64 MB with default separators.
MAX_EXPANDED_BYTES = 25_000_000

# n_cells at most this, and no `columns` array longer than this. 2.5x the notes' top estimate of
# 40k active cells; bounds the schema walk at about 13 s of CPU (about 120 us per cell, measured).
MAX_CELLS = 100_000

# n_cells x len(horizons_s) at most this (an empty surface counts as 1 cell). A cell limit alone
# does not bound the work: 60 cells x 86,401 horizons took 85 s of schema time (measured). Equals
# MAX_CELLS at the canonical 6 horizons, so it never binds first for a canonical surface.
MAX_HORIZON_SLOTS = 600_000
