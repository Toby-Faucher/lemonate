## Summary

Net 8: 120.9M positions (60.8M reused from net 7's set, 60.1M new from main with net 7), same architecture and recipe.

## Tried

1. Data check: no restarts or resumes, no truncated chunks, contiguous chunk numbers (two chunks in flight when a datagen was stopped were discarded); Proxmox chunks sha256-verified at sync.
2. Training 2600 s, 16 P-core threads. Validation loss is not used as a quality signal (review item 14).
3. SPRT on bawn: +13.6 ± 8.5 Elo, LLR 2.96, H1 at 3114 games.

## Surprises

The gain (+14) is smaller than net 7's (+38), the trend of each generation (+43, +38, +14). The net file is the same size, so nodes per second are unchanged, but the tree changes with the net; no speed gate was run (E-cores were busy with data generation). STS was not run for the same reason. The 100M-position retrain with the rest of the E-core data is the next step if the gain is wanted larger.
