## Summary

Net 9's data and recipe with v3 inputs (king mirroring); H1 at 2942 games, +10.0 ± 8.0 Elo.

## Tried

1. Trained net10a from scratch with `--arch v3` (no `--init`: net 9's weights mean other squares under mirroring).
2. Scored it on the fixed 1M val file: level on val, 0.5% better on val_result.
3. SPRT [0, 10] on bawn against main with net 9: H1.

## Surprises

The val loss is level with net 9's (0.008227 against 0.008220) while val_result is 0.5% better and the match reads +10. Two nets is too few to say whether val_result predicts the match better than val. The 95% interval (+2.0 .. +18.0) is
wide: H1 at elo1 = 10 only says +10 is likelier than 0. A longer confirmation, and net10b with 4 king buckets, are
the follow-ups.
