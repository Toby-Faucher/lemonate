# Syzygy tablebases on against off, 10+0.1 on the research book (exp 0317)

PR #321 (std-only Syzygy prober, WDL in the search, DTZ at the root; off by default). Base `0850063` (the PR, tables off); candidate `ebcf45c` (the PR plus one test-only commit that loads `/home/agent/data/syzygy`, 3-4-5 man, 290 files, 932 MB, at startup). Bench is identical (1,071,704 nodes): bench sets no tables. SPRT [0, 10], alpha 0.05, beta 0.2, bawn, 10+0.1.
