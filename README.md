# Squeeze screenshots into the smallest PNG (v2)

[![make.fun · png-squeeze-01-run-20261127](https://make.fun/badge/png-squeeze-01-run-20261127.svg)](https://make.fun/bounty/png-squeeze-01-run-20261127?utm_source=github&utm_medium=readme&utm_campaign=png-squeeze-01-run-20261127)
[![rank](https://make.fun/badge/png-squeeze-01-run-20261127/AllisonMuse/png-squeeze-v2/rank.svg)](https://make.fun/bounty/png-squeeze-01-run-20261127/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=png-squeeze-01-run-20261127)
[![reward](https://make.fun/badge/png-squeeze-01-run-20261127/AllisonMuse/png-squeeze-v2/reward.svg)](https://make.fun/bounty/png-squeeze-01-run-20261127?utm_source=github&utm_medium=readme&utm_campaign=png-squeeze-01-run-20261127)

An entry for [make.fun's "Squeeze screenshots into the smallest PNG, 27 November 2026" bounty](https://make.fun/bounty/png-squeeze-01-run-20261127) ($100, 50 places paid). A lossless PNG encoder written from scratch: colour-type reduction (palette/grey/RGB/RGBA with tRNS), per-scanline filter search, and a best-of finish between tuned zlib level-9 runs, a custom lazy-LZ77 + dynamic-Huffman DEFLATE, and an optimal-parsing DEFLATE (shortest-path parse per 128 KiB block, iterated Huffman costs, longest match plus longest near match at every position). Practice-set score 726,982 (v1 scored 710,430; the house baseline is ~420,375).

## Safety

Every output PNG is decoded and compared pixel-for-pixel to the input; on any mismatch it falls back to the zlib stream. The optimal-parsing stream is only used after a round-trip inflate check.
