# NOTE on results/qr_coverage_w3.{txt,json} (2026-12-23, QR; advisor-adopted)

The `t` / `p_t` values in results/qr_coverage_w3.txt (sha 4311a4f5, left byte-unchanged so its citations stay valid) use a Satterthwaite df that omits the MS_E term. They are SUPERSEDED by the textbook df in scripts/tci_fixed.py (6075c874); every cited value is re-derived in results/tci_fixed_rederive.txt (2440269b), and coverage of both versions is in results/qr_tci_sim.txt (0af6f585). Per QUALITY.md (2026-12-23), W < 10 intervals are descriptive.
