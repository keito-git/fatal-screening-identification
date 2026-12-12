# Pre-registration of the British analysis (verbatim, in Japanese)

`PREREG_confirm_uk.md` and `japan_curve_frozen.json` were written on 2026-12-11 before any British
crash counts by cell were examined. Their SHA-256 hashes are in `PREREG.sha256`
(check with `shasum -a 256 -c PREREG.sha256` after replacing the `confirm_uk/` prefix).

Summary in English:
- The plan tested a reliability-based prediction of capture on STATS19 2021–2025 with a universe of
  cells defined by collisions in the history years, and fixed criteria P1–P4 in advance.
- The pre-registered verdict was "refuted" (P1 = 0.81, P2 = 0.56); failures concentrated in 500-m cells.
- `DEVIATIONS.md` records two changes: D1 fixes a coding error in the summary script; D2 is a
  post hoc analysis with the universe fixed by 2021–2022 collisions and history 2023–2024.
  The paper reports the D2 design and labels the British results as exploratory confirmation.
