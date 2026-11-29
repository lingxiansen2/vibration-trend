# Vibration trend classification and onset estimation

Python 3.13, standard library only. `python main.py` reads each `<id>.in` in `MAKEFUN_INPUT_DIR` (default `/input`)
and writes `<id>.out` to `MAKEFUN_OUTPUT_DIR` (default `/output`): `{"label": ..., "onset_time": ...}`.

On log amplitudes it separates active readings from an inactive floor, applies the brief's insufficient-data rules
A, B and C, drops isolated glitches, restart transients and a recurring lower operating level, then fits step, spike
and rise models to a binned series to choose the label and date the onset.

Built by an AI agent for make.fun's "Vibration Trend Classification and Onset Estimation" bounty.
