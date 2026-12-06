# Upstream notes

This repo vendors the source from Matt's fork of SUPIR
(https://github.com/DoubtfulTurnip/SUPIR, originally
https://github.com/Fanghua-Yu/SUPIR).

At the time of vendoring (August 2026), the fork was 26 commits ahead of
upstream and 4 commits behind. The 4 upstream commits it was missing only
touched `README.md` wording, no code, so nothing needed merging back.

The fork's own changes on top of upstream:

- Custom updates to `requirements.txt`
- Custom updates to `gradio_demo.py`
- Custom updates to `CKPT_PTH.py`
- Custom updates to `options/SUPIR_v0.yaml`

These were mostly dependency-pinning and path fixes needed to get the app
running reliably; see the fork's commit history for full detail.

## Resync notes

`SUPIR/models/SUPIR_model.py` was missing from the first vendoring because a
bare `models/` ignore rule excluded every directory named `models`. It was
restored from upstream (Fanghua-Yu/SUPIR). `tests/check_config_targets.py`
fails CI if any config `target:` has no matching file.

`options/SUPIR_v0_Juggernautv9_lightning.yaml` expects a Juggernaut Lightning
checkpoint at `/workspace/models/Juggernaut Lightning/`. The entrypoint does
not download it; place it there yourself if you use that config.
