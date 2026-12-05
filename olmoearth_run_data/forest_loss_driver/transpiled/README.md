## Transpiled rslearn configs (generated, for review)

What olmoearth_run turns `../olmoearth_config.yaml` into for a prediction. olmoearth_run
generates these itself at run time; they're here so the unified config can be reviewed
against the rslearn_projects training config (`data/forest_loss_driver/20261205_weekly/config.yaml`).

Generated with `transpile.py` from olmoearth_monorepo develop at `e64ff36a`. `<dataset_path>`
and `<model_stage_root>` stand for the per-prediction paths olmoearth_run fills in.

- **Inputs.** `sentinel2_l2a_lookbehind_0` (four 60-day mosaics ending 56 days before
  the prediction time) and `sentinel2_l2a_lookbehind_1` (eight weekly mosaics ending at
  the prediction time) are fed to the model as one 12-image `sentinel2_l2a` time series
  in chronological order, like `ChangeTimeSeriesSampler` with `select: latest` in
  training. The time ranges include the four recovery periods; rslearn uses the most
  recent periods that have scenes. `OlmoEarthNormalize` is added automatically, with
  the training band order.
- **Model.** Same encoder and decoders as training, with `ClassificationHead` instead of
  the training head (no weights, same softmax).
- **Data source.** olmoearth_run picks the Sentinel-2 data source from its deployment
  (`RSLEARN_DATA_SOURCE`); these files were generated with the default (Planetary
  Computer). Training used olmoearth_datasets.
- **`autocast_dtype: float32`** appears only because these were transpiled on a CPU.

### Regenerating

After editing the unified config, run this from the olmoearth_monorepo `services/run`
directory:

```bash
PYTHONPATH=src:../../packages/shared/src python <path to this folder>/transpile.py
```
