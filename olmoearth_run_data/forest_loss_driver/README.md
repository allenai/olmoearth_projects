History
-------

- 2026-04-20: Replace model.yaml with
  20260401_forest_loss_driver_peru_phase2/config.yaml_airstripfix_02
  which is trained with new annotations in Peru that ACA completed in
  March 2026.
- 2026-11-22: Replace the model with
  20261120_forest_loss_driver_hierarchy/config.yaml_00 (best epoch 46) from
  rslearn_projects `data/forest_loss_driver/20261120_hierarchy/config.yaml`, trained on
  6,297 ACA annotations with the three-level label hierarchy. It predicts the 22 leaves
  of the hierarchy (`driver` property, with leaf probabilities in `probs`) instead of
  the 10 flat categories; the deploy pipeline derives the Level 1/2 nodes and the
  legacy 10-class `category` from the leaf probabilities (see
  `olmoearth_projects/projects/forest_loss_driver/deploy/hierarchy.py`). Val (622
  windows): set accuracy 0.635, leaf 0.583, Level 1 0.835, Level 2 0.715, legacy
  0.786.
  - Uses OlmoEarth-v1.2-Base and 128x128 windows in the local UTM zone at 10 m/pixel
    (center-cropped to 64x64), as in training. The Sentinel-2 layers in
    `dataset.json` are unchanged.
  - `model.yaml` only uses rslearn classes: the training head and task from
    rslearn_projects (`HierarchicalClassificationHead`, `HierarchicalForestLossTask`)
    only differ in the loss and label format, so `ClassificationHead` and
    `ClassificationTask` give the same predictions and the checkpoint loads strictly.
  - Checkpoint: `gs://ai2-rslearn-projects-data/projects/20261120_forest_loss_driver_hierarchy/config.yaml_00/best.ckpt`
    (WEKA: `/weka/dfive-default/rslearn-eai/projects/20261120_forest_loss_driver_hierarchy/config.yaml_00/best.ckpt`).
  - Studio model `7606e593-ba70-48cb-b5f9-f032771a155f` in the Forest Loss Driver
    Colombia 12 Demo project. This is a legacy (not unified) config: a unified config
    can describe the model, but Studio rejects unified-config requests whose
    observation window extends into the future, which the 180-day post-loss window of
    every recent event does.
  - The monoculture model is no longer run by the deploy pipeline; events from earlier
    runs keep their `monoculture_category`.
- 2026-12-05: Replace the model with 20261205_forest_loss_driver_weekly/config.yaml_00
  (best checkpoint) from rslearn_projects `data/forest_loss_driver/20261205_weekly/config.yaml`
  (branch `favyen/20261205-forest-loss-weekly`), trained on the same annotations, labels
  and splits as the hierarchy model. It inputs four 60-day Sentinel-2 mosaics followed
  by eight weekly mosaics, so an event can be predicted with however many weeks of
  images there are after it (up to eight), instead of needing images up to six months
  after it. Val set accuracy with 1/2/4/8 weeks after the event: 0.629/0.632/0.646/0.627
  (the hierarchy model gets 0.627 on the same 622 windows with its 4 + 4 images).
  - `olmoearth_config.yaml` is a unified config (Studio no longer runs legacy configs,
    so `dataset.json`, `model.yaml` and `olmoearth_run.yaml` are removed). The
    prediction time R is `oe_start_time` on each feature: the 60-day mosaics cover
    [R-296d, R-56d] and the weekly mosaics [R-56d, R], least cloudy first, and each
    window can fall back to up to four older periods when a period has no scenes.
    There is no window after R, so Studio accepts requests as long as R is not in the
    future. The deploy pipeline sets R to eight weeks after the event, or one day
    before now for recent events (events from the last two days are left for the next
    run), and restores the event time afterwards.
  - The model is OlmoEarth-v1.2-Base with real timestamps and a token per timestep,
    attention pooling over the timesteps, and the same pooling decoder as before.
    `ClassificationHead`/`ClassificationTask` replace the training head and task (see
    above), so the checkpoint loads strictly. 64x64 windows in the local UTM zone at
    10 m/pixel.
  - Checkpoint: `gs://ai2-rslearn-projects-data/projects/20261205_forest_loss_driver_weekly/config.yaml_00/best.ckpt`
    (WEKA: `/weka/dfive-default/rslearn-eai/projects/20261205_forest_loss_driver_weekly/config.yaml_00/best.ckpt`).
  - Studio model `99f2fcf3-4fc3-4151-8a95-664d1a8d55d3` in the Forest Loss Driver
    Colombia 12 Demo project.
- 2026-12-10: Replace the model with 20261209_forest_loss_driver_weekly/config.yaml_00
  (best checkpoint) from rslearn_projects `data/forest_loss_driver/20261209_weekly/config.yaml`
  (branch `favyen/20261208-forest-loss-weekly-v2`). Same architecture, classes, annotations,
  labels and splits as the 2026-12-05 model, but trained without fallback weeks: weeks
  with no Sentinel-2 scenes are skipped instead of being replaced by older weeks, so the
  weekly mosaics always come from the eight weeks before R. Training samples come from
  rslearn's `ChangeTimeSeriesSampler`. Val set accuracy with 1/2/4/8 weeks after the
  event: 0.618/0.614/0.618/0.613.
  - `olmoearth_config.yaml`: the weekly observation drops `recovery_periods: 4` and sets
    `min_periods: 1`, so a window needs at least one weekly mosaic. The 60-day
    observation is unchanged (it still falls back to up to four older periods).
    `min_periods` needs olmoearth_monorepo #134, in production since release #146.
  - Checkpoint: `gs://ai2-rslearn-projects-data/projects/20261209_forest_loss_driver_weekly/config.yaml_00/best.ckpt`
    (WEKA: `/weka/dfive-default/rslearn-eai/projects/20261209_forest_loss_driver_weekly/config.yaml_00/best.ckpt`).
  - Studio model `f5294073-236d-4aae-9e51-c174ce497b2f` in the Forest Loss Driver
    Colombia 12 Demo project.
