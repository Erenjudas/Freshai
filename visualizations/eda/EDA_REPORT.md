# FreshLens AI: EDA summary

- **total images**: 14160
- **analysed variant**: processed
- **analysed images**: 14160
- **augmented by name**: 8943
- **unparsed**: 0
- **corrupted**: 0
- **originals**: 5217
- **classes**: 24
- **imbalance ratio**: 12.55
- **smallest class**: Cucumber_Rotten (47)
- **largest class**: Tomato_Fresh (590)
- **exact duplicate files**: 40
- **identical pixel copies**: 40
- **near duplicate pairs**: 1140
- **source groups**: 13572
- **conflict groups**: 68
- **quarantined images**: 416
- **random split leakage pct**: 5.3
- **stats only balanced acc**: 0.754
- **train images**: 3354
- **val images**: 710
- **test images**: 737

## Decisions for training
- Use split.csv. Augment only the train split, on the fly.
- Report per-class recall, macro-F1 and Rotten-to-Fresh errors, not accuracy alone.
- Use class weights if the imbalance ratio is high.

## Limits
- Hashing cannot prove two photos show different physical items (burst shots, other angles).
- Augmentation detection relies on file names. Review the example grids.
- Class-level shelf-life ranges are not observed per-item shelf life.