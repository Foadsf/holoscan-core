# Contributing

Thanks for helping. Issues and pull requests are welcome.

## Before you open a pull request

1. Run the checks in [AGENTS.md](AGENTS.md#checks-before-committing) for the parts you changed.
2. If you changed the capture format, the app's intents or its report, update the docs and the twin model in the same pull request.
3. Describe what changed in behaviour, how you verified it, and on which devices or emulators (model and Android version). Results from the sim3d twin are welcome but must be labelled as twin results.

## Adding a phone

If your phone publishes no `LENS_INTRINSIC_CALIBRATION`, add a rig profile in `profiles/` (see `profiles/sm-n950f.json`) with the intrinsics at a stated resolution and where they come from: a calibration you ran (tool and board), or a spec-sheet estimate. Run `adb shell am start -n io.github.foadsf.holoscan/.ScanActivity --es action probe --es run_id probe` and attach the report, after removing serial numbers.

## License

By contributing you agree that your contributions are licensed under Apache-2.0.
