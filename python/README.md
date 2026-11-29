# holoscan-core host tools (`holoscan_core`)

Python tools for [holoscan-core](https://github.com/Foadsf/holoscan-core): read `holoscan_core` MCAP captures, estimate rolling-shutter visual-inertial poses, fuse dense depth into a mesh through the C++ core, evaluate against ground truth, and run the app's behaviour model on the sim3d digital twin.

```sh
pip install -e "./python[test]"      # from a checkout; build core/ first for dense reconstruction
holoscan-core inspect scan.mcap
holoscan-core recon scan.mcap -o out --profile profiles/sm-n950f.json
```

See the repository README and `docs/` for the capture format, units and gates.
