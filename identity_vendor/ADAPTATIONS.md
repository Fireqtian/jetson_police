# Identity tracking source provenance

The source URLs, original byte sizes, Ultralytics v8.3.0 tag and OSNet commit
are recorded in `provenance.json`. Byte sizes describe upstream downloads,
before the following local adaptations. Preserve both bundled licenses.

- Ultralytics tracking/Kalman/GMC code is AGPL-3.0; OSNet is MIT.
- Only axis-aligned person boxes are supported.
- A small NumPy box-conversion and logging shim replaces the complete
  Ultralytics package. This avoids installing or replacing the Jetson GPU stack.
- Matching uses SciPy with explicit unmatched-node costs rather than LAP and
  disables automatic package installation. Rotated-box matching is omitted.
- BOTrack feature history is initialized before the first supplied ReID feature.
- `identity_models.py` connects the official MSMT17 OSNet encoder to BoT-SORT,
  applies a conservative appearance contradiction gate, and preserves clean
  appearance memory during heavy person overlap. These adaptations mean the
  integration is not a reproduction of the paper's benchmark configuration.
- OSNet runs with `pretrained=False` followed by loading the explicitly prepared
  ReID checkpoint. ImageNet-only weights are not used as identity weights.

No dependency, model or benchmark accuracy is silently substituted at runtime.
