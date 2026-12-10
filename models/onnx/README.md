# ONNX export and verification

## Verified Random Forest exports

The Day 5 point forecasts for solar, total wind, and total renewable are
converted with skl2onnx and verified with ONNX Runtime. The verification
tolerance is 0.02 MW maximum absolute difference against the original joblib
Random Forest estimator on the chronological validation feature matrix.

## HistGradientBoosting conversion

The nine Day 6 quantile estimators are converted independently as conversion
experiments. Conversion success is recorded separately from numerical
verification. HGB artifacts that fail the 1e-4 MW maximum absolute tolerance
are not marked verified.

## Metadata

Each `.onnx` file has a matching `.json` sidecar declaring:

- Target and quantile.
- Model family and version.
- Ordered feature names.
- Input dtype and shape.
- 60-minute resolution.
- 60-minute horizon.
- Hourly-only status.

## Limitations

ONNX Runtime inference is not yet a 15-minute production foundation. Conversion
does not imply production readiness, and a verified artifact remains subject
to the original feature availability assumptions.

## Verification safety

Normal inference accepts only sidecars with `verification_status="verified"`,
`verified=true`, `numerical_equivalence=true`, and
`normal_inference_allowed=true`.

All HGB sidecars use `verification_status="unverified"`, block normal inference,
and permit only explicitly enabled diagnostic execution. Diagnostic execution
uses a separate API and does not convert an unverified model into a verified
one.
