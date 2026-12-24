# Contributing

Reproduce the [development checks](README.md#development) before opening a pull request. Add a small deterministic fixture, a positive check with known timing or geometry, and a negative or ambiguous control. Describe the units, score, assumptions and failure cases in the relevant guide. Keep network access opt-in and tests offline.

For field validation, report the reference coverage, device, duration, alterations, expected result, top alternative and all withheld cases. Use a separate evaluation set after adjusting thresholds. Please do not commit recordings of private individuals, location data, restricted archives or credentials. Use synthetic measurements for a minimal reproducer.

Run `ruff format --check .` and `traceclock validate` on changed case examples. Before releasing a new model or preprocessing path, record the exact upstream checkpoint, license, artifact sizes, hashes and runtime versions. Re-evaluate true and absent matches on independent material. Document the change in wrong acceptances and abstentions in [the validation plan](docs/validation.md). Do not put weights in Git. Test the pinned files with `bash benchmarks/models.sh models cpu` and, when available, the CUDA equivalent.
