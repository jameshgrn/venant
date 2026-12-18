# Contributing to venant

Bug reports, hydraulic test cases, documentation improvements, and pull requests are welcome.

## Development setup

Requirements: CMake 3.20+, a C++20 compiler, and Python 3.10+ (`uv` recommended). On macOS, Metal shader builds require Xcode's Metal Toolchain (`xcodebuild -downloadComponent MetalToolchain`).

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel
uv sync --extra tabular --extra geo --group dev
```

## Verification before opening a PR

Run the targeted C++ and Python checks that cover your changes:

```sh
ctest --test-dir build -L cpu --output-on-failure
ctest --test-dir build -L metal --output-on-failure   # macOS with Metal GPU
ctest --test-dir build -L cuda --output-on-failure    # Linux with NVIDIA GPU

uv run --no-sync pytest -q -m "not metal and not cuda and not benchmark"
uv run --no-sync ruff check python tests benchmarks examples
uv run --no-sync ruff format --check python tests benchmarks examples
uv run --no-sync ty check python tests benchmarks examples
```

Keep C++ core invariants intact:
- SI units everywhere (`m`, `m^2`, `m^3/s`, `m/s`, `s`, `g = 9.80665 m/s^2`).
- `sizeof(venant::Cell<float>) == 32` bytes (`sizeof(venant::Cell<double>) == 64` bytes).
- Open pull requests from feature branches rather than pushing directly to `main`.

## Licensing and Contributor License Agreement (CLA)

`venant` is currently distributed under the GNU Affero General Public License v3.0 ([LICENSE](LICENSE)). To preserve the ability to re-license or offer commercial dual-licensing in the future, external pull requests require contributor agreement to a standard permissive grant (allowing the project maintainer to distribute contributed changes under AGPL-3.0 or alternative licenses). If you plan to submit a code PR, please note in the PR description that you agree to these terms or open an issue first to discuss the change.
