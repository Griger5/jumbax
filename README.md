# jumbax

J* Unified Multi-Backend Algorithms eXperiment and **JAX + NUMBA**

[![PyPI](https://img.shields.io/pypi/v/jumbax)](https://pypi.org/project/jumbax/)
[![build](https://github.com/Griger5/jumbax/actions/workflows/build-and-publish.yml/badge.svg)](https://github.com/Griger5/jumbax/actions/workflows/build-and-publish.yml)
[![benchmarks](https://github.com/Griger5/jumbax/actions/workflows/run-benchmarks.yml/badge.svg)](https://github.com/Griger5/jumbax/actions/workflows/run-benchmarks.yml)
[![Linux OK](https://img.shields.io/static/v1?label=Linux&logo=Linux&color=yellow&message=%E2%9C%93)](https://en.wikipedia.org/wiki/Linux)
[![Linux-ARM OK](https://img.shields.io/static/v1?label=Linux-ARM&logo=Linux&color=yellow&message=%E2%9C%93)](https://en.wikipedia.org/wiki/ARM_architecture_family)
[![macOS OK](https://img.shields.io/static/v1?label=macOS&logo=Apple&color=silver&message=%E2%9C%93)](https://en.wikipedia.org/wiki/macOS)

`jumbax` is a multi-backend scientific computing library for Python. The first algorithm is [MPDATA](https://en.wikipedia.org/wiki/MPDATA), an advection solver from computational fluid dynamics. Four separate backends for it are provided: `JAX`, `Numba`, `Fortran` and `C++`. All backends are optional. You install only the ones you want to run or compare.

The same design supports work on the implementations themselves. You can add a new backend, validate it against the reference code and benchmark all of them with one harness.

The project started as a BEng thesis in Applied Computer Science at AGH University of Kraków, and is still being developed.

## Backends

| Key | Package | Based On/Uses | Supported |
|---|---|---|---|
| `jax` | `jumbax-mpdata-jax` | - | JIT, CPU/GPU/TPU, MPI via mpi4jax, field batching |
| `numba` | `jumbax-mpdata-numba` | PyMPDATA | JIT, CPU multithreading |
| `cpp` | `jumbax-mpdata-cpp` | libmpdata++ | CPU multithreading |
| `fortran` | `jumbax-mpdata-fortran` | NCAR MPDATA | - |

The Fortran and C++ backends wrap existing native code. Fortran crosses into Python through an ISO C binding wrapper and compact `nanobind` bindings. The C++ backend uses similar `nanobind` code. `cibuildwheel` builds binary wheels for both, so users need no compiler on supported platforms.

## Install

```sh
pip install jumbax[...]
```

The bare `jumbax` metapackage installs only the core and the API. Extras select backends:

- `mpdata-jax`, `mpdata-numba`, `mpdata-fortran`, `mpdata-cpp`: one backend each
- `mpdata-jax-cuda12`, `mpdata-jax-cuda13`: JAX with CUDA support
- `mpdata-jax-mpi`: JAX with mpi4py and mpi4jax
- `mpdata`: every MPDATA backend
- `all`: all algorithms, all backends

```sh
pip install jumbax[mpdata]
pip install jumbax[all]
pip install jumbax[mpdata-fortran,mpdata-jax-cuda12]
```

Someone who compares C++ against JAX never installs Fortran or Numba and their dependencies.

## Usage

MPDATA integrates the advection equation

$$\partial_t \psi + \nabla \cdot (\mathbf{v}\,\psi) = 0$$

where $\psi$ is the advectee and $\mathbf{v}$ is the advector. The API takes the advector in nondimensional form, as Courant number components $C_i = v_i\,\Delta t / \Delta x_i$, staggered by half a cell along their own dimension.

A context manager selects and configures a backend. Solver calls use one common API:

```python
from jumbax.api.mpdata import setup_mpdata, solve_mpdata
from jumbax.core.common import Dtype
from jumbax.core.mpdata import BoundaryCondition

# psi: advectee, Cx and Cy: advector components, steps: time steps
with setup_mpdata("jax", n_dims=2, n_iters=3, epsilon=1e-12, dtype=Dtype.float32, halo=3, boundary_conditions=[BoundaryCondition.PERIODIC, BoundaryCondition.PERIODIC]):
    result = solve_mpdata(psi, (Cx, Cy), steps)
```

Switching implementations means changing just one string: `"numba"`, `"cpp"` or `"fortran"`. The surrounding code stays the same, which keeps benchmarking and code reusability easy.

The context manager also manages resources and capabilities. With `mpi=True` it creates and frees the MPI communicator. Backends declare `supports_mpi`, `supports_n_threads` and `supports_batched`, and requesting an unsupported feature raises an error at setup time.

Solver signatures use [Array API](https://data-apis.org/array-api/latest/) types rather than NumPy types, since the backends span JAX, Numba and native code.

## Backend Design

- Modular packages: `jumbax-core` holds the registry and base classes, `jumbax-api` holds the user-facing API, and each backend lives in its own package.
- Dynamic discovery: installed backends register through Python entry points in the `jumbax.backends.mpdata` group. The core never imports a backend you did not install.
- Decorator registry: a backend class registers itself with `@add_mpdata_backend("name")`. Users never touch the registry. The pattern extends to new algorithms.
- Independent licensing: each backend package carries its own license, so implementations with different licensing terms, including proprietary ones, can plug into the MIT core.

Adding a backend takes a class and an entry point:

```python
from jumbax.core.mpdata import MPDATABackend
from jumbax.core.mpdata.available_backends import add_mpdata_backend

@add_mpdata_backend("my_backend")
class MyBackend(MPDATABackend):
    supports_mpi = False
    supports_n_threads = False
    supports_batched = False

    def solve(self, scalar_field, vector_field, steps):
        ...
```

```toml
[project.entry-points."jumbax.backends.mpdata"]
my_backend = "my_package.backend"
```

## Benchmarks

The `benchmarks/` directory holds the suites, with results stored as JSON in `benchmarks/results/`:

- `implementations_comparison`: all four backends against a NumPy reference implementation from [Arabas et al. 2014](https://doi.org/10.48550/arXiv.1301.1334)
- `compilation_time`: JAX vs. Numba
- `independent_fields`: batching many small, independent fields into one solve
- `floating_point_precision`: performance comparison across different float precisions
- `tpu_google_colab`: Self-contained Jupyter Notebook, which can be run on Google Colab with CPU, GPU and TPU runtimes

CI runs reduced versions of the suites.

## Under development

- EasyBuild recipes for deployment on HPC systems
- Benchmarks on the Ares cluster at ACC Cyfronet
- More robust Array API interoperability

## Repository layout

- `jumbax/core`: the `jumbax-core` package
- `jumbax/api`: the `jumbax-api` package
- `jumbax/jax`, `jumbax/numba`, `jumbax/fortran`, `jumbax/cpp`: backend packages
- `benchmarks/`: suites, configs and results
- `thesis/`: thesis source

## License
Copyright (c) 2026 Gracjan Adamus

The metapackage, core, API and JAX backend are MIT. See [LICENSE](LICENSE). Backends that wrap upstream code keep the upstream license, for example GPLv3 for PyMPDATA and libmpdata++. See the LICENSE file in each package.