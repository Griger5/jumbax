python -m venv $SCRATCH/jumbax-venv/
source $SCRATCH/jumbax-venv/bina/activate
python -m pip install -c benchmarks/constraints.txt -e ./jumbax/core -e ./jumbax/jax/mpdata -e ./jumbax/api -e ".[mpdata-jax-mpi,mpdata-jax-cuda12]"
pip install -r benchmarks/requirements.txt
pip uninstall mpi4jax
pip install setuptools nanobind
pip install mpi4jax --no-cache-dir --no-build-isolation --no-binary mpi4jax