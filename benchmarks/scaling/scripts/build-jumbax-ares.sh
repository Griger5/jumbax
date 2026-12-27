module load python/3.13.5-gcccore-14.3.0
module load openmpi/4.1.4-nvhpc-22.11-cuda-11.7.0
python -m venv $SCRATCH/jumbax-venv/
source $SCRATCH/jumbax-venv/bin/activate
python -m pip install -c benchmarks/constraints.txt -e ./jumbax/core -e ./jumbax/jax/mpdata -e ./jumbax/api -e ".[mpdata-jax-mpi,mpdata-jax-cuda12]"
pip install -r benchmarks/requirements.txt
yes | pip uninstall mpi4jax
pip install setuptools nanobind hatchling hatch-vcs
pip install mpi4jax --no-cache-dir --no-build-isolation --no-deps --only-binary=mpi4jax mpi4jax==1.0.0
