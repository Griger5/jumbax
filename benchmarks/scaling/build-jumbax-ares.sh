#!/bin/bash -l
#SBATCH --job-name=jumbax-build
#SBATCH --partition=plgrid
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=56G
#SBATCH --time=24:00:00
#SBATCH --output=jumbax-build-%j.log

set -e
cd "$SLURM_SUBMIT_DIR"

module purge
module load python/3.11.5-gcccore-13.2.0

venv="$HOME/eb-5.4.2-py311"
if [[ ! -x "$venv/bin/python" ]]; then
    python3.11 -m venv "$venv"
fi
source "$venv/bin/activate"

if ! python -m pip show easybuild 2>/dev/null | grep -Fxq 'Version: 5.4.2'; then
    python -m pip install --upgrade pip
    python -m pip install 'easybuild==5.4.2'
fi

python --version
python -m pip --version
eb --version

export EASYBUILD_PREFIX="${EASYBUILD_PREFIX:-$SCRATCH/jumbax-easybuild}"
export EASYBUILD_BUILDPATH="$SCRATCH/jumbax-eb-build"
export EASYBUILD_SOURCEPATH="$SCRATCH/jumbax-eb-sources"
export JAX_PLATFORMS=cpu

ec="$PWD/easybuild/easyconfigs"
jax_recipe="$ec/j/jumbax-mpdata-jax/jumbax-mpdata-jax-0.0.2.post1-gfbf-2026.1"
mpi_recipe="$ec/m/mpi4jax/mpi4jax-0.9.1.post3-foss-2026.1"

eb "${jax_recipe}.eb" "${mpi_recipe}.eb" --robot="$ec"

eb "${jax_recipe}-CUDA-12.9.1.eb" "${mpi_recipe}-CUDA-12.9.1.eb" --robot="$ec" --accept-eula-for=CUDA