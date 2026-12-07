#!/bin/bash
#SBATCH --job-name=urgent-simulation
#SBATCH --partition=normal
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --time=24:00:00
#SBATCH --mem=32G

set -e
cd "$SLURM_SUBMIT_DIR"
#pixi run -e worker python examples/epanet/workflow.py examples/epanet/complex_model/optimization-complex.json --start-date 2024-01-01
pixi run -e worker python examples/epanet/workflow.py examples/epanet/simple_model/optimization-simplified.json --start-date 2024-01-01