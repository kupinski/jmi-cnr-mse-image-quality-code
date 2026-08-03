# Code for "The Limits of CNR and MSE in Medical Image Quality"

This repository contains the Python code used to generate the simulation figures and metric-summary table for the manuscript:

> Matthew A. Kupinski, "The Limits of CNR and MSE in Medical Image Quality," submitted to the *Journal of Medical Imaging* special issue honoring Harrison H. Barrett.

The script generates examples illustrating when contrast-to-noise ratio (CNR) and mean-squared error (MSE) do, and do not, track task-based image quality, including the signal-contrast-ratio and NPW-detectability summaries used in the revised manuscript.

## Contents

- `generate_figures.py`: Generates all example figures and the LaTeX metric-summary table.
- `requirements.txt`: Minimal Python package requirements.
- `LICENSE`: MIT license.

## Requirements

Python 3.9 or later is recommended. The script depends on:

- `numpy`
- `scipy`
- `matplotlib`

## Usage

Create a virtual environment, install dependencies, and run the script:

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python generate_figures.py
```

The output files are written into the same directory as the script.

## License

This code is made freely available under the MIT License.
