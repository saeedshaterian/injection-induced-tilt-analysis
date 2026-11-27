
# Hydro-mechanical Response and Injection-Induced Tilt Analysis at Äspö Hard Rock Laboratory

Independent research project by Saeed Shaterian Bidgoli.

## Abstract

This project investigates injection-induced deformation
during the HF1 hydraulic fracturing experiment at the
Äspö Hard Rock Laboratory in Sweden.

The research integrates geophysical time-series analysis,
hydraulic measurements, measurement quality assessment,
injection-cycle identification, empirical response modelling,
and post-injection pressure–tilt relaxation analysis.

The workflow comprises 31 research scripts, with
33 numerical result tables and 46 generated figures
in the local research archive.

The analysis emphasizes data provenance, measurement
quality, temporal alignment, model robustness, and
transparent reporting of scientific limitations.

## Research Objectives

- Characterize injection-induced tilt responses.
- Integrate hydraulic and geophysical time series.
- Identify injection cycles using flow thresholds.
- Evaluate temporal overlap and hydraulic data quality.
- Quantify relationships between injection volume,
  peak pressure, and tilt response.
- Compare empirical models using leave-one-cycle-out
  cross-validation.
- Investigate short-term post-injection relaxation.
- Assess model sensitivity and coefficient stability.

## Dataset

The research uses measurements from the HF1 experiment
conducted on 3 June 2015 at Äspö Hard Rock Laboratory.

| Data source | Sampling rate | Samples per trace |
|---|---:|---:|
| Station A89 | 1 Hz | 85,985 |
| Station A8B | 1 Hz | 85,985 |
| Injection pressure | 5 Hz | 106,540 |
| Injection flow | 5 Hz | 106,540 |

Each geophysical station contains three recorded
components: R, T, and Z.

A total of 728,990 samples were inspected across
the eight traces in four MiniSEED files.

This count describes inspected signal samples, not
independent statistical observations.

The cycle-response analysis focuses on the horizontal
R and T components.

The two stations have different recording start times.
Temporal alignment must therefore use timestamps rather
than sample indices.

## Methodology

### 1. Data inspection and quality assessment

- MiniSEED metadata inspection
- Sampling-rate verification
- UTC-based temporal alignment
- Hydraulic data inspection
- Sustained-zero interval investigation
- Injection-window quality assessment
- Signal detrending and outlier screening

### 2. Injection-cycle detection

Flow-based cycle detection uses separate activation
and deactivation thresholds:

- Flow ON: 0.5 L/min
- Flow OFF: 0.2 L/min

Nine candidate cycles were identified from 44,695
retained hydraulic samples.

### 3. Cycle-level tilt analysis

The workflow evaluates 36 channel-cycle combinations
across nine candidate cycles and four horizontal
station-component combinations.

| Quality classification | Count |
|---|---:|
| PASS | 28 |
| PRE_OVERLAP | 4 |
| POST_OVERLAP | 4 |

Five cycles were selected for the empirical response
model: C02, C06, C07, C08, and C09.

### 4. Empirical response modelling

Three regression formulations were compared:

- Injection volume only
- Peak pressure only
- Injection volume and peak pressure

Model evaluation uses leave-one-cycle-out (LOCO)
cross-validation.

Each fold holds out one cycle and trains the model
using the remaining four cycles.

## Key Results

### Model comparison

| Model | Training RMSE (nrad) | LOCO RMSE (nrad) | LOCO MAE (nrad) |
|---|---:|---:|---:|
| Volume + Pressure | 1.321872 | 2.510622 | 2.378008 |
| Volume | 2.706976 | 6.039260 | 5.389336 |
| Pressure | 28.418518 | 62.819455 | 49.094917 |

The combined model reduced LOCO RMSE by approximately
58.43% relative to the volume-only model.

The fitted empirical relationship is:

    Tilt = -35.586454
           + 13.540945 * Volume
           + 2.424533 * PeakPressure

where:

- Tilt: A89-R end-of-injection shift, nrad
- Volume: injection volume, L
- PeakPressure: maximum injection pressure, MPa

This equation is an empirical regression, not a
constitutive hydro-mechanical law.

### Out-of-fold predictions

| Cycle | Observed (nrad) | Predicted (nrad) |
|---|---:|---:|
| C02 | 6.428558 | 7.543275 |
| C06 | 47.537246 | 44.561825 |
| C07 | 56.312673 | 59.573801 |
| C08 | 54.693392 | 52.916548 |
| C09 | 114.923826 | 112.161899 |

### Model robustness

The sensitivity analysis investigates:

- Regression with and without an intercept
- Exclusion of individual influential cycles
- Fold-specific coefficient stability
- Design-matrix rank and condition number

Across LOCO folds, the volume coefficient ranged
from 13.049624 to 13.859595 nrad/L.

The pressure coefficient ranged from 1.890064
to 3.396096 nrad/MPa.

However, the pressure coefficient changed sign
when the intercept was constrained to zero.

This indicates sensitivity to model specification
and limits physical interpretation of the coefficients.

### Short-term post-injection response

Pressure–tilt relaxation was investigated at
10, 60, and 180 seconds after injection.

Recovery metrics were evaluated through 300 seconds.

| Cycle | Recovery at 300 s (%) |
|---|---:|
| C02 | -58.809627 |
| C06 | 14.128410 |
| C07 | 0.969073 |
| C08 | 18.853400 |
| C09 | 15.865715 |

Negative recovery indicates an increase in the
measured response relative to the reference value.

All five 600-second evaluations were classified
as TRUNCATED.

The results therefore characterize short-term
post-injection behaviour rather than established
long-term recovery.

## Software Environment

Validated environment:

- Python 3.12
- NumPy 2.5.5
- pandas 3.1.1
- SciPy 1.18.1
- Matplotlib 3.11.2
- ObsPy 1.5.2

Install dependencies:

```bash
python -m pip install -r requirements.txt
```

## Dataset Configuration

Raw research datasets are not included in this repository.

The centralized `project_paths.py` module supports:

1. Environment-variable configuration
2. Project-relative dataset directories
3. A local Desktop-directory fallback

Environment variables:

- `ASPO_TILT_DATA`
- `ASPO_HYDRAULIC_DATA`

Expected local directory structure:

```text
data/
├── DATA-TILT/
│   └── 2021-007_Niemz-et-al_Data/
│       └── 2021-007_Niemz-et-al_Data/
│           ├── tilt/
│           └── injection_parameters/
└── ASPO-COMPREHENSIVE/
    └── hydraulic_data/
        └── hf/
            └── HF1_hydraulics_0.csv
```

Validate the dataset paths:

```bash
python project_paths.py
python inspect_dataset.py
python inspect_mseed.py
```

## Reproducibility Status

All 31 research scripts passed Python syntax validation
following dataset-path standardization.

The software environment passed dependency and
library-import checks.

Six principal research scripts were successfully rerun:

```bash
python analyze_hf1_all_injection_cycles.py
python analyze_hf1_cycle_tilt_metrics.py
python compare_hf1_response_models.py
python validate_hf1_model_robustness.py
python analyze_hf1_pressure_tilt_relaxation.py
python analyze_hf1_long_term_recovery.py
```

The reported principal model metrics matched the
previous reference results to six decimal places.

These reruns were conducted in the existing research
workspace with intermediate outputs available.

A complete clean-room reproduction of the entire
research workflow has not yet been established.

## Scientific Limitations

- Only five selected cycles were used for regression.
- All selected cycles originate from one experiment.
- LOCO is internal validation, not external validation.
- Model selection and evaluation use the same limited
  collection of cycles.
- The combined model estimates three parameters from
  four training observations in each LOCO fold.
- Temporal samples are not independent observations.
- Pressure coefficients are sensitive to model
  specification.
- Regression associations do not establish causality.
- The cause of sustained-zero hydraulic intervals
  requires further investigation.
- Recovery beyond 300 seconds is not established.
- Independent validation using additional experiments
  is required.

## Data Sources

Original research datasets:

- Tilt and injection-parameter dataset:
  https://doi.org/10.5880/GFZ.2.1.2021.007

- Comprehensive experimental dataset:
  https://doi.org/10.5880/GFZ.2.6.2023.004

Related scientific publication:

- https://doi.org/10.1029/2021JB023057

The original datasets and publications belong to
their respective authors and rights holders.

Users should obtain the datasets directly from their
original repositories and comply with the applicable
licence and attribution requirements.

## Research Applications

- Experimental rock mechanics
- Geomechanics and reservoir engineering
- Hydraulic stimulation monitoring
- Geothermal reservoir characterization
- Geophysical time-series analysis
- Underground infrastructure monitoring
- Scientific measurement quality assurance
- Reproducible engineering data analysis

## Author

Saeed Shaterian Bidgoli

MSc Petroleum Engineering

GitHub:
https://github.com/saeedshaterian

## Project Status

Independent exploratory research.

Version: 0.1.0 (planned initial release)

This project is not a peer-reviewed publication
or an independently validated predictive system.
