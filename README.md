# Bench testing and part inspection tools

Python tools for the questions that come up when testing a small medical device part. Is the model printable? Did the print match the design? Can the measurement be trusted? Do the test results support the claim?

I founded a company developing an alignment guide for hip replacement implants, which has a pending patent application. That work was mostly CAD, printing and bench testing. This toolkit covers the general engineering behind that kind of testing. **It contains no device geometry, test data or specifications.** The demo part is a plain L bracket, and all measurements are made up.

![Demo output, made-up data](results/demo.png)

## What it does

| Module | Question | Method |
|---|---|---|
| `parts.py` | Is this mesh fit to print? | Closed surface, body count, size, volume, wall thickness by ray casting |
| `parts.py` | Does the printed part match the design? | Line up a scan with the model (ICP), then signed surface distance |
| `alignment.py` | How far off parallel are two seated parts? | Least squares planes through points probed on each rim |
| `gauge.py` | Can the measurement tell parts apart? | Crossed gauge repeatability and reproducibility study (ANOVA) |
| `loadtest.py` | How stiff is it, and when does it yield? | Steepest straight section, offset yield, slack removed |
| `acceptance.py` | How many parts do I test, and what can I claim? | Zero failure sample size, tolerance intervals, tolerance stack-up |

## Three things the demo shows

**Twelve parts can all pass while the requirement is not met.** In the right panel every part yields above 800 N. With 12 parts and this much spread, the data only support saying that 95% of parts yield above 785 N, with 95% confidence. Testing asks about parts not yet made.

**A perfect assembly never measures zero tilt.** Tilt cannot be negative, so probe noise always adds some. With 12 points on a 20 mm radius rim and 0.02 mm of probe noise, two exactly parallel rims read 0.04 degrees on average. `tilt_noise_floor()` gives that number before testing starts, so a small reading is not mistaken for a real tilt.

**Lining up a scan can hide a defect.** The scanned bracket has an upright that leans 0.6 mm at the top. The best fit rotates the whole part to share the error, so the scan shows about 0.4 mm there and a false error on the flat base. When one surface matters, align to that surface.

## How it was checked

23 tests. The ones that matter compare with something outside this code:

* The gauge study reproduces the [published Minitab example](https://support.minitab.com/minitab/help-and-how-to/quality-and-process-improvement/measurement-system-analysis/how-to/gage-study/crossed-gage-r-r-study/before-you-start/example) to five decimals.
* Tolerance factors match the [NIST handbook](https://itl.nist.gov/div898/handbook/prc/section2/prc263.htm).
* In 3,000 simulated studies, the 95% tolerance claim held about 95% of the time.
* Planted tilts, bumps, wall thicknesses and yield points are recovered. The tilt noise formula matches simulation.

## Run it

```bash
pip install -e ".[test]"
pytest -q
python scripts/run_demo.py    # writes results/
```

## Limits

* This is a portfolio project. It is not validated software for a regulated quality system, and it was not used to produce any device's test records.
* Tolerance intervals assume roughly normal measurements. The code reports a normality test, but a small sample cannot rule out a problem.
* Mesh checks work on STL style surfaces, not on CAD features or drawing tolerances.
* ICP needs a scan that starts close to the right position.

## How this was built

Written with an AI coding assistant (Claude) in December 2026 as a general version of testing questions I had worked on. The outside checks above are there so the code does not have to be taken on trust.

MIT License.
