# Practice of moment tensor inversion

Practice for the lecture "Source Mechanism" (IISEE training course), Yuji Yagi, University of Tsukuba

You do everything in Jupyter notebooks. The program always gives an answer. The answer depends on five conditions, and **you** decide them:

1. frequency band
2. velocity structure
3. sampling interval
4. velocity or displacement waveforms
5. errors of the data

If a condition is not decided, the notebook stops and shows a message.

## 1. Preparation

You need Python with **Jupyter** and **ObsPy** (they are already in the environment of the training course; NumPy, SciPy and Matplotlib come with ObsPy).

1. Unzip `MTpractice.zip`.
2. Start Jupyter in the folder `MTpractice` (`jupyter lab`), and open a notebook.
3. Run the first cell. If there is no error message, you are ready.

ObsPy reads the SAC files. The internet is needed only for Practice 3 (download of the records).

## 2. Notebooks

| Notebook | Earthquake | What you do |
|---|---|---|
| `1_conditions.ipynb` | Mw 5 class (synthetic records) | Decide the five conditions with the data, and test each of them |
| `2_problems.ipynb` | A: records with problems. B: a large earthquake | Find out why the same steps do not work |
| `3_real_earthquake.ipynb` | Ecuador 2022, then an earthquake that you choose | Decide the conditions again, search for the centroid, write a report |
| `4_potency.ipynb` | Large earthquakes near the trench | From a CMT solution to the potency and the uplift of the seafloor |

Practice 3 needs about 5 to 10 minutes of calculation. Run the cells from top to bottom. Write your answers in the cells "Your answer", and save the notebook.

## 3. The five decisions

| Condition | Look at | Rule of thumb |
|---|---|---|
| Frequency band | earthquake / noise; time error of the path; length of the fault (`point_source`) | Longest period: earthquake / noise > 3. Shortest period: the time error of the structure is smaller than 1/4 of the period, and the wavelength is longer than 5 x the length of the fault |
| Velocity structure | arrival times of P and S, published models | The difference must not grow with the distance |
| Sampling interval | waves before and after the re-sampling | 5 or more values in the shortest period. Records near the source need a filter: filter → resampling, and include the filter in the covariance matrix. If the values already show the wave (teleseismic body waves), do not add a filter, and compare the waveforms at a high sampling rate after the inversion |
| Velocity or displacement | spectrum of the noise before the earthquake | The integral makes the noise red (strong at long periods). The velocity is usually safer. The answers should be almost the same |
| Errors of the data | noise, time error and shape error of the waves, two numbers of the fit | Use `"noise+time+shape"`. Good: `distance` about 1 or less **and** `VR` 80% or more. If one of them is bad, check the records, the structure and the assumptions |

**Point source.** The inversion treats the source as a point source. This is good only if the station is far (distance > 2 L) **and** the wavelength is long (> 5 L), where L is the length of the fault. Both are necessary: a longer period does not help a station that is too near.

| Mw | L (about) | distance > 2 L | period (wavelength > 5 L, 3.5 km/s) |
|---|---|---|---|
| 5 | 4.5 km | 9 km | 6 s |
| 6 | 14 km | 28 km | 20 s |
| 7 | 45 km | 90 km | 64 s |
| 8 | 140 km | 285 km | 200 s |

L is calculated for a stress drop of 3 MPa and L = 2 x width. The real length can be 2 times different. A shallow strike-slip earthquake above Mw 7 is much longer, because the width of the fault stops at about 20 km: use `point_source(records, MW0, strike_slip=True)`, or write the length if you know it (`length=`). Example: Myanmar 2025, Mw 7.7, 475 km.

These are only starting points. Test your decisions: change one condition at a time and look at the result.

## 4. Files

| Folder | Content |
|---|---|
| `structures/` | `standard.txt`, `slow.txt`. Your own structure: `write_structure("mine", ...)` in Practice 1 |
| `data/` | synthetic records of Practice 1 and 2 (SAC, ground velocity in m/s), CMT solutions of Practice 4 |
| `events/` | made by Practice 3: the downloaded records are saved here |
| `lib/` | programs (Python). You can read and change them |

Structure file: thickness (km), Vp (km/s), Vs (km/s), density (g/cm3), Qp, Qs. The last line has the thickness 0 (half-space).

Your own SAC files: ground velocity in m/s, with the header values DELTA, B, O (origin time), STLA, STLO, KSTNM, KCMPNM (last letter Z, N or E). Put them in `events/(event ID)/sac`. The record must start 60 s or more before the earthquake (300 s is better), because we compare the earthquake with the noise.

## 5. Words

- white noise: every value is independent, and all periods have the same power. Red noise: long periods are stronger, and neighbouring values are not independent.
- covariance matrix C: the size of the errors, and how two errors move together. Least squares with C: m_hat = (A'C^-1 A)^-1 A'C^-1 d. The hat means: estimated from the data.
- `"white"`: C = sigma^2 I. Every value has an independent error of the same size, 45% of the record (RMS). This is ordinary least squares.
- `"noise+time+shape"`: C = C_noise + C_time + C_shape, the sum of three errors. All of them pass the same band-pass filter as the records.
- C_noise: the noise before the earthquake (measured).
- C_time: the calculated wave can be too early or too late. We move the observed wave by many small times (standard deviation sigma_t = 1.5% of the travel time, distance / 3.5 km/s) and calculate the covariance of the moved waves. The Rayleigh wave and the Love wave move separately.
- C_shape: the size and the form of the calculated wave are wrong, because the structure of the path and the local structure below the station (site effect) are not exact. The error is proportional to the envelope e(t) of the observed wave: C_shape = sigma_s^2 diag(e^2). Each component (up, north, east) has its own envelope.
- sigma_s = 0.32: agencies that move the calculated wave to the best time explain only about 80% of the records. The other 20% is the shape error: sigma_s = sqrt((1 - 0.80) / 2). For `"white"`: sigma = sqrt(1 - 0.80) = 0.45 x RMS.
- D = sqrt(r'C^-1 r): Mahalanobis distance of the residual r = observed - calculated. It is the size of the residual in units of the error. D_null: the same for the records themselves (no earthquake).
- `distance` = D / sqrt(N - P). About 1 or less: the residual is not larger than the errors that we assumed. Clearly larger than 1: there are other errors. N: number of independent values, P: number of unknowns.
- `VR` = 1 - D^2 / D_null^2 (variance reduction). 100%: the calculated waves explain everything. 0: nothing. With white errors it is the usual variance reduction. With the shape error, 80% or more is good, because we expect that about 20% is not explained.
- DC % = 100 (1 - 2 |eps|). 100: pure double couple. A large value does not prove that the solution is correct.
- centroid: if we assume a point source, the place and time of the point that explains the waveforms best. It is not the center of the earthquake.
- moment tensor: 1 = north, 2 = east, 3 = down, in N m.
- L: length of the fault. A point source is good for distance > 2 L and wavelength > 5 L (difference about 10% in our calculation).
- potency = moment / rigidity (m3), with the rigidity of the same structure at the centroid depth.

## 6. Limits

- Flat layers, a point source, and one structure for all stations. Do not use the programs for teleseismic distances.
- Green's functions: wavenumber integration method. The calculation is slow for a very shallow source and for short periods.
- The covariance matrix includes the noise, the time error and the shape error of each path. It does **not** include an error that is common to all stations (for example, a soft layer that is not in the structure). In our tests with 96 imaginary earthquakes (period 20 to 50 s) the reported error of the mechanism was 1.5 to 2.1 times too small (with white errors: 3 to 4 times).
- The sizes of the errors (sigma_t = 1.5%, sigma_s = 0.32) are our choices, not results. sigma_s comes from the variance reduction of 258 moment tensors of Northern California (median 80%, USGS catalog, 2022 to 2026). In our tests, sigma_t = 1.5 to 3% gave almost the same answers. Write the values in your report. You can change them: `Errors(sta, BAND, DT, ERROR, vr=0.80, sigma_t=0.015)`.
- If the calculated waves cannot explain the records (small `VR`), Mw becomes too small, because the errors are proportional to the observed waves. Do not use Mw of such a solution.
- The site effect is a part of the shape error. The program does not correct the amplification of each station.
- The time error: moving the observed wave to make the covariance matrix is the idea of Hallo and Gallovic (2016). Yagi (2026) uses a similar method for the errors of the P-wave picking. A general method for the errors of Green's functions is Yagi and Fukahata (2011). To move the Love wave and the Rayleigh wave separately, and to take the size of the shape error from a catalog, are our own choices for this practice.
- The volume change is fixed to zero (five components). A pure double couple is not forced, because this condition is not linear.
- The records of Practice 1 and 2 have only periods longer than 2 s. Practice 1 and 2A were made with a point source, Practice 2B with a rupture that moves on a fault.
- The uplift uses a uniform half-space (Okada, 1985, 1992) and one flat fault with uniform slip.

License: text, figures and synthetic records CC BY 4.0, programs MIT License. Yuji Yagi (University of Tsukuba)
