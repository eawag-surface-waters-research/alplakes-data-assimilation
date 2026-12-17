# Open problems

*Last updated: December 2026.*

!!! abstract "In short"
    The observation side is in good shape; the open problems are on the model side. The main one is that the ensemble is too narrow, especially at depth. Most of the other problems below follow from it.

## 1. The ensemble is too narrow { #narrow-ensemble }

This is the biggest limitation of the current setup. Spread is generated only at the surface, through three forcing variables, and reaches depth only by mixing. With so little spread at depth, σ fills almost the entire uncertainty budget in every calibration ([Results](results.md#honest)).

**What we know.** Adding noise to one more weather variable is not enough ([Geneva CTD](experiments.md#geneva-ctd)). Perturbing the model parameters adds spread in the right place, but only at amplitudes that cannot be justified ([Parameter perturbation](experiments.md#param-perturbation)).

**First answer: a learned model error.** A process noise q on the temperature profile, learned online together with the observation error R, makes the spread follow the error much better on Upper Lugano and Ägeri, with a slightly lower RMSE on both ([Learned R and q](experiments.md#uncertainty-band), [Ägeri check](experiments.md#online-aegeri)).

**Suggested next steps.** A first version is available as an option (`online_errors`, native EnKF only, off by default). Develop it further, or define another uncertainty budget that can be learned on the go, with a split between q and R that we can justify. Then test it on the other lakes. Parameter spread at lower assimilation frequency remains an option. The main challenge with any of them: more spread lets the corrections grow, with the downsides that brings, such as shocks to the stratification ([Summer thermocline](#thermocline), [lake dynamics](experiments.md#3d-dynamics)).

### Forecast uncertainty { #forecast-bands }

Today's forecasts show only the weather uncertainty, from the weather ensembles. The uncertainty of the model and its parameters is missing, so the band is too narrow. The learned model error makes the band more honest and is a step in the right direction, but this has only been tested for the first 24 hours of forecast and has limitations.

**Suggested next steps.** Run 7-day reforecasts, if possible with real MeteoSwiss ensemble forecasts (to be stored first), and check that the band holds up to day 7. Develop further how the uncertainty is partitioned between the weather, the model (q) and possibly the parameters. In a forecast, the weather ensemble replaces our perturbations, and its spread is possibly bigger: compare the two, and adapt q if the band becomes too wide.

## 2. The forcing ensemble is not centred { #uncentred-forcing }

The noise on the wind components U and V has zero mean, but it still increases the wind *speed* on average, because noise in any direction makes the wind vector longer. In the later CTD runs the mean wind speed of the ensemble was clearly above the control's ([Centred forcing perturbations](experiments.md#centred-forcing)), and the operational setup (`simplified_final`) uses the same noise. The extra wind adds extra mixing.

**What we know.** An option (`center_perturbations`, off by default) rescales the members so that their mean wind speed and solar radiation match the control. With daily observations the results are very similar (tested on Ägeri and Greifensee), because the analysis corrects the extra mixing every day. Centring is the better choice when there are bigger gaps between observations, because the extra mixing then builds up.

**Suggested next steps.** Run the other five lakes with centred forcing and compare the results. If they hold, make centring the operational default.

## 3. Model limits: thermocline and deep mixing { #model-limits }

Two processes stay difficult even with assimilation, possibly because of limits in the model itself.

### Summer thermocline { #thermocline }

Most places where the analysis is worse than the free run sit at the summer thermocline ([Results](results.md#time-depth)). The error might be structural: the model misplaces the thermocline, and the ensemble rarely contains the right profile.

The learned model error might help, or parameter spread at a lower assimilation frequency ([Parameter perturbation](experiments.md#param-perturbation)). On Ägeri the learned model error lowers the error there, and the analysis becomes better than the free run ([Ägeri check](experiments.md#online-aegeri)). The price is larger corrections in a single update.

**Suggested next steps.** Test these two options further, and look for alternatives that assimilate the thermocline even better. Check whether large corrections are physical or cause shocks in the model, and cap them if needed.

### Deep mixing { #deep-mixing }

Assimilating long-term CTD casts corrects the deep temperatures but does not improve deep mixing ([Lake Lugano](experiments.md#deep-mixing), [Geneva](experiments.md#geneva-ctd)).

**Suggested next steps.** Further research is needed. It might be a model limitation that data assimilation cannot solve.

## 4. The observations are not always used at their best { #over-cautious }

With the seasonal σ the filter is over-cautious (NIS below 1) and trusts deep observations too little. Calibrating σ fixes the NIS, but does not make the analysis more accurate ([Experiments](experiments.md#sigma)).

Learning the errors online helps here too, if the uncertainty is split into q and R: the ensemble carries more of it, and σ no longer has to fill the whole budget. The filter is then closer to consistent on Upper Lugano, but still somewhat cautious on Ägeri ([Learned R and q](experiments.md#uncertainty-band)).

**Suggested next steps.** Work in progress, as part of learning the errors online ([problem 1](#narrow-ensemble)). In the experiments, check that the NIS stays close to 1, that the uncertainty is split fairly between model and observations (a good NIS alone does not show that), and that the corrections do not get too large.

## 5. Lakes with surface data only { #surface-only }

Several lakes have only a surface station. Assimilating it corrects the surface but damages the layers below, scored against CTD ([Surface-only](experiments.md#surface-only)). Nothing we tried fixed it, including localizing the corrections near the surface.

**Suggested next steps.** This might be a clear limit of 1D models, but more tests are needed to confirm it. Test a setup with only 1 m and 15 m, to see whether one deeper sensor would be enough for Lower Lugano. Surface-only assimilation looks more promising in 3D ([3D Lugano](experiments.md#3d-lugano)).

## 6. Robustness: ensemble size and evaluation period { #ensemble-size }

Twenty members is what the operational chain can afford, not a statistically defended choice. Every result is scored on 2025, the only year with profile observations on all seven lakes, and the fitting-year check covers only three lakes ([Fitting year](experiments.md#fitting-year)).

**Suggested next steps.** Score each new year as it becomes available, with the σ fitted on the previous ones. The learned R and q need no fitted σ; only the depth correlation of q comes from one year, and pooling more years would make it more robust.

## 7. Learning parameters and model behaviour { #parameters }

Estimating parameters with the filter does not converge: the parameters follow the seasons and absorb the model's seasonal bias ([Joint estimation](experiments.md#joint)).

**Suggested next steps.** Try slower updates, and compare the estimates with a traditional calibration. Use them to learn which model weaknesses the parameters are trying to offset.

## 8. 3D: deep water and horizontal corrections { #3d }

The module also works with a 3D model, with clear gains at the surface and at the thermocline ([3D results](experiments.md#3d)). Open questions:

- **How should we treat deep measurements?** Filtering them shows promising results, but the effect on the lake dynamics is not clear yet.
- **How much do we disturb the internal dynamics,** and how much is acceptable compared with the internal waves the lake already has?
- **How do we increase the spread and correct the deep water?** Only the wind is perturbed, so the members hardly differ at depth and the filter barely acts.
- **How far should one sensor correct, sideways and vertically?** Localization has not been tuned. Without it, part of the correction is noise.
- **Can satellite images help?** Assimilating them works technically, but usable images are too rare for a lasting effect ([Lugano](experiments.md#3d-lugano)).

**Suggested next steps.**

- **Dynamics:** more idealized experiments in Murten, checking for example the tilt of the thermocline.
- **Gentler corrections:** spread each one over several hours, so the model does not have to adjust all at once.
- **More spread:** noise on more forcing variables, or random noise on the state at depth.
- **Localization:** test more horizontal and vertical setups.
- **Satellite:** assimilate surface temperature as soon as more frequent, high-quality images are available.

The most promising setup could be satellite images at the surface combined with filtered profiles below ([3D results](experiments.md#3d)), but more testing is needed.

## Practical next steps { #practical }

A quick list to pick up:

- **From beta to standard:** run a trial period with checks, then remove the beta label.
- **Learn the errors on the go (1D):** continue testing and developing the [learned R and q](experiments.md#uncertainty-band) idea: find a satisfactory way to define and justify the model error from the recent gaps between model and observations, before assimilation.
- **Better forecast bands (1D, [problem 1](#forecast-bands)):** store the MeteoSwiss ensemble forecasts, then repeat the 7-day forecast tests with them instead of observed weather. Add the learned model error, possibly the parameter error, and check the bands.
- **Decision support:** pick one or two concrete uses with the Canton of Ticino.
- **Model development:** use the daily corrections to find where and when the model is wrong, and improve it there (e.g. a better oxygen loss near the lake bed).
- **Continuing 3D experiments, from research to operational setup:** more spread at depth, gentler corrections that don't disturb the internal dynamics. Once a setup is found, run it automatically every day.
- **Satellite data in 3D:** regular images, assimilated together with filtered buoy profiles.
