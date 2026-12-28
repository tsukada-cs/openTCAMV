# openTCAMV: sample data & code
This document explains how to use the provided scripts using a sample dataset. To follow the instructions in this document, please change the current directory to the sample directory:
```bash
$ cd openTCAMV/sample
```

Thi document follows the [Tsukada et al. (2024)](https://doi.org/10.1029/2023JD040585) method to conduct cloud tracking for the sample data of Typhoon Lan (2017). Almost settings are the same as the original paper.

> **v2.0.0 note**: the numbers and figure below were regenerated with openTCAMV v2.0.0 (pyVTTrac v2), using the same `--xint=1 --yint=1 --Vs=10` density as v1's `sample.sh` and the paper. Two things changed the result versus v1: pyVTTrac's cross-correlation scoring was numerically stabilized (v1 could over-estimate scores for high-offset variables like `B03`, occasionally accepting tracks that shouldn't have passed), and `--Vd` — the forward/backward velocity-difference screen — was fixed from a dimensionally-broken comparison that effectively never rejected anything (see the top-level `CHANGELOG.md`). On this sample at this density (`--revrot=0.0000`), 8.8% of the 91x91x48 (x, y, it) grid points end up valid (`--Vd=20`, matching v1's value — `--Vd=30` gives the same 8.8%, confirming `--Vd` isn't the limiting factor at this density; most rejections are low-contrast/no-clear-peak points in cloud-free or low-texture regions, which a dense 1 km grid inevitably includes a lot of). We don't have a same-density v1 run to compare against directly (v1 can no longer be executed — its Julia backend is gone — and the only v1 output on hand when this note was written happened to use a coarser, non-representative `--xint=5 --yint=5 --Vs=40` test grid, at which coverage dropped from 76% to 29-35% depending on `--Vd`); the figure below is the right visual check instead — a coherent cyclonic circulation around the eye, consistent with Tsukada et al. (2024)'s Figure 12.

> **pyVTTrac 3 note**: `--Sth0` was 0.7 in the paper, where the score was the height of a peak fitted to the correlations. Since pyVTTrac 3, it is the correlation itself, which is a little lower. `--Sth0=0.68` gives about as many vectors as 0.7 did (8.9% of the grid points for `--revrot=0.0000`, against 8.8%). The figure below was made with pyVTTrac 2 and `--Sth0=0.7`.

## Data
[![Data](https://img.shields.io/badge/Data-2017__Lan__aeqd__sample.nc-darkgreen.svg?logo=github)](https://github.com/tsukada-cs/openTCAMV/releases)  
The sample data is available on the "Release" page of the openTCAMV GitHub repository. Please download the sample data from the following link:

> https://github.com/tsukada-cs/openTCAMV/releases/download/1.0.0/2017_Lan_aeqd_sample.nc

or

```bash
$ wget https://github.com/tsukada-cs/openTCAMV/releases/download/1.0.0/2017_Lan_aeqd_sample.nc
```
Please make sure that the sample date is located at `openTCAMV/sample/2017_Lan_aeqd_sample.nc`. 

This dataset contains satellite imagery of Typhoon Lan (2017) over a 2-hour period starting from 2017-10-21 01:59:48 UTC, at approximately (131.6°E, 21.8°N). For details of this storm, see [Figure 12 of Tsukada et al. (2024)](https://agupubs.onlinelibrary.wiley.com/cms/asset/4b9fb874-75a8-4fc3-9094-685dd073e121/jgrd59466-fig-0012-m.jpg).


The `ncdump -h` command shows the following file structure:
```bash
$ ncdump -h 2017_Lan_aeqd_sample.nc
# ==> netcdf \2017_Lan_aeqd_sample {
# dimensions:
#         t = 50 ;
#         y = 601 ;
#         x = 601 ;
# variables:
#         double clon(t) ;
#                 clon:_FillValue = NaN ;
#                 clon:long_name = "central longitude" ;
#                 clon:units = "degrees_east" ;
#         double clat(t) ;
#                 clat:_FillValue = NaN ;
#                 clat:long_name = "central latitude" ;
#                 clat:units = "degrees_north" ;
#         float B03(t, y, x) ;
#                 B03:_FillValue = NaNf ;
#                 B03:long_name = "toa_bidirectional_reflectance" ;
#                 B03:units = "%" ;
#         float B13(t, y, x) ;
#                 B13:_FillValue = NaNf ;
#                 B13:long_name = "toa_brightness_temperature" ;
#                 B13:units = "K" ;
#         float B14(t, y, x) ;
#                 B14:_FillValue = NaNf ;
#                 B14:long_name = "toa_brightness_temperature" ;
#                 B14:units = "K" ;
#         float cth(t, y, x) ;
#                 cth:_FillValue = NaNf ;
#                 cth:long_name = "cloud top height" ;
#                 cth:units = "km" ;
#         int64 t(t) ;
#                 t:units = "seconds since 2017-10-20T22:32:19" ;
#                 t:calendar = "proleptic_gregorian" ;
#         double x(x) ;
#                 x:_FillValue = NaN ;
#                 x:long_name = "x from TC center" ;
#                 x:units = "km" ;
#         double y(y) ;
#                 y:_FillValue = NaN ;
#                 y:long_name = "y from TC center" ;
#                 y:units = "km" ;
# 
# // global attributes:
#                 :season = 2017LL ;
#                 :name = "Lan" ;
# }
```

## 1: Conduct cloud tracking
The cloud tracking script is located at `openTCAMV/scripts/10_conduct_tracking.py`. This script perform cloud tracking for a NetCDF data like the provided sample data.

### 1-1: Tracking without rotation
Following is an example of how to use this script to conduct cloud tracking for the sample data.
```bash
# 1-1 Conduct tracking without rotation
$ revrot=0.0000
$ python ../scripts/10_conduct_tracking.py 2017_Lan_aeqd_sample.nc --revrot $revrot --varname=B03 --ns=7 --ntrac=1 --Sth0=0.68 \
    -o=2017_Lan_ns7_nt1_rot${revrot}.nc --ygran=-45:45 --xgran=-45:45 --traj_int=1 --Vs=10 \
    --record_initpos cth B03 B13 B14 --out_cthmax --Vc=20 --Vd=20 --Td=60 --Vth=5
```
In this example, cloud tracking is conducted for `--varname="B03"` variable with the reverse rotation speed of `--revrot=0.0000` rad/s (i.e., no rotation). The template size is set to `--ns=7` px, and the tracking is conducted for `--ntrac=1` time step for both backward and forward time direction. The tracking result with cross correlation lower than `--Sth0=0.7` is rejected. The output file is named `-o=2017_Lan_ns7_nt1_rot0.0000.nc`. For other options, see the help message of the script by running `python ../scripts/10_conduct_tracking.py -h`.


### 1-2: Multiprocessing
`10_` now shares the input read, per-time-step window slicing, and (since v2.0.0) every `--revrot` value across a single process, so this sample (6 Omega values, 91x91, 48 time steps) finishes in well under a minute on one process -- splitting by time index is no longer necessary for speed at this size. It's still useful for very large domains/time series that don't fit in memory in one process, or for distributing work across a cluster; `11_concat_flows_along_time.py` (step 1-2, continued, below) exists for exactly that case. The following example shows how to conduct cloud tracking for the sample data using multiple processes anyway, for illustration. In this example, the time indices are divided into five groups, and each group is processed by a separate process. The maximum number of processes is set to 5. The script waits until all processes are finished before proceeding to the next step.
```bash
# 1-2. Conduct tracking with multiprocessing
$ revrot=0.0000
$ ntime=50 # number of time indices of the input data
$ it_width=10 # width of time indices for each process
$ max_process=5 # maximum number of processes
$ for it1 in $(seq 0 $it_width $((ntime-1))); do
    it2=$((it1+it_width-1))

    it1_4digits=$(printf "%04d" $it1)  # Format it1 to 4 digits
    it2_4digits=$(printf "%04d" $it2)  # Format it2 to 4 digits

    python ../scripts/10_conduct_tracking.py 2017_Lan_aeqd_sample.nc --revrot $revrot --itran=$it1:$it2 --ns=7 --ntrac=1 --Sth0=0.68 \
        -o=2017_Lan_ns7_nt1_rot${revrot}_it${it1_4digits}-${it2_4digits}.nc --varname=B03 --ygran=-45:45 --xgran=-45:45 --traj_int=1 --Vs=10 \
        --record_initpos cth B03 B13 B14 --out_cthmax --Vc=20 --Vd=20 --Td=60 --Vth=5 --workers 1 &
    if [ $(jobs | wc -l) -ge $max_process ]; then
        wait
    fi
  done; wait
```
The above multiprocessing will make the output files separated by the time indices. To merge the output files, you can use the following command:
```bash
# 1-2 (continued). Concatenate the output files
$ python 11_concat_flows_along_time.py -g '../sample/2017_Lan_ns7_nt1_rot0.0000_it*.nc' --exclude_texts concat -o ../sample/2017_Lan_ns7_nt1_concat.nc
```
For details of the script, see the help message by running `python ../scripts/11_concat_flows_along_time.py -h`.

### 1-3: Conduct cloud tracking considering rotation
The method of [Tsukada et al. (2024)](https://doi.org/10.1029/2023JD040585) uses a reverse rotation speed to correct the rotation of the satellite imagery. `--revrot` accepts multiple values at once; they're looped over inside a single process (sharing the input-file read and per-time-step window slicing across all of them), rather than one process per value as in earlier versions. The following example conducts cloud tracking with reverse rotation speeds of `0.0000, 0.0005, 0.0010, 0.0015, 0.0020, 0.0025` rad/s. The default output is a single file holding every value along an `omega` dimension; pass `--split_omega` (and give `-o` an `<omega>` placeholder) for the old one-file-per-value layout instead.

```bash
# 1-3. Conduct tracking, looping over rotation speed within a single process
$ python ../scripts/10_conduct_tracking.py 2017_Lan_aeqd_sample.nc \
    --revrot 0.0000 0.0005 0.0010 0.0015 0.0020 0.0025 --ns=7 --ntrac=1 --Sth0=0.68 \
    -o=2017_Lan_ns7_nt1_candidates.nc --varname=B03 --ygran=-45:45 --xgran=-45:45 --xint=1 --yint=1 --traj_int=1 --Vs=10 \
    --record_initpos cth B03 B13 B14 --out_cthmax --Vc=20 --Vd=20 --Td=60 --Vth=5
```
This uses the same `--xint`/`--yint`/`--Vs` density as step 1-1 and the paper (a 1 km seed grid; a coarser grid like `--xint=5 --yint=5` looks like far less coverage in the final plot, which is a resolution artifact, not a tracking-quality difference). To combine this with the `--itran`-based multiprocessing from step 1-2 (running several time-index chunks as separate OS processes), pass `--workers 1` (or set `OMP_NUM_THREADS=1`) to each process so they don't oversubscribe CPU cores against each other.

## 2: Finalize the tracking result
The finalization script is located at `openTCAMV/scripts/20_finalize_tracking.py`. This script finalizes the tracking result by removing the tracking using the updating/rejecting procedure of the [Tsukada et al. (2024)](https://doi.org/10.1029/2023JD040585).
```bash
# 2-1. Finalize tracking
$ python ../scripts/20_finalize_tracking.py 2017_Lan_ns7_nt1_candidates.nc --ns=7 \
    --exclude stf stb score_ary psr -o 2017_Lan_ns7_nt1_ref.nc
```
In this example, the script finalizes the tracking results of the sample data across every reverse rotation speed step 1-3 tracked (`0.0000, 0.0005, 0.0010, 0.0015, 0.0020, 0.0025` rad/s), read directly from `2017_Lan_ns7_nt1_candidates.nc`'s `omega` dimension -- `--omega` isn't needed here (it's only required for the legacy one-file-per-`(ns, omega)` input layout, e.g. after `--split_omega`). The output file is named `2017_Lan_ns7_nt1_ref.nc`. For other options, see the help message of the script by running `python ../scripts/20_finalize_tracking.py -h`.

To make a better estimation on the striations speed, the result obtained in the previous step is used as a reference flow to find the *striation grids*. The following example shows how to finalize the tracking result using the reference flow with the striations treatment.
```bash
# 2-2. Finalize tracking with reference flows
python ../scripts/20_finalize_tracking.py 2017_Lan_ns7_nt1_candidates.nc --ns=7 \
    --ref_flows=2017_Lan_ns7_nt1_ref.nc --tau_stri=24 --v_stri=20 --cth_stri=6 --omega_stri=0.0015 \
    --exclude stf stb score_ary psr -o=2017_Lan_ns7_nt1.nc
```
In this example, the script finalizes the tracking results of the sample data across the same reverse rotation speeds using the reference flow `2017_Lan_ns7_nt1_ref.nc`. The output file is named `2017_Lan_ns7_nt1.nc`. For other options, see the help message of the script by running `python ../scripts/20_finalize_tracking.py -h`.

## 3: Plot the tracking result
Finally, you can plot the tracking result using the script located at `openTCAMV/scripts/30_plot_velocity2d.py`. The following example shows how to plot the 2D velocity field of the sample data.
```bash
$ python ../scripts/30_plot_velocity2d.py ../sample/2017_Lan_ns7_nt1.nc --it=24
```
In this example, the script plots the 2D velocity field of the sample data at the time index `--it=24`. For other options, see the help message of the script by running `python ../scripts/30_plot_velocity2d.py -h`.

From these steps, you can obtain the 2D velocity field of the sample data as shown below:
![](./AMVs_it24.png)
*Wind distribution in the eye of Typhoon Lan (2017) at 2017-10-21 03:02:19 UTC. Wind vectors are represented by arrows, with color indicating wind speed (m/s). These vectors are overlaid on the visible image. Additionally, black contours depict cloud top height, spaced at 2 km intervals starting from 2 km.*

## 4: Animate the tracked parcels
`openTCAMV/scripts/31_animate_trajectories.py` shows how each AMV came about: every template moves along its trajectory over the images it was tracked in, leaving a trail that thins with age. A cycle shows the AMVs centered on one image (3 images with `--ntrac=1`), then one image alone, then the next cycle, so every image appears once.
```bash
$ python ../scripts/31_animate_trajectories.py 2017_Lan_ns7_nt1.nc --log --contrast 0.5 --zoom 0 0 15 --titles "Inner core" "Eye" --rings 10 20
```
The image file is found through the `ifn` attribute that `10_conduct_tracking.py` recorded (`2017_Lan_aeqd_sample.nc`); pass `--image` if it has moved. `--log --contrast 0.5` shows the log reflectance with half of its 8 km local mean removed, which brings out the cloud texture the templates follow, and `--zoom 0 0 15` adds a 30 km x 30 km panel on the eye. The movie is written to `./outputs/2017_Lan_ns7_nt1_trajectories.mp4` (this needs ffmpeg; `-o 2017_Lan_ns7_nt1_trajectories.gif` writes a GIF instead). Add `--corotate 0.0015` to draw each cycle in a frame rotating with the eye at 1.5e-3 rad/s, or `--color speed` to color the parcels by their speed. For other options, see the help message of the script by running `python ../scripts/31_animate_trajectories.py -h`; to use the animation function in your own code without installing openTCAMV, see "Using `trajectory_movie.py` in your own code" in the top-level README.

The first two cycles of the movie (as a GIF, at reduced resolution):
![](./trajectories.gif)
*Tracked parcels of the AMVs of Typhoon Lan (2017), 2017-10-21 01:59:48-02:17:13 UTC (8 images): (a) the tracking domain, (b) the eye. Dots: template positions in the image shown; trails: their earlier positions along the trajectory, thinning with age. The red box in (a) is the area of (b); dashed circles are 10 and 20 km from the center.*

## References
* Horinouchi, T., Tsujino, S., Hayashi, M., Shimada, U., Yanase, W., Wada, A., & Yamada, H. (2023). Stationary and Transient Asymmetric Features in Tropical Cyclone Eye with Wavenumber-1 Instability: Case Study for Typhoon Haishen (2020) with Atmospheric Motion Vectors from 30-Second Imaging. Monthly Weather Review, 151(1), 253–273. https://doi.org/10.1175/MWR-D-22-0179.1
* Tsukada, T., Horinouchi, T., & Tsujino, S. (2024). Wind distribution in the eye of tropical cyclone revealed by a novel atmospheric motion vector derivation. Journal of Geophysical Research: Atmospheres, 129, e2023JD040585. https://doi.org/10.1029/2023JD040585
