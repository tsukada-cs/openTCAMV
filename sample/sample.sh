# 1. Conduct tracking, looping over rotation speed within a single process.
# Default output is a single file holding all Omega candidates along an
# `omega` dimension.
python ../scripts/10_conduct_tracking.py 2017_Lan_aeqd_sample.nc \
    --revrot 0.0000 0.0005 0.0010 0.0015 0.0020 0.0025 --varname=B03 --ns=7 --ntrac=1 --Sth0=0.68 \
    -o='2017_Lan_ns7_nt1_candidates.nc' --ygran=-45:45 --xgran=-45:45 --traj_int=1 --Vs=10 \
    --record_initpos cth B03 B13 B14 --out_cthmax --Vc=20 --Vd=20 --Td=60 --Vth=5
## To run one Omega per process instead (e.g. for external parallelism),
## pass a single --revrot value per invocation and --workers 1 (or set
## OMP_NUM_THREADS=1) to avoid oversubscribing CPU cores across processes.
## For one file per Omega instead of the combined default, add
## --split_omega and give -o a `<omega>` placeholder.

# 2-1. Finalize tracking. --omega is not needed: read from the `omega`
# dimension in 2017_Lan_ns7_nt1_candidates.nc.
python ../scripts/20_finalize_tracking.py 2017_Lan_ns7_nt1_candidates.nc --ns=7 \
    --exclude stf stb score_ary psr -o 2017_Lan_ns7_nt1_ref.nc

# 2-2. Finalize tracking with reference flows
python ../scripts/20_finalize_tracking.py 2017_Lan_ns7_nt1_candidates.nc --ns=7 \
    --ref_flows=2017_Lan_ns7_nt1_ref.nc --tau_stri=24 --v_stri=20 --cth_stri=6 --omega_stri=0.0015 \
    --exclude stf stb score_ary psr -o=2017_Lan_ns7_nt1.nc

# 3. Plot AMVs at a specific time
python ../scripts/30_plot_velocity2d.py 2017_Lan_ns7_nt1.nc --it=24
## ==> see ./outputs/AMVs_it24.png

# 4. Animate the tracked parcels over the images (.mp4 needs ffmpeg; -o name.gif does not)
python ../scripts/31_animate_trajectories.py 2017_Lan_ns7_nt1.nc --log --contrast 0.5 \
    --zoom 0 0 15 --titles "Inner core" "Eye" --rings 10 20
## ==> see ./outputs/2017_Lan_ns7_nt1_trajectories.mp4
