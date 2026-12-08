# Google Cloud sweeps (IVIA JIT Slurm cluster)

Second cluster next to Euler (set up Dec 7, 2026). Euler's `scripts/` stay untouched; Google Cloud files live in
`gcloud_scripts/` and `configs/hydra/launcher/gcloud.yaml`.

## Access

- From the laptop: `gcloud compute ssh iviajit-slurm-login-001 --zone europe-west4-a --tunnel-through-iap`
  (GCP project `ivia-lab-gap`, OS Login user `eazevedo_ethz_ch`). Copy files with `gcloud compute scp … --tunnel-through-iap`.
- The login node is small (e2-medium: 1 CPU, 3 GB): smoke tests and short multirun launchers only.
- **JIT project `active-grace-5160`** (shared with rabaur@ethz.ch): disk `/projects/active-grace-5160` (1000 GB).
  **It expires Sun 10 Jan 2027 17:57 CET and the disk is deleted with no undelete.** Before then:
  `gcs-results-put /projects/active-grace-5160/results` and ask an operator for a download URL (or an extension).

## Layout

- Repo: `/projects/active-grace-5160/semproj-rl-comparison` (git clone, not copied from the laptop).
- Venv: `/projects/active-grace-5160/venvs/semproj`, built with `bash gcloud_scripts/build_venv.sh` (uv in `~/.local/bin`;
  uv's Python also on the project disk so job VMs see it). Not in `$HOME`: small and shared by the login VM.
- Outputs: `/projects/active-grace-5160/results/semproj/<GROUP_NAME>` (not purged, unlike Euler scratch, but gone at expiry).

## How sweeps run

- **Launcher:** `hydra/launcher=gcloud`, same submitit plugin as Euler, plus `partition: cpun4s80`,
  `account: active-grace-5160` (the JIT id, never the GCP id) and `setup:` sourcing `/projects/.ivia-jit/cache-env.sh`
  (caches on the project disk). Job defaults match Euler: 1 CPU, 2G, no GPU.
- **Capacity:** `cpun4s80` = 10 nodes × 40 CPUs (~7.9 GB per CPU), but the GCP quota `CPUS_PER_VM_FAMILY` (200 in
  europe-west4, Dec 7) lets only **2 nodes boot: ~80 one-CPU jobs at once** (Euler: ~16). The rest wait as `BeginTime`
  and retry while `sinfo -R` shows the quota error; they start as slots free up. A 1-CPU job sees `nproc=1`. Nodes
  power down after 30 min idle; the first job waits for a boot (up to ~15 min).
- **W&B:** ~140 runs initialising online at once all timed out (Dec 7). The gcloud scripts log offline, each run
  uploads itself (`train.py`: `wandb beta sync --live` when `WANDB_LIVE_SYNC`), and the launcher staggers task starts
  10 s per array index (`configs/hydra/launcher/gcloud.yaml`). The end-of-sweep summary runs need a `wandb beta sync`.
- **Test:** `bash gcloud_scripts/multirun_test.sh` (2 tiny LSTM seeds; passed Dec 7: 27 s per job, ~1.1 GB MaxRSS).
- **Sweep scripts:** `gcloud_scripts/<name>.sh` is generated from every Euler `scripts/<name>.sh` by
  `bash gcloud_scripts/convert_euler_scripts.sh` (project-disk paths and venv, no `eth_proxy`, `hydra/launcher=gcloud`,
  `SBATCH_ACCOUNT`/`SBATCH_PARTITION` exported for the scripts' own sbatch calls). Edit the Euler script, then rerun
  the converter; never edit the copies. Each script's usage comment has the sbatch line; long sweeps sbatch the launcher:
  `sbatch -A active-grace-5160 -p cpun4s80 --time=24:00:00 --ntasks=1 --cpus-per-task=1 --mem-per-cpu=4G --output=/projects/active-grace-5160/results/semproj/<group>/launcher_%j.out gcloud_scripts/<sweep>.sh`
  (`-A`/`-p` are needed by hand: the default partition is `gpul4`).
- **W&B:** logged in on the login node (`~/.netrc`, Dec 7).
