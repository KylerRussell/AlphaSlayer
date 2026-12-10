#!/usr/bin/env bash
set -uo pipefail
ROOT=/home/kyler/Documents/AlphaSlayer
OUT=$ROOT/logs/rloo/rloo_s27.pt
LOG=$ROOT/logs/rloo/rloo_s27.log
IT=2500
cd $ROOT/python
export XDG_DATA_HOME=/tmp/alphaslayer_xdg
export PYTHONHASHSEED=0 HIP_VISIBLE_DEVICES=1 HSA_ENABLE_SDMA=0 PYTHONPATH=.
export TRITON_CACHE_DIR=/tmp/alphaslayer_triton_s18 TORCHINDUCTOR_CACHE_DIR=/tmp/alphaslayer_inductor_s18 TORCHINDUCTOR_COMPILE_THREADS=8
for attempt in 1 2 3 4 5 6 7 8 9 10; do
  [ -e $ROOT/logs/rloo/rloo_s27_snap${IT}.pt ] && break
  smu=$(journalctl -k -b --no-pager 2>/dev/null | grep -c "SMU is in hanged" || true)
  [ "${smu:-0}" -gt 0 ] && { echo "=== rloo_s27: SMU HUNG ($smu), aborting $(date '+%m-%d %H:%M')" | tee -a "$LOG"; exit 3; }
  echo "=== rloo_s27 (Stage L v27: SYNC-2GPU(balanced-FS-split) + smart2 + combat-summary + count-damped-distill(min_den=8.0,coef=0.40,aw=1/2.5/5) + decisive-FS(min_spread=0.005,tau=0.015,act=0.75/mon=0.15) + per-char-a1-taper(0.72) + 5-kind-VinePPO(diverse,rest:6/shop:5,fp16-SR.LOOP,boss-win-V(leaf_obs),tau=0.014) + safe-temp(0.65/0.60/0.55,0.78/0.72/0.68) + lam_boot=0.93 + lr=2.2e-4/ep=2/tkl=0.015 + ppg-every=1/vpr=48) attempt $attempt $(date '+%m-%d %H:%M')" | tee -a "$LOG"
  .venv7/bin/python train_unified.py \
    --init scratch --d-model 384 --heads 6 --text-emb text_emb_bge.npz --text-init-std 0.15 --unpool-epow \
    --block-type swiglu --val-bins 128 --deck-summary --combat-summary \
    --shared-text-proj --ent-slot-emb --rel-policy --loop-cond --split-readout --cand-attn \
    --cand-xattn --film-cond --mlp-num --val-xattn --film-boss --val-res \
    --compile-trunk \
    --out "$OUT" --resume \
    --iters $IT --bf16 --seed-prefix RS27_ \
    --engine sim --pool 96 --pool-max-graphs 96 --collector-gpu 0 --collector-slots 160 --collector-allow-display \
    --collector-vram-gb 15 --collector-max-graphs 128 --collector-search --auto-balance-gpus \
    --envs 128 --runs-per-env 4 --target-steps 80000 --min-runs 210 --recycle-runs 100 --collect-timeout 900 \
    --eval-every 25 --eval-iters 1 --eval-runs-per-env 4 --eval-ema \
    --trainer-cpus 0,1,2,3,16,17,18,19 --loop-policy smart2 \
    --probe-arg=--probe-encode --probe-arg=--probe-enc-only-rollouts --probe-arg=--probe-light-legal --probe-arg=--probe-slim-live --batch-timeout 0.002 \
    --search-rooms Boss,Elite,Monster --search-min-act 1 --search-boss-min-act 0 --search-boss1-stop-a1 0.72 --search-boss-all --search-leaf hybrid --search-leaf-norm --search-fp16 \
    --search-k 4 --search-samples 2 --search-monster-k 3 --search-monster-samples 1 \
    --search-boss1-k 3 --search-boss1-samples 1 --search-boss1-turns 1 \
    --search-boss-k 3 --search-boss-samples 2 --search-boss-turns 2 \
    --search-boss3-k 4 --search-boss3-samples 3 --search-boss3-turns 3 --search-skip-prior 0.50 \
    --search-target cq --search-min-spread 0.005 --search-tau 0.015 --search-act-frac 0.75 --search-monster-act-frac 0.15 \
    --search-run-frac 0.14 --search-start-iter 25 \
    --run-search card_reward,rest,shop,event,potion_gate --run-cands diverse --run-target-mode vine --run-self-value-leaf \
    --run-floors 3 --run-kind-floors rest:6,shop:5 --run-reseed --run-k 4 --run-deck-worlds 2 --run-worlds 2 --run-boss-plays 1 \
    --run-max-live 64 --run-act-frac 0.012,0.06,0.20 --run-vine-tau 0.014 --run-vine-clip 0.15 --run-vine-act-frac 0.5 --run-vine-prior-w 1.0 \
    --run-start-iter 25 \
    --distill-coef 0.40 --fight-distill-scale 0.50 --distill-min-den 8.0 --distill-split --distill-act-weights 1.0,2.5,5.0 \
    --seed-groups 6 --group-baseline --group-baseline-mode floor --adv-char-norm --char-focus 0.35 --char-focus-min-a1 0.50 \
    --return-mode progress --win-bonus 0.50 --floor-weight 1.0 --act-weights 1.0,1.5,2.5 \
    --act-temp 0.65,0.60,0.55 --act-run-temp 0.78,0.72,0.68 --is-clip 2.0 \
    --lam 1.0 --lam-boot 0.93 --lam-step 1.0 --w-act 0 --w-hp 0 --w-fight 0 \
    --combat-local-w 0.25 --combat-local-boot-w 0.0 \
    --bootstrap auto --skill-ema 0.2 --skill-min-iters 5 --skill-threshold 0.10 \
    --kl-coef 0 --ent-coef 0.0012 --ent-coef-min 0.0002 --combat-ent-coef 0.00015 --combat-ent-coef-min 0.00002 \
    --act-ent-mult 0.5,0.6,0.7 --ent-anneal-iters 600 --norm-ent --run-uni-kl 0 --run-logit-l2 0.00015 --run-logit-l2-min 0.00005 \
    --kind-weight sqrt \
    --adam-beta2 0.95 --adam-eps 1e-5 --no-decay-1d --prefetch-workers 2 \
    --lr 2.2e-4 --lr-min 3e-5 --lr-anneal-iters 500 --epochs 2 --target-kl 0.015 --minibatch 512 \
    --max-batch-tokens 48000 --max-batch-quad 6000000 --accum 1 --val-grad-clip 2.0 \
    --ppg --ppg-aux-only --ppg-every 1 --ppg-epochs 1 --ppg-replay-iters 6 --ppg-lr 3e-4 --ppg-bc 1.0 --val-per-run 48 \
    --ema-decay 0.9 --snap-every 50 \
    2>&1 | grep --line-buffered -av amdgpu.ids | tee -a "$LOG"
  rc=${PIPESTATUS[0]}
  echo "=== rloo_s27 exit $rc $(date '+%m-%d %H:%M')" | tee -a "$LOG"
  [ "$rc" -eq 0 ] && break
  sleep 5
done
echo "===== done rloo_s27 $(date '+%m-%d %H:%M')" | tee -a "$LOG"
