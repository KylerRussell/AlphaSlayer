#!/usr/bin/env bash
set -uo pipefail
ROOT=/home/kyler/Documents/AlphaSlayer
OUT=$ROOT/logs/rloo/rloo_s40.pt
LOG=$ROOT/logs/rloo/rloo_s40.log
IT=2500
cd $ROOT/python
export XDG_DATA_HOME=/tmp/alphaslayer_xdg
export PYTHONHASHSEED=0 HIP_VISIBLE_DEVICES=1 HSA_ENABLE_SDMA=0 PYTHONPATH=.
export TRITON_CACHE_DIR=/tmp/alphaslayer_triton_s18 TORCHINDUCTOR_CACHE_DIR=/tmp/alphaslayer_inductor_s18 TORCHINDUCTOR_COMPILE_THREADS=8
for attempt in 1 2 3 4 5 6 7 8 9 10; do
  [ -e $ROOT/logs/rloo/rloo_s40_snap${IT}.pt ] && break
  smu=$(journalctl -k -b --no-pager 2>/dev/null | grep -c "SMU is in hanged" || true)
  [ "${smu:-0}" -gt 0 ] && { echo "=== rloo_s40: SMU HUNG ($smu), aborting $(date '+%m-%d %H:%M')" | tee -a "$LOG"; exit 3; }
  echo "=== rloo_s40 (Stage W v40: BREAK-MACRO-PRIOR-LOCK(vine_min_spread=0.004,vine_prior_floor=0.12,tau=0.009,act_walk=rest,act_frac=0.04/0.10/0.25,it15+,run_eps=0.06) + BOSS-POTION-FIX + OSTY-BEAM-FIX + COMBAT-CEILING(min_act=0,skip=0.80,prior_floor=0.06,cloc_boot=0.06,tkl=0.024) + ADAPTIVE-TEMP(0.58/0.54/0.50) + DYNAMIC-WEAKEST-LINK + ALPHAZERO-REPLAY) attempt $attempt $(date '+%m-%d %H:%M')" | tee -a "$LOG"
  .venv7/bin/python train_unified.py \
    --init scratch --d-model 384 --heads 6 --text-emb text_emb_bge.npz --text-init-std 0.15 --unpool-epow \
    --block-type swiglu --val-bins 128 --deck-summary --combat-summary \
    --shared-text-proj --ent-slot-emb --rel-policy --loop-cond --split-readout --cand-attn \
    --cand-xattn --film-cond --mlp-num --val-xattn --film-boss --val-res \
    --compile-trunk \
    --out "$OUT" --resume \
    --iters $IT --bf16 --seed-prefix RS40_ \
    --engine sim --pool 96 --pool-max-graphs 96 --collector-gpu 0 --collector-slots 160 --collector-allow-display \
    --collector-vram-gb 15 --collector-max-graphs 128 --collector-search --auto-balance-gpus \
    --envs 128 --runs-per-env 4 --target-steps 82000 --min-runs 240 --recycle-runs 100 --collect-timeout 900 \
    --eval-every 25 --eval-iters 1 --eval-runs-per-env 4 --eval-ema \
    --trainer-cpus 0,1,2,3,16,17,18,19 --loop-policy smart2 \
    --probe-arg=--probe-encode --probe-arg=--probe-enc-only-rollouts --probe-arg=--probe-light-legal --probe-arg=--probe-slim-live --batch-timeout 0.002 \
    --fight-hp-label remaining \
    --search-mode beam --search-beam 10 --search-depth 3 \
    --search-rooms Boss,Elite,Monster --search-min-act 0 --search-boss-min-act 0 --search-boss1-stop-a1 0.85 --search-boss-all --search-leaf fight --search-fp16 \
    --search-k 4 --search-samples 2 --search-monster-k 3 --search-monster-samples 1 \
    --search-boss1-k 3 --search-boss1-samples 1 --search-boss1-turns 1 \
    --search-boss-k 4 --search-boss-samples 2 --search-boss-turns 2 \
    --search-boss3-k 4 --search-boss3-samples 2 --search-boss3-turns 2 --search-skip-prior 0.80 \
    --search-target cq --search-min-spread 0.008 --search-prior-floor 0.06 --search-tau 0.015 --search-act-frac 0.75 --search-monster-act-frac 0.15 \
    --search-run-frac 0.20 --search-start-iter 10 --search-char-focus \
    --run-search card_reward,rest,shop,event,potion_gate --run-cands diverse --run-target-mode vine --run-self-value-leaf \
    --run-floors 3 --run-act-walk-kinds rest --run-kind-floors shop:5,card_reward:4 --run-reseed --run-k 4 --run-deck-worlds 2 --run-worlds 2 --run-boss-plays 1 \
    --run-max-live 64 --run-act-frac 0.04,0.10,0.25 --run-vine-tau 0.009 --run-vine-clip 0.15 --run-vine-act-frac 0.70 --run-vine-prior-w 1.0 \
    --run-vine-min-spread 0.004 --run-vine-prior-floor 0.12 --run-start-iter 15 \
    --distill-coef 0.45 --fight-distill-scale 0.60 --distill-min-den 8.0 --distill-split --distill-act-weights 1.0,2.5,5.0 \
    --distill-replay-iters 6 --distill-replay-decay 0.82 --distill-replay-epochs 1 --distill-replay-lr 1.0e-4 --distill-replay-kl 0.015 --distill-replay-macro-w 0.5 \
    --seed-groups 8 --group-baseline --group-baseline-mode floor --adv-char-norm \
    --char-focus 1.5 --char-focus-min-a1 0.0 --char-focus-min-share 0.08 --char-focus-max-share 0.40 --char-grad-focus 0.5 --char-ema-alpha 0.25 \
    --return-mode progress --win-bonus 0.75 --floor-weight 1.0 --act-weights 1.0,1.6,2.8 --adaptive-return \
    --act-temp 0.58,0.54,0.50 --act-run-temp 0.74,0.70,0.66 --adaptive-temp --is-clip 2.0 --run-eps 0.06 \
    --lam 1.0 --lam-boot 0.93 --lam-run-boot 0.98 --lam-step 1.0 --w-act 0 --w-hp 0 --w-fight 0 \
    --combat-local-w 0.25 --combat-local-boot-w 0.06 \
    --bootstrap auto --skill-ema 0.2 --skill-min-iters 5 --skill-threshold 0.10 \
    --kl-coef 0 --ent-coef 0.0010 --ent-coef-min 0.0002 --combat-ent-coef 0.00015 --combat-ent-coef-min 0.0 \
    --act-ent-mult 0.5,0.6,0.7 --ent-anneal-iters 300 --norm-ent --run-uni-kl 0.0 --run-logit-l2 0.00015 --run-logit-l2-min 0.00003 \
    --kind-weight sqrt \
    --adam-beta2 0.95 --adam-eps 1e-5 --no-decay-1d --prefetch-workers 2 \
    --lr 2.5e-4 --lr-min 3e-5 --lr-anneal-iters 600 --epochs 2 --target-kl 0.024 --minibatch 512 \
    --max-batch-tokens 48000 --max-batch-quad 9000000 --accum 1 --val-grad-clip 2.0 \
    --ppg --ppg-aux-only --ppg-every 1 --ppg-epochs 1 --ppg-replay-iters 6 --ppg-lr 3e-4 --ppg-bc 1.0 --val-per-run 32 \
    --ema-decay 0.92 --snap-every 50 \
    2>&1 | grep --line-buffered -av amdgpu.ids | tee -a "$LOG"
  rc=${PIPESTATUS[0]}
  echo "=== rloo_s40 exit $rc $(date '+%m-%d %H:%M')" | tee -a "$LOG"
  [ "$rc" -eq 0 ] && break
  sleep 5
done
echo "===== done rloo_s40 $(date '+%m-%d %H:%M')" | tee -a "$LOG"
