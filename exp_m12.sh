#!/usr/bin/env bash
# M12: M11 + run search valued by "walk 2 floors, then learned V" (V refit online every
# iteration, alphaslayer/unified/valuefit.py), 1-act horizon, small sequential rounds, events and
# card selects searched, the collection speedups (2 rollout threads, probe block-wait/encoding,
# 0.5 ms switch interval, pinned trainer). Starts from M11's checkpoint and critic replay.
cd /home/kyler/Documents/AlphaSlayer
export ALPHASLAYER_SWITCH_INTERVAL=0.0005
# the compile cache on disk: in /tmp (RAM) it held 7.8 GB and pushed iteration 2 under 5 GB free
export TORCHINDUCTOR_CACHE_DIR=/home/kyler/.cache/torchinductor_alphaslayer
TAG=m12 INIT=unified_m4_m11.pt ITERS=${ITERS:-100} EXTRA="--lam-step 0.5 --seed-prefix M12_ \
 --run-critic --pool 22 --trainer-cpus 0,1,16,17 --eval-every 10 --game-dir data/sts2_testgame4 \
 --search-rooms Elite,Boss --search-k 4 --search-samples 2 --search-tau 0.01 \
 --run-search card_reward,shop,travel,event,card_select --run-frac 0.25 --run-max-live 6 --run-z 3 \
 --run-acts 1,1 --run-worlds 2 --run-deck-worlds 2 --run-rounds 8 --run-min-units 4 --run-futility 0.7 \
 --run-value-model value_ft.pt --run-floors 2 --run-value-refit --rs-threads 2 --graph-compile default \
 --collect-timeout 3600 --run-dump ../logs/m12_run.jsonl \
 --probe-arg=--probe-block-wait --probe-arg=--probe-encode --probe-arg=--probe-enc-only-rollouts" ./exp_m4.sh
