#!/bin/bash
G=/home/null/mirage-q/w9/g1.sh; T2="-e MIRAGE_V41_WO_A_TILE=2 -e MIRAGE_V41_COMPRESSOR_TILE=2"
dc() { sudo -n sh -c "sync; echo 3 > /proc/sys/vm/drop_caches; echo 1 > /proc/sys/vm/compact_memory"; }
$G wo_a_tile --wo-a-tile
$G wo_a_tile_all --wo-a-tile=all
dc
$G bench_tile2 --bench-tile2=512,4096
$G bench_tile2_b --bench-tile2=512,4096
dc
$G attn_plain_1 --bench-attention --attn-layers=20,21,24 --attn-p0=16384 --attn-reps=2
GENV="$T2" $G attn_tile2_1 --bench-attention --attn-layers=20,21,24 --attn-p0=16384 --attn-reps=2
$G attn_plain_2 --bench-attention --attn-layers=20,21,24 --attn-p0=16384 --attn-reps=2
GENV="$T2" $G attn_tile2_2 --bench-attention --attn-layers=20,21,24 --attn-p0=16384 --attn-reps=2
$G attn_r2_plain --bench-attention --attn-layers=2,3 --attn-p0=4096,49152 --attn-lists=uniform --attn-reps=2
GENV="$T2" $G attn_r2_tile2 --bench-attention --attn-layers=2,3 --attn-p0=4096,49152 --attn-lists=uniform --attn-reps=2
echo K1DONE
