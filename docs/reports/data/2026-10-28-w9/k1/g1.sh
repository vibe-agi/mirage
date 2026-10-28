#!/bin/bash
# w9 single-GPU runner: [GENV="-e A=1 ..."] g1.sh NAME ARGS... ; prefill_attention_test of the w9 build in the run image
OUT=/home/null/mirage-q/work/build/mirage/out/native
LOG=/home/null/mirage-q/w9/gates; mkdir -p $LOG
name=$1; shift
avail=$(awk "/MemAvailable/{print int(\$2/1048576)}" /proc/meminfo)
timeout ${GATE_TIMEOUT:-3600} docker run --rm --name w9-gate-$name --network none --gpus all --memory=40g \
  --user 1000:1000 -e HOME=/tmp ${GENV:-} -v $OUT:$OUT:ro -v /home/null/models/DeepSeek-V4.1-Flash-1017:/home/null/models/DeepSeek-V4.1-Flash-1017:ro \
  -w $OUT/backends/deepseek_v41_ffn --entrypoint /bin/bash c5cfdf9f11e4 -c "./mirage_deepseek_v41_prefill_attention_test $*" > $LOG/$name.log 2>&1
rc=$?
echo "$name rc=$rc memavail_before=${avail}GiB $(tail -1 $LOG/$name.log | cut -c1-200)"
