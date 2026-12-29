#!/bin/bash
# What .github/workflows/measure.yml does on every computer. MODEL: qwen4 or gpt-oss. LLAMA: a build of llama.cpp. github.sh get | measure
set -e
cd "$(dirname "$0")/.."
z=$(ls python/zerodram/zerodram.exe python/zerodram/zerodram 2> /dev/null | head -1) m=$ZERODRAM_FOLDER gguf=$ZERODRAM_FOLDER/gpt-oss-20b-MXFP4.gguf
case $1 in
get)
    mkdir -p "$m" other
    if [ "$MODEL" = qwen4 ]; then
        time $z get qwen4-35b
    else
        time $z get gpt-oss-20b-fast
        time curl -sSfL -o "$gguf" https://huggingface.co/ggml-org/gpt-oss-20b-GGUF/resolve/main/gpt-oss-20b-MXFP4.gguf
        case $RUNNER_OS in
        macOS) name=llama-$LLAMA-bin-macos-arm64.tar.gz ;;
        Linux) name=llama-$LLAMA-bin-ubuntu-x64.tar.gz ;;
        *) name=llama-$LLAMA-bin-win-cpu-x64.zip ;;
        esac
        curl -sSfL -o other/$name https://github.com/ggml-org/llama.cpp/releases/download/$LLAMA/$name
        case $name in *.zip) unzip -q other/$name -d other ;; *) tar xzf other/$name -C other ;; esac
    fi
    ls -l "$m"
    df -h .
    ;;
measure)
    l=$(find other -name llama-server -type f -o -name llama-server.exe -type f | head -1)
    [ "$l" ] && l=$PWD/$l
    export LD_LIBRARY_PATH=$(dirname "$l") DYLD_LIBRARY_PATH=$(dirname "$l")
    z=$PWD/$z out=$PWD/result-$MODEL-$RUNNER_OS.jsonl small= serve='--port {port}'
    # All that the program and the copies of its files take has to fit into 8 GB, as on a computer that has no more.
    [ $RUNNER_OS = Linux ] && small="sudo systemd-run --scope -q --uid=$(id -u) --gid=$(id -g) -p MemoryMax=8G -p MemorySwapMax=0 env LD_LIBRARY_PATH=$LD_LIBRARY_PATH "
    if [ "$MODEL" = qwen4 ]; then
        set -- "Qwen4 35B=$z serve $m/qwen4-35b.zdram $serve" "Qwen4 35B, 4 GB=$z serve $m/qwen4-35b.zdram --memory 4000 $serve"
        [ "$small" ] && set -- "$@" "Qwen4 35B, computer with 8 GB=$small$z serve $m/qwen4-35b.zdram $serve"
        files="--file $m/qwen4-35b.zdram"
    else
        set -- "ZeroDRAM, its own file=$z serve $m/gpt-oss-20b-fast.zdram $serve" "ZeroDRAM, GGUF=$z serve $gguf $serve" "llama.cpp, GGUF=$l -m $gguf -c 8192 $serve"
        [ $RUNNER_OS = macOS ] && set -- "$@" "llama.cpp, GGUF, processor=$l -m $gguf -c 8192 -ngl 0 $serve" \
            "llama.cpp, GGUF, cache for experts=$l -m $gguf -c 8192 --cpu-moe --moe-cache-mib 1500 --no-repack $serve"
        [ "$small" ] && set -- "$@" "ZeroDRAM, GGUF, computer with 8 GB=$small$z serve $gguf $serve" "llama.cpp, GGUF, computer with 8 GB=$small$l -m $gguf -c 8192 $serve"
        files="--file $gguf --file $m/gpt-oss-20b-fast.zdram"
    fi
    cd bench
    python rivals.py "$out" "$@" $files --questions ${QUESTIONS:-6} --words ${WORDS:-100} --pause 1 --most 240 --swap 4 --log ../servers.log || echo "it ended too early"
    python table.py "$out" | tee -a "$GITHUB_STEP_SUMMARY"
    tail -n 12 ../servers.log | cut -c1-200
    ;;
esac
