set -u; grep -m1 "model name" /proc/cpuinfo; . /etc/os-release; echo "$PRETTY_NAME"
curl -fsSL https://raw.githubusercontent.com/zerodram/zerodram/main/install.sh | sh || exit 1
export PATH="$HOME/.local/bin:$PATH"; zerodram version; zerodram get 2>&1 | head -12
time zerodram get deepseek-r1-8b 2>&1 | tail -c 200
M=$(find ~ -name deepseek-r1-8b.zdram 2>/dev/null | head -1); ls -la "$M"
time zerodram run "$M" --max-tokens 60 --temperature 0 'The capital of France is'
zerodram serve "$M" --port 8080 > log.txt 2>&1 & sleep 12; head -5 log.txt
curl -s http://127.0.0.1:8080/health; echo
curl -s http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' -d '{"messages": [{"role": "user", "content": "What is 17 times 23?"}], "max_tokens": 600, "temperature": 0}' | head -c 1500; echo
