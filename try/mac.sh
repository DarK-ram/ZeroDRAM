set -u; mkdir -p shots; sw_vers | tr '\n' ' '; sysctl -n machdep.cpu.brand_string
curl -fsSL https://raw.githubusercontent.com/zerodram/zerodram/main/install.sh | sh || exit 1
codesign --verify --deep --strict /Applications/ZeroDRAM.app && echo "the signature is whole"
echo "-- the app without a model"; open -a ZeroDRAM; sleep 15; screencapture -x shots/first.png; pgrep -fl "ZeroDRAM.app" | cut -c1-160
echo "-- a model"; H=/Applications/ZeroDRAM.app/Contents/Helpers/zerodram; M="$HOME/Library/Application Support/ZeroDRAM/models"
time $H get deepseek-r1-8b 2>&1 | tail -c 200; ls -la "$M"
time $H run "$M/deepseek-r1-8b.zdram" --max-tokens 60 --temperature 0 'The capital of France is'
osascript -e 'quit app "ZeroDRAM"'; sleep 3; open -a ZeroDRAM; sleep 25; screencapture -x shots/model.png
echo "-- the downloaded file as a browser leaves it"; curl -sSfL -o file.zip https://github.com/zerodram/zerodram/releases/latest/download/ZeroDRAM-mac.zip; xattr -w com.apple.quarantine "0083;00000000;Safari;" file.zip
exit 0
