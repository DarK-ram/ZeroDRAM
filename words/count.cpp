// Counts the words of texts in UTF-8: how often each of them is written small, and how often with a capital letter.
#include <cstdint>
#include <cstdio>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>
#include <algorithm>

struct Hash {
    using is_transparent = void;
    size_t operator()(std::string_view s) const { return std::hash<std::string_view>()(s); }
};
struct Two { int64_t low = 0, cap = 0; };
using Map = std::unordered_map<std::string, Two, Hash, std::equal_to<>>;
static Map part[16];
static int64_t words[16];

extern "C" void count(int id, const uint8_t* p, int64_t n) {
    Map& m = part[id];
    char key[40];
    const auto letter = [&](int64_t i) { // bytes of the letter at i, or 0
        const uint8_t c = p[i];
        if ((c | 32) >= 'a' && (c | 32) <= 'z') return 1;
        if (c >= 0xC3 && c <= 0xC5 && i + 1 < n && !(c == 0xC3 && (p[i + 1] == 0x97 || p[i + 1] == 0xB7))) return 2;
        return 0;
    };
    const auto odd = [&](int64_t i) { // what touches a word that is no word
        if (i < 0 || i >= n) return false;
        const uint8_t c = p[i];
        return (c >= '0' && c <= '9') || c == '_' || c == '@' || c == '/' || c == '\\' || c == '#' || c == '&' || c == '=' || c == '%' || c == '<' || c == '>';
    };
    for (int64_t i = 0; i < n;) {
        int b = letter(i);
        if (!b) { i++; continue; }
        const int64_t from = i;
        size_t k = 0;
        int upper = 0, letters = 0;
        bool first = false;
        for (; i < n && (b = letter(i)); i += b) {
            uint8_t c = p[i], d = b == 2 ? p[i + 1] : 0;
            bool up = false;
            if (b == 1) up = c < 'a', c |= 32;
            else if (c == 0xC3 && d >= 0x80 && d <= 0x9E) up = true, d += 0x20;
            else if (c == 0xC5 && d == 0x92) up = true, d = 0x93;
            else if (c == 0xC5 && d == 0xB8) up = true, c = 0xC3, d = 0xBF;
            if (up && !letters) first = true;
            upper += up;
            letters++;
            if (k + 2 < sizeof key) { key[k++] = char(c); if (b == 2) key[k++] = char(d); }
            else k = sizeof key;
        }
        words[id]++;
        if (k >= sizeof key || odd(from - 1) || odd(i) || (i + 1 < n && p[i] == '.' && letter(i + 1)) || (from > 1 && p[from - 1] == '.' && letter(from - 2))) continue;
        if (upper > 1 || (upper == 1 && !first)) continue; // ABC, iPhone
        const std::string_view w(key, k);
        auto it = m.find(w);
        if (it == m.end()) it = m.emplace(std::string(w), Two{}).first;
        (upper ? it->second.cap : it->second.low)++;
    }
}

extern "C" int64_t dump(const char* path, int64_t least) {
    for (int t = 1; t < 16; t++) {
        for (auto& [w, c] : part[t]) { Two& o = part[0][w]; o.low += c.low; o.cap += c.cap; }
        Map().swap(part[t]);
        words[0] += words[t];
    }
    std::vector<std::pair<const std::string*, Two>> all;
    for (auto& [w, c] : part[0]) if (c.low + c.cap >= least) all.push_back({&w, c});
    std::sort(all.begin(), all.end(), [](auto& a, auto& b) { const int64_t x = a.second.low + a.second.cap, y = b.second.low + b.second.cap; return x != y ? x > y : *a.first < *b.first; });
    FILE* f = std::fopen(path, "w");
    std::fprintf(f, "\t%lld\t%lld\n", (long long)words[0], (long long)part[0].size());
    for (auto& [w, c] : all) std::fprintf(f, "%s\t%lld\t%lld\n", w->c_str(), (long long)c.low, (long long)c.cap);
    std::fclose(f);
    return int64_t(all.size());
}
