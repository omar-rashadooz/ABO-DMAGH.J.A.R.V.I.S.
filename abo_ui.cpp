// ABO DMAGH v0.2 - HUD edition (C++ only)
// raylib HUD  +  whisper.cpp (ears)  +  Ollama (brain)  +  Piper (mouth, played through ALSA)
//
// Controls:  SPACE = start talking / stop talking   T (or 1/2/3) = color theme   ESC = quit
//
// Build (from the project folder):
//   g++ -O2 -std=c++17 abo_ui.cpp -o abo_ui \
//     -Iwhisper.cpp/include -Iwhisper.cpp/ggml/include -Iwhisper.cpp/examples \
//     -Lwhisper.cpp/build/bin -lwhisper -lasound -lcurl -pthread \
//     $(pkg-config --cflags --libs raylib) \
//     -Wl,-rpath,$PWD/whisper.cpp/build/bin

#include <alsa/asoundlib.h>
#include <curl/curl.h>
#include <fcntl.h>
#include <signal.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>

#include "raylib.h"
#include "whisper.h"
#include "json.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <utility>
#include <vector>

using json  = nlohmann::json;
using Clock = std::chrono::steady_clock;

// ===================== settings =====================
// Settings come from the environment, so the project works from any folder.
static std::string env_or(const char* name, const std::string& fallback) {
    const char* v = getenv(name);
    return (v && *v) ? std::string(v) : fallback;
}
static std::string project_root() {
    char buf[4096];
    return getcwd(buf, sizeof buf) ? std::string(buf) : std::string(".");
}
// ABO_ROOT = project folder (default: the folder you run the program from)
// ABO_MODEL = Ollama model name (default: qwen3-1.7b-q8)
static const std::string ROOT = env_or("ABO_ROOT", project_root());
static const std::string WHISPER_MODEL = ROOT + "/whisper.cpp/models/ggml-base.en-q5_1.bin";
static const std::string PIPER_BIN     = ROOT + "/piper/piper";
static const std::string PIPER_VOICE   = ROOT + "/voices/en_GB-alan-medium.onnx";
static const std::string OLLAMA_URL    = "http://localhost:11434/api/chat";
static const std::string LLM_MODEL     = env_or("ABO_MODEL", "qwen3-1.7b-q8");
static const char* SYSTEM_PROMPT =
    "You are ABO DMAGH, a witty and loyal AI assistant running fully offline on a laptop. "
    "Always reply in one or two short spoken sentences. "
    "Never use lists, markdown, or emojis. Use normal capitalization, never all caps. Call the user sir. "
    "You cannot browse the internet, open apps, or control the computer yet; "
    "you only know what you were trained on plus the current time given to you. "
    "If asked what you can do, say so honestly. "
    "If you do not know something, say you are not sure instead of guessing.";

// ===================== shared state (UI thread <-> worker threads) =====================
enum { ST_BOOT = 0, ST_IDLE, ST_LISTEN, ST_THINK, ST_SPEAK };

static double now_sec() {
    static const Clock::time_point t0 = Clock::now();
    return std::chrono::duration<double>(Clock::now() - t0).count();
}

struct Shared {
    std::atomic<int>    state{ST_BOOT};
    std::atomic<bool>   want_listen{false};
    std::atomic<bool>   quit{false};
    std::atomic<float>  mic_level{0.f};
    std::atomic<float>  voice_level{0.f};
    std::atomic<double> last_audio{0.0};   // when Piper audio was last played
    std::atomic<double> last_text{0.0};    // when text was last sent to Piper
    std::atomic<double> t_stt{0.0}, t_first{0.0}, t_total{0.0};
    std::mutex mtx;
    std::vector<std::pair<bool, std::string>> log;  // (is_user, text)
    std::string live_reply;                         // reply being streamed right now
    std::string status;                             // boot messages
};
static Shared g;

static void push_log(bool user, const std::string& text) {
    std::lock_guard<std::mutex> lk(g.mtx);
    g.log.push_back({user, text});
    if (g.log.size() > 40) g.log.erase(g.log.begin());
}
static void set_status(const std::string& s) {
    std::lock_guard<std::mutex> lk(g.mtx);
    g.status = s;
}

static std::string trim(const std::string& s) {
    size_t a = s.find_first_not_of(" \t\r\n");
    if (a == std::string::npos) return "";
    size_t b = s.find_last_not_of(" \t\r\n");
    return s.substr(a, b - a + 1);
}

// The small model sometimes shouts "SIR" - make it "Sir".
static std::string fix_sir(std::string s) {
    for (size_t p = s.find("SIR"); p != std::string::npos; p = s.find("SIR", p + 3))
        s.replace(p, 3, "Sir");
    return s;
}

// ===================== mouth: Piper process + ALSA playback =====================
struct Piper { pid_t pid = -1; int to_fd = -1; int from_fd = -1; };
static Piper g_piper;

static bool start_piper() {
    int in_pipe[2], out_pipe[2];
    if (pipe(in_pipe) != 0 || pipe(out_pipe) != 0) return false;
    g_piper.pid = fork();
    if (g_piper.pid < 0) return false;
    if (g_piper.pid == 0) {                       // child: becomes Piper
        dup2(in_pipe[0], STDIN_FILENO);
        dup2(out_pipe[1], STDOUT_FILENO);
        int devnull = open("/dev/null", O_WRONLY);
        if (devnull >= 0) dup2(devnull, STDERR_FILENO);
        close(in_pipe[0]);  close(in_pipe[1]);
        close(out_pipe[0]); close(out_pipe[1]);
        execl(PIPER_BIN.c_str(), "piper", "--model", PIPER_VOICE.c_str(), "--output-raw",
              (char*)nullptr);
        _exit(127);
    }
    close(in_pipe[0]);
    close(out_pipe[1]);
    g_piper.to_fd   = in_pipe[1];
    g_piper.from_fd = out_pipe[0];
    return true;
}

// Reads raw audio from Piper and plays it. Also measures the loudness for the HUD.
static void playback_thread() {
    snd_pcm_t* pcm = nullptr;
    if (snd_pcm_open(&pcm, "default", SND_PCM_STREAM_PLAYBACK, 0) < 0) {
        set_status("Cannot open the speakers");
        return;
    }
    snd_pcm_set_params(pcm, SND_PCM_FORMAT_S16_LE, SND_PCM_ACCESS_RW_INTERLEAVED,
                       1, 22050, 1, 300000);
    snd_pcm_sw_params_t* sw;
    snd_pcm_sw_params_alloca(&sw);
    snd_pcm_sw_params_current(pcm, sw);
    snd_pcm_sw_params_set_start_threshold(pcm, sw, 1);   // start playing immediately
    snd_pcm_sw_params(pcm, sw);

    unsigned char raw[4096];
    size_t have = 0;
    while (!g.quit) {
        ssize_t n = read(g_piper.from_fd, raw + have, sizeof(raw) - have);
        if (n <= 0) break;
        have += (size_t)n;
        size_t frames = have / 2;
        if (frames == 0) continue;

        int16_t* samples = reinterpret_cast<int16_t*>(raw);
        double sum = 0;
        for (size_t i = 0; i < frames; i++) {
            float s = samples[i] / 32768.f;
            sum += s * s;
        }
        g.voice_level = std::min(1.f, sqrtf((float)(sum / frames)) * 5.f);

        int16_t* ptr = samples;
        long left = (long)frames;
        while (left > 0 && !g.quit) {
            snd_pcm_sframes_t w = snd_pcm_writei(pcm, ptr, left);
            if (w < 0) {
                if (snd_pcm_recover(pcm, (int)w, 1) < 0) break;
                continue;
            }
            ptr += w;
            left -= w;
        }
        g.last_audio = now_sec();

        size_t used = frames * 2;
        have -= used;
        if (have > 0) raw[0] = raw[used];     // keep a leftover odd byte
    }
    snd_pcm_close(pcm);
}

// Send one chunk of text to Piper.
static void say(std::string text) {
    text = fix_sir(text);
    for (char& c : text)
        if (c == '*' || c == '#' || c == '_' || c == '`' || c == '\n') c = ' ';
    text = trim(text);
    if (text.size() < 2) return;
    text += "\n";
    ssize_t r = write(g_piper.to_fd, text.c_str(), text.size());
    (void)r;
    g.last_text = now_sec();
    if (g.state == ST_THINK) g.state = ST_SPEAK;
}

// Wait until Piper has finished talking (no audio for a moment after the last text).
static void wait_speech_done() {
    while (!g.quit) {
        double n = now_sec(), la = g.last_audio, lt = g.last_text;
        bool audio_after_text = la >= lt;
        if (audio_after_text && n - la > 1.3) break;
        if (!audio_after_text && n - lt > 12.0) break;   // Piper is silent: give up
        std::this_thread::sleep_for(std::chrono::milliseconds(40));
    }
}

// ===================== ears: record + whisper.cpp =====================
static std::vector<float> record() {
    snd_pcm_t* pcm = nullptr;
    if (snd_pcm_open(&pcm, "default", SND_PCM_STREAM_CAPTURE, 0) < 0) {
        push_log(false, "(cannot open the microphone)");
        return {};
    }
    snd_pcm_set_params(pcm, SND_PCM_FORMAT_S16_LE, SND_PCM_ACCESS_RW_INTERLEAVED,
                       1, 16000, 1, 200000);
    std::vector<float> audio;
    int16_t buf[800];
    while (g.want_listen && !g.quit) {
        snd_pcm_sframes_t n = snd_pcm_readi(pcm, buf, 800);
        if (n < 0) {
            if (snd_pcm_recover(pcm, (int)n, 1) < 0) break;
            continue;
        }
        double sum = 0;
        for (int i = 0; i < n; i++) {
            float s = buf[i] / 32768.f;
            audio.push_back(s);
            sum += s * s;
        }
        float rms = n > 0 ? sqrtf((float)(sum / n)) : 0.f;
        g.mic_level = std::min(1.f, rms * 6.f);
    }
    snd_pcm_close(pcm);
    g.mic_level = 0.f;
    if (audio.size() < 17600) audio.resize(17600, 0.0f);   // Whisper wants >= ~1 s
    return audio;
}

// Whisper sometimes loops ("Do you know X? Do you know X? ...").
// Keep each sentence once and cap the length so the brain never gets a giant prompt.
static std::string clean_transcript(const std::string& s) {
    std::vector<std::string> parts;
    std::string cur;
    for (char c : s) {
        cur += c;
        if (c == '.' || c == '?' || c == '!') {
            parts.push_back(trim(cur));
            cur.clear();
        }
    }
    if (!trim(cur).empty()) parts.push_back(trim(cur));

    std::vector<std::string> seen;
    std::string out;
    for (const std::string& p : parts) {
        bool dup = false;
        for (const std::string& q : seen)
            if (q.rfind(p, 0) == 0) { dup = true; break; }   // same sentence or a cut-off copy
        if (dup) continue;
        seen.push_back(p);
        out += (out.empty() ? "" : " ") + p;
    }
    if (out.size() > 240) out.resize(240);
    return out;
}

static std::string transcribe(whisper_context* ctx, const std::vector<float>& pcm) {
    whisper_full_params p = whisper_full_default_params(WHISPER_SAMPLING_GREEDY);
    p.n_threads        = 4;
    p.language         = "en";
    p.translate        = false;
    p.print_progress   = false;
    p.print_realtime   = false;
    p.print_timestamps = false;
    p.print_special    = false;
    p.no_timestamps    = true;
    p.no_context       = true;
    p.greedy.best_of   = 1;
    p.temperature_inc  = 0.0f;
    // Shrink the encoder window to the real clip length (default is a fixed 30 s).
    // If recognition gets worse, set audio_ctx = 0.
    // Too small a window makes Whisper loop, so keep at least 512 (about 10 s).
    int ac = (int)(pcm.size() / 320) + 256;
    p.audio_ctx = std::min(std::max(ac, 512), 1500);
    p.max_tokens = 64;   // a short command never needs more; stops runaway loops

    if (whisper_full(ctx, p, pcm.data(), (int)pcm.size()) != 0) return "";
    std::string out;
    int n = whisper_full_n_segments(ctx);
    for (int i = 0; i < n; i++) out += whisper_full_get_segment_text(ctx, i);
    out = clean_transcript(trim(out));
    if (out.empty() || out[0] == '[' || out[0] == '(') return "";
    return out;
}

// ===================== brain: Ollama streaming =====================
struct StreamState {
    std::string line_buf, sentence, full;
    bool first_token = true;
    bool in_code     = false;   // inside a ``` block: never read code aloud
    bool spoken_any  = false;
    double t0        = 0.0;
};

static void speak_chunk(StreamState& st, const std::string& chunk) {
    size_t fences = 0;
    for (size_t p = chunk.find("```"); p != std::string::npos; p = chunk.find("```", p + 3))
        fences++;
    if (fences % 2 == 1) { st.in_code = !st.in_code; return; }
    if (st.in_code || fences > 0) return;
    say(chunk);
    st.spoken_any = true;
}

static void flush_sentences(StreamState& st, bool final_flush) {
    size_t start = 0;
    for (size_t i = 0; i < st.sentence.size(); i++) {
        char c = st.sentence[i];
        bool next_is_space = (i + 1 < st.sentence.size() &&
                              (st.sentence[i + 1] == ' ' || st.sentence[i + 1] == '\n'));
        bool end_mark  = (c == '.' || c == '!' || c == '?') && next_is_space;
        bool early_cut = !st.spoken_any && (c == ',' || c == ';' || c == ':') &&
                         next_is_space && (i + 1 - start) >= 20;
        if (c == '\n' || end_mark || early_cut) {
            speak_chunk(st, st.sentence.substr(start, i + 1 - start));
            start = i + 1;
        }
    }
    st.sentence.erase(0, start);
    if (final_flush) {
        speak_chunk(st, st.sentence);
        st.sentence.clear();
    }
}

static size_t on_data(char* ptr, size_t size, size_t nmemb, void* userdata) {
    auto* st = static_cast<StreamState*>(userdata);
    st->line_buf.append(ptr, size * nmemb);
    size_t pos;
    while ((pos = st->line_buf.find('\n')) != std::string::npos) {
        std::string line = st->line_buf.substr(0, pos);
        st->line_buf.erase(0, pos + 1);
        if (line.empty()) continue;
        json j = json::parse(line, nullptr, false);
        if (j.is_discarded()) continue;
        if (j.contains("error")) {
            push_log(false, "(Ollama error) " + j["error"].dump());
            continue;
        }
        if (!j.contains("message") || !j["message"].contains("content")) continue;
        std::string tok = j["message"]["content"].get<std::string>();
        if (tok.empty()) continue;
        if (st->first_token) {
            g.t_first = now_sec() - st->t0;
            st->first_token = false;
        }
        st->full += tok;
        st->sentence += tok;
        {
            std::lock_guard<std::mutex> lk(g.mtx);
            g.live_reply += tok;
        }
        flush_sentences(*st, false);
    }
    return size * nmemb;
}

static std::string chat(const json& history) {
    json req = {
        {"model", LLM_MODEL},
        {"messages", history},
        {"stream", true},
        {"think", false},
        {"keep_alive", "10m"},
        {"options", {{"num_ctx", 2048}, {"num_predict", 120}}}
    };
    std::string body = req.dump();

    StreamState st;
    st.t0 = now_sec();
    {
        std::lock_guard<std::mutex> lk(g.mtx);
        g.live_reply.clear();
    }

    CURL* c = curl_easy_init();
    curl_slist* hdr = curl_slist_append(nullptr, "Content-Type: application/json");
    curl_easy_setopt(c, CURLOPT_URL, OLLAMA_URL.c_str());
    curl_easy_setopt(c, CURLOPT_HTTPHEADER, hdr);
    curl_easy_setopt(c, CURLOPT_POSTFIELDS, body.c_str());
    curl_easy_setopt(c, CURLOPT_WRITEFUNCTION, on_data);
    curl_easy_setopt(c, CURLOPT_WRITEDATA, &st);
    CURLcode rc = curl_easy_perform(c);
    if (rc != CURLE_OK) push_log(false, "(cannot reach Ollama - is it running?)");
    curl_slist_free_all(hdr);
    curl_easy_cleanup(c);

    flush_sentences(st, true);
    {
        std::lock_guard<std::mutex> lk(g.mtx);
        g.live_reply.clear();
    }
    return fix_sir(trim(st.full));
}

// ===================== the engine thread =====================
static void engine() {
    set_status("Loading speech recognition...");
    whisper_context_params cp = whisper_context_default_params();
    cp.use_gpu = false;
    whisper_context* wctx = whisper_init_from_file_with_params(WHISPER_MODEL.c_str(), cp);
    if (!wctx) {
        set_status("Could not load the Whisper model");
        return;
    }
    set_status("");

    g.state = ST_SPEAK;
    say("ABO DMAGH online. At your service, sir.");
    wait_speech_done();

    json history = json::array();
    history.push_back({{"role", "system"}, {"content", SYSTEM_PROMPT}});
    g.state = ST_IDLE;

    while (!g.quit) {
        if (!g.want_listen) {
            std::this_thread::sleep_for(std::chrono::milliseconds(30));
            continue;
        }
        g.state = ST_LISTEN;
        std::vector<float> audio = record();     // returns when SPACE is pressed again
        if (g.quit) break;

        float peak = 0.f;
        for (float s : audio) peak = std::max(peak, std::fabs(s));
        if (peak < 0.02f) {
            push_log(false, "(the microphone heard silence)");
            g.state = ST_IDLE;
            continue;
        }

        g.state = ST_THINK;
        double t_start = now_sec();
        std::string text = transcribe(wctx, audio);
        g.t_stt = now_sec() - t_start;
        if (text.empty()) {
            say("I didn't catch that, sir.");
            wait_speech_done();
            g.state = ST_IDLE;
            continue;
        }
        push_log(true, text);

        time_t now = time(nullptr);
        char tbuf[96];
        strftime(tbuf, sizeof tbuf, "%a %d %b %Y %H:%M", localtime(&now));
        history.push_back({{"role", "user"},
                           {"content", std::string("[time: ") + tbuf + "] " + text}});
        std::string reply = chat(history);
        if (!reply.empty()) {
            push_log(false, reply);
            history.push_back({{"role", "assistant"}, {"content", reply}});
        }
        g.t_total = now_sec() - t_start;
        wait_speech_done();
        g.voice_level = 0.f;

        if (history.size() > 13) history.erase(history.begin() + 1, history.begin() + 7);
        g.state = ST_IDLE;
    }
    whisper_free(wctx);
}

// ===================== system stats for the HUD =====================
static float read_cpu(long long& prev_idle, long long& prev_total) {
    FILE* f = fopen("/proc/stat", "r");
    if (!f) return 0.f;
    char label[16];
    long long u, n, s, i, io, irq, sirq, st;
    int r = fscanf(f, "%15s %lld %lld %lld %lld %lld %lld %lld %lld",
                   label, &u, &n, &s, &i, &io, &irq, &sirq, &st);
    fclose(f);
    if (r < 9) return 0.f;
    long long idle = i + io, total = u + n + s + i + io + irq + sirq + st;
    float usage = 0.f;
    if (total > prev_total) usage = 1.f - (float)(idle - prev_idle) / (float)(total - prev_total);
    prev_idle = idle;
    prev_total = total;
    return usage;
}

static void read_ram(float& used_gb, float& total_gb) {
    FILE* f = fopen("/proc/meminfo", "r");
    if (!f) return;
    char key[64];
    long long val;
    char unit[16];
    long long total = 0, avail = 0;
    while (fscanf(f, "%63s %lld %15s", key, &val, unit) == 3) {
        if (std::string(key) == "MemTotal:") total = val;
        if (std::string(key) == "MemAvailable:") avail = val;
    }
    fclose(f);
    total_gb = total / 1048576.f;
    used_gb  = (total - avail) / 1048576.f;
}

// ===================== drawing helpers =====================
// ===================== color themes (press T, or 1 / 2 / 3) =====================
struct Theme {
    const char* name;
    Color idle, listen, think, speak, boot, user;
};
static const Theme THEMES[3] = {
    {"BLUE",  {0, 229, 255, 255}, {0, 255, 170, 255},  {255, 176, 0, 255},  {80, 200, 255, 255},
              {255, 120, 60, 255}, {0, 255, 170, 255}},
    {"GREEN", {0, 255, 120, 255}, {190, 255, 60, 255}, {255, 176, 0, 255},  {120, 255, 190, 255},
              {255, 120, 60, 255}, {60, 255, 60, 255}},
    {"RED",   {255, 40, 60, 255}, {255, 140, 40, 255}, {255, 210, 60, 255}, {255, 110, 120, 255},
              {255, 150, 60, 255}, {255, 60, 140, 255}},
};
static int g_theme = 0;   // only the UI thread uses this

static Color state_color(int s) {
    const Theme& th = THEMES[g_theme];
    switch (s) {
        case ST_LISTEN: return th.listen;
        case ST_THINK:  return th.think;
        case ST_SPEAK:  return th.speak;
        case ST_BOOT:   return th.boot;
        default:        return th.idle;
    }
}

static void panel(int x, int y, int w, int h, const char* title, Color col) {
    DrawRectangle(x, y, w, h, Fade(col, 0.04f));
    DrawRectangleLines(x, y, w, h, Fade(col, 0.45f));
    DrawRectangle(x, y, w, 26, Fade(col, 0.15f));
    DrawTextEx(GetFontDefault(), title, Vector2{(float)x + 10, (float)y + 6}, 16, 3, col);
}

static void bar(int x, int y, int w, float v, Color col) {
    v = std::clamp(v, 0.f, 1.f);
    DrawRectangleLines(x, y, w, 12, Fade(col, 0.6f));
    DrawRectangle(x + 2, y + 2, (int)((w - 4) * v), 8, Fade(col, 0.9f));
}

static std::vector<std::string> wrap(const std::string& s, int fsize, int maxw) {
    std::vector<std::string> lines;
    std::istringstream is(s);
    std::string word, cur;
    while (is >> word) {
        std::string trial = cur.empty() ? word : cur + " " + word;
        if (MeasureText(trial.c_str(), fsize) <= maxw) {
            cur = trial;
        } else {
            if (!cur.empty()) lines.push_back(cur);
            cur = word;
        }
    }
    if (!cur.empty()) lines.push_back(cur);
    return lines;
}

static void draw_reactor(float cx, float cy, float R, Color col, float level, int state, float t) {
    Vector2 c{cx, cy};
    float spin = (state == ST_THINK) ? 220.f : 40.f;

    BeginBlendMode(BLEND_ADDITIVE);
    for (int k = 0; k < 10; k++)
        DrawCircleV(c, R * (0.62f + level * 0.25f) * (1.0f - k * 0.08f),
                    Fade(col, 0.05f + level * 0.02f));
    EndBlendMode();

    DrawCircleLines((int)cx, (int)cy, R * 1.32f, Fade(col, 0.25f));
    DrawCircleLines((int)cx, (int)cy, R * 1.28f, Fade(col, 0.12f));

    for (int k = 0; k < 6; k++) {
        float a = k * 60.f + t * spin;
        DrawRing(c, R * 1.12f, R * 1.18f, a, a + 38.f, 24, Fade(col, 0.85f));
    }
    for (int k = 0; k < 8; k++) {
        float a = k * 45.f - t * spin * 1.6f;
        DrawRing(c, R * 0.82f, R * 0.86f, a, a + 28.f, 20, Fade(col, 0.7f));
    }

    const int N = 72;
    for (int i = 0; i < N; i++) {
        float ang = (i * 360.f / N) * DEG2RAD;
        float wob = fabsf(sinf(t * 5.f + i * 0.45f) * cosf(t * 3.1f + i * 0.21f));
        float len = R * 0.04f + level * R * 0.30f * (0.35f + 0.65f * wob);
        float r0 = R * 0.95f, r1 = r0 + len;
        DrawLineEx(Vector2{cx + cosf(ang) * r0, cy + sinf(ang) * r0},
                   Vector2{cx + cosf(ang) * r1, cy + sinf(ang) * r1}, 3.f, Fade(col, 0.9f));
    }

    DrawRing(c, R * 0.30f, R * 0.34f, 0.f, 360.f, 48, Fade(col, 0.9f));
    for (int k = 0; k < 10; k++) {
        float ang = (k * 36.f + 18.f + t * (state == ST_THINK ? 32.f : 8.f)) * DEG2RAD;
        DrawLineEx(Vector2{cx + cosf(ang) * R * 0.36f, cy + sinf(ang) * R * 0.36f},
                   Vector2{cx + cosf(ang) * R * 0.52f, cy + sinf(ang) * R * 0.52f},
                   6.f, Fade(col, 0.55f));
    }
    DrawCircleV(c, R * 0.18f * (1.f + level * 0.4f), Fade(WHITE, 0.55f + 0.3f * level));
}

static void centered_text(const std::string& s, float cx, float y, float size, float spacing, Color col) {
    Vector2 m = MeasureTextEx(GetFontDefault(), s.c_str(), size, spacing);
    DrawTextEx(GetFontDefault(), s.c_str(), Vector2{cx - m.x / 2.f, y}, size, spacing, col);
}

// ===================== main =====================
int main() {
    signal(SIGPIPE, SIG_IGN);
    curl_global_init(CURL_GLOBAL_DEFAULT);

    // Start Piper first (before any other threads exist).
    if (!start_piper()) {
        fprintf(stderr, "Could not start Piper.\n");
        return 1;
    }

    SetTraceLogLevel(LOG_WARNING);
    SetConfigFlags(FLAG_MSAA_4X_HINT | FLAG_WINDOW_RESIZABLE);
    InitWindow(1180, 720, "ABO DMAGH");
    SetTargetFPS(60);

    std::thread player(playback_thread);
    std::thread worker(engine);

    float mic_s = 0.f, voice_s = 0.f;
    long long prev_idle = 0, prev_total = 0;
    float cpu = 0.f, ram_used = 0.f, ram_total = 1.f;
    double next_stats = 0.0;

    while (!WindowShouldClose()) {
        float dt = GetFrameTime();
        float t  = (float)GetTime();
        int W = GetScreenWidth(), H = GetScreenHeight();

        // ----- input -----
        if (IsKeyPressed(KEY_SPACE)) {
            int s = g.state;
            if (s == ST_IDLE) g.want_listen = true;
            else if (s == ST_LISTEN) g.want_listen = false;
        }

        if (IsKeyPressed(KEY_T))     g_theme = (g_theme + 1) % 3;
        if (IsKeyPressed(KEY_ONE))   g_theme = 0;
        if (IsKeyPressed(KEY_TWO))   g_theme = 1;
        if (IsKeyPressed(KEY_THREE)) g_theme = 2;

        // ----- update -----
        int state = g.state;
        float k = std::min(1.f, dt * 14.f);
        mic_s += (g.mic_level.load() - mic_s) * k;
        float voice_target = (now_sec() - g.last_audio.load() < 0.25) ? g.voice_level.load() : 0.f;
        voice_s += (voice_target - voice_s) * k;
        if (state == ST_IDLE) g.want_listen = g.want_listen.load();  // (no-op, keeps intent clear)

        if (t >= next_stats) {
            cpu = read_cpu(prev_idle, prev_total);
            read_ram(ram_used, ram_total);
            next_stats = t + 1.0;
        }

        float level;
        if (state == ST_LISTEN)      level = std::max(0.08f, mic_s);
        else if (state == ST_SPEAK)  level = std::max(0.10f, voice_s);
        else if (state == ST_THINK)  level = 0.30f + 0.10f * sinf(t * 6.f);
        else                         level = 0.06f + 0.03f * sinf(t * 2.f);
        Color col = state_color(state);

        // copy the conversation (under lock) so drawing never blocks the workers
        std::vector<std::pair<bool, std::string>> msgs;
        std::string status;
        {
            std::lock_guard<std::mutex> lk(g.mtx);
            msgs = g.log;
            if (!g.live_reply.empty()) msgs.push_back({false, g.live_reply});
            status = g.status;
        }

        // ----- draw -----
        BeginDrawing();
        ClearBackground(Color{4, 9, 18, 255});

        for (int x = 0; x < W; x += 60) DrawLine(x, 0, x, H, Fade(col, 0.035f));
        for (int y = 0; y < H; y += 60) DrawLine(0, y, W, y, Fade(col, 0.035f));
        DrawRectangle(0, (int)fmodf(t * 70.f, (float)H), W, 2, Fade(col, 0.07f));

        const int LEFT_W = 270, RIGHT_W = 350, PAD = 18, TOP = 78;
        int mid_w = W - LEFT_W - RIGHT_W - PAD * 4;
        float cx = PAD * 2 + LEFT_W + mid_w / 2.f;
        float cy = H * 0.50f;
        float R  = std::min((float)mid_w, (float)H) * 0.27f;

        centered_text("ABO DMAGH", cx, 22, 40, 10, col);
        DrawLine((int)(cx - 170), 70, (int)(cx + 170), 70, Fade(col, 0.5f));

        draw_reactor(cx, cy, R, col, level, state, t);

        const char* label = "STANDBY";
        const char* hint  = "PRESS SPACE TO TALK";
        if (state == ST_LISTEN) { label = "LISTENING";  hint = "PRESS SPACE WHEN DONE"; }
        if (state == ST_THINK)  { label = "THINKING";   hint = ""; }
        if (state == ST_SPEAK)  { label = "SPEAKING";   hint = ""; }
        if (state == ST_BOOT)   { label = "BOOTING";    hint = status.c_str(); }
        centered_text(label, cx, cy + R * 1.45f, 26, 8, col);
        centered_text(hint, cx, cy + R * 1.45f + 36, 16, 3, Fade(col, 0.7f));

        // ----- left panel: system -----
        int lx = PAD, ly = TOP, lh = H - TOP - PAD;
        panel(lx, ly, LEFT_W, lh, "SYSTEM", col);
        time_t nowt = time(nullptr);
        struct tm* lt = localtime(&nowt);
        char b1[32], b2[48];
        strftime(b1, sizeof b1, "%H:%M:%S", lt);
        strftime(b2, sizeof b2, "%A %d %B %Y", lt);
        DrawTextEx(GetFontDefault(), b1, Vector2{(float)lx + 14, (float)ly + 40}, 40, 3, col);
        DrawTextEx(GetFontDefault(), b2, Vector2{(float)lx + 14, (float)ly + 86}, 16, 2, Fade(col, 0.7f));

        int yy = ly + 130;
        DrawText("CPU", lx + 14, yy, 16, Fade(col, 0.8f));
        DrawText(TextFormat("%d%%", (int)(cpu * 100)), lx + LEFT_W - 60, yy, 16, col);
        bar(lx + 14, yy + 22, LEFT_W - 28, cpu, col);
        yy += 56;
        DrawText("RAM", lx + 14, yy, 16, Fade(col, 0.8f));
        DrawText(TextFormat("%.1f / %.1f GB", ram_used, ram_total), lx + LEFT_W - 120, yy, 16, col);
        bar(lx + 14, yy + 22, LEFT_W - 28, ram_total > 0 ? ram_used / ram_total : 0.f, col);
        yy += 66;
        DrawText("LAST RESPONSE", lx + 14, yy, 16, Fade(col, 0.8f));
        DrawText(TextFormat("Ears   %.2f s", g.t_stt.load()), lx + 14, yy + 26, 16, col);
        DrawText(TextFormat("Brain  %.2f s (1st token)", g.t_first.load()), lx + 14, yy + 48, 16, col);
        DrawText(TextFormat("Total  %.2f s", g.t_total.load()), lx + 14, yy + 70, 16, col);
        yy += 112;
        DrawText("MODELS", lx + 14, yy, 16, Fade(col, 0.8f));
        DrawText("Ears   whisper base.en", lx + 14, yy + 26, 14, Fade(col, 0.8f));
        DrawText("Brain  qwen3 1.7b", lx + 14, yy + 46, 14, Fade(col, 0.8f));
        DrawText("Voice  piper alan", lx + 14, yy + 66, 14, Fade(col, 0.8f));
        DrawText("MODE   offline / C++", lx + 14, yy + 92, 14, Fade(col, 0.8f));
        DrawText(TextFormat("THEME  %s  (press T)", THEMES[g_theme].name), lx + 14, yy + 112, 14, Fade(col, 0.8f));

        // ----- right panel: conversation -----
        int rx = W - RIGHT_W - PAD, ry = TOP, rh = H - TOP - PAD;
        panel(rx, ry, RIGHT_W, rh, "CONVERSATION", col);
        int y = ry + rh - 12;
        const int lineH = 20, maxw = RIGHT_W - 28;
        for (int m = (int)msgs.size() - 1; m >= 0 && y > ry + 40; m--) {
            bool user = msgs[m].first;
            std::string text = std::string(user ? "YOU: " : "ABO: ") + msgs[m].second;
            std::vector<std::string> lines = wrap(text, 16, maxw);
            Color mc = user ? THEMES[g_theme].user : col;
            for (int l = (int)lines.size() - 1; l >= 0 && y > ry + 40; l--) {
                y -= lineH;
                DrawText(lines[l].c_str(), rx + 14, y, 16, mc);
            }
            y -= 10;
        }

        EndDrawing();
    }

    // ----- shutdown -----
    g.quit = true;
    g.want_listen = false;
    worker.join();
    close(g_piper.to_fd);
    kill(g_piper.pid, SIGTERM);
    player.join();
    waitpid(g_piper.pid, nullptr, 0);
    CloseWindow();
    curl_global_cleanup();
    return 0;
}
