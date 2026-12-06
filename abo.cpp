// ABO DMAGH v0.1 - push-to-talk offline voice assistant (C++ only)
// Mic (ALSA) -> whisper.cpp -> Ollama (streaming) -> Piper -> speakers
//
// Build (from the project folder):
//   g++ -O2 -std=c++17 abo.cpp -o abo \
//     -Iwhisper.cpp/include -Iwhisper.cpp/ggml/include -Iwhisper.cpp/examples \
//     -Lwhisper.cpp/build/bin -lwhisper -lasound -lcurl -pthread \
//     -Wl,-rpath,$PWD/whisper.cpp/build/bin

#include <alsa/asoundlib.h>
#include <unistd.h>
#include <curl/curl.h>

#include "whisper.h"
#include "json.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <ctime>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <string>
#include <thread>
#include <vector>

using json  = nlohmann::json;
using Clock = std::chrono::steady_clock;

// ---------- settings ----------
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
static const std::string PIPER_CMD     = ROOT + "/piper/piper --model " + ROOT +
                                         "/voices/en_GB-alan-medium.onnx --output-raw 2>/dev/null"
                                         " | aplay -q -r 22050 -f S16_LE -t raw - 2>/dev/null";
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

static double secs_since(Clock::time_point t) {
    return std::chrono::duration<double>(Clock::now() - t).count();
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

// ---------- mouth: send one sentence to the persistent Piper process ----------
static void speak(FILE* piper, std::string text) {
    text = fix_sir(text);
    for (char& c : text)
        if (c == '*' || c == '#' || c == '_' || c == '`' || c == '\n') c = ' ';
    text = trim(text);
    if (text.size() < 2) return;
    fputs(text.c_str(), piper);
    fputc('\n', piper);
    fflush(piper);
}

// ---------- ears: record from the mic until Enter is pressed ----------
static std::vector<float> record_until_enter() {
    snd_pcm_t* pcm = nullptr;
    if (snd_pcm_open(&pcm, "default", SND_PCM_STREAM_CAPTURE, 0) < 0) {
        fprintf(stderr, "Cannot open the microphone.\n");
        return {};
    }
    snd_pcm_set_params(pcm, SND_PCM_FORMAT_S16_LE, SND_PCM_ACCESS_RW_INTERLEAVED,
                       1, 16000, 1, 200000);

    std::atomic<bool> stop{false};
    std::thread waiter([&] {
        std::string s;
        std::getline(std::cin, s);
        stop = true;
    });

    std::vector<float> audio;
    int16_t buf[1600];
    while (!stop) {
        snd_pcm_sframes_t n = snd_pcm_readi(pcm, buf, 1600);
        if (n < 0) {
            if (snd_pcm_recover(pcm, (int)n, 1) < 0) break;
            continue;
        }
        for (int i = 0; i < n; i++) audio.push_back(buf[i] / 32768.0f);
    }
    waiter.join();
    snd_pcm_close(pcm);

    if (audio.size() < 17600) audio.resize(17600, 0.0f);  // Whisper wants >= ~1 s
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
    p.n_threads       = 4;
    p.language        = "en";
    p.translate       = false;
    p.print_progress  = false;
    p.print_realtime  = false;
    p.print_timestamps = false;
    p.print_special   = false;
    p.no_timestamps   = true;
    p.no_context      = true;
    p.greedy.best_of  = 1;
    p.temperature_inc = 0.0f;  // no slow fallback re-decoding
    // Shrink the encoder window to the real clip length (the default is a fixed 30 s).
    // Much faster for short commands. If recognition gets worse, set audio_ctx = 0.
    // Too small a window makes Whisper loop, so keep at least 512 (about 10 s).
    int ac = (int)(pcm.size() / 320) + 256;
    p.audio_ctx = std::min(std::max(ac, 512), 1500);
    p.max_tokens = 64;   // a short command never needs more; stops runaway loops

    if (whisper_full(ctx, p, pcm.data(), (int)pcm.size()) != 0) return "";
    std::string out;
    int n = whisper_full_n_segments(ctx);
    for (int i = 0; i < n; i++) out += whisper_full_get_segment_text(ctx, i);
    out = clean_transcript(trim(out));
    if (out.empty() || out[0] == '[' || out[0] == '(') return "";  // [BLANK_AUDIO] etc.
    return out;
}

// ---------- brain: stream the Ollama reply and speak it sentence by sentence ----------
struct StreamState {
    std::string line_buf;   // partial NDJSON line
    std::string sentence;   // text not spoken yet
    std::string full;       // whole reply
    bool first_token = true;
    bool in_code     = false;   // inside a ``` code block (never read aloud)
    bool spoken_any  = false;   // has this reply started speaking yet?
    Clock::time_point t0;
    FILE* piper = nullptr;
};

// Speak a chunk, but never read code blocks aloud.
static void speak_chunk(StreamState& st, const std::string& chunk) {
    size_t fences = 0;
    for (size_t p = chunk.find("```"); p != std::string::npos; p = chunk.find("```", p + 3))
        fences++;
    if (fences % 2 == 1) { st.in_code = !st.in_code; return; }
    if (st.in_code || fences > 0) return;
    speak(st.piper, chunk);
    st.spoken_any = true;
}

static void flush_sentences(StreamState& st, bool final_flush) {
    size_t start = 0;
    for (size_t i = 0; i < st.sentence.size(); i++) {
        char c = st.sentence[i];
        bool next_is_space = (i + 1 < st.sentence.size() &&
                              (st.sentence[i + 1] == ' ' || st.sentence[i + 1] == '\n'));
        bool end_mark  = (c == '.' || c == '!' || c == '?') && next_is_space;
        // For the FIRST chunk of a reply a comma is enough, so he starts talking sooner.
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
            fprintf(stderr, "\n[Ollama error] %s\n", j["error"].dump().c_str());
            continue;
        }
        if (!j.contains("message") || !j["message"].contains("content")) continue;

        std::string tok = j["message"]["content"].get<std::string>();
        if (tok.empty()) continue;
        if (st->first_token) {
            printf("[first token after %.2f s]\nABO DMAGH: ", secs_since(st->t0));
            st->first_token = false;
        }
        printf("%s", tok.c_str());
        fflush(stdout);

        st->full += tok;
        st->sentence += tok;
        flush_sentences(*st, false);
    }
    return size * nmemb;
}

static std::string chat(const json& history, FILE* piper) {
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
    st.piper = piper;
    st.t0 = Clock::now();

    CURL* c = curl_easy_init();
    curl_slist* hdr = curl_slist_append(nullptr, "Content-Type: application/json");
    curl_easy_setopt(c, CURLOPT_URL, OLLAMA_URL.c_str());
    curl_easy_setopt(c, CURLOPT_HTTPHEADER, hdr);
    curl_easy_setopt(c, CURLOPT_POSTFIELDS, body.c_str());
    curl_easy_setopt(c, CURLOPT_WRITEFUNCTION, on_data);
    curl_easy_setopt(c, CURLOPT_WRITEDATA, &st);
    CURLcode rc = curl_easy_perform(c);
    if (rc != CURLE_OK)
        fprintf(stderr, "\n[curl] %s (is Ollama running?)\n", curl_easy_strerror(rc));
    curl_slist_free_all(hdr);
    curl_easy_cleanup(c);

    flush_sentences(st, true);
    printf("\n[reply finished after %.2f s]\n", secs_since(st.t0));
    return fix_sir(trim(st.full));
}

// ---------- main loop ----------
int main() {
    signal(SIGPIPE, SIG_IGN);
    curl_global_init(CURL_GLOBAL_DEFAULT);

    printf("ABO DMAGH v0.1 booting...\n");

    whisper_context_params cp = whisper_context_default_params();
    cp.use_gpu = false;
    whisper_context* wctx = whisper_init_from_file_with_params(WHISPER_MODEL.c_str(), cp);
    if (!wctx) {
        fprintf(stderr, "Could not load Whisper model: %s\n", WHISPER_MODEL.c_str());
        return 1;
    }

    FILE* piper = popen(PIPER_CMD.c_str(), "w");
    if (!piper) {
        fprintf(stderr, "Could not start Piper.\n");
        return 1;
    }
    speak(piper, "ABO DMAGH online. At your service, sir.");

    json history = json::array();
    history.push_back({{"role", "system"}, {"content", SYSTEM_PROMPT}});

    while (true) {
        printf("\nWait until he finishes talking, then press Enter to start (q + Enter to quit): ");
        fflush(stdout);
        std::string cmd;
        if (!std::getline(std::cin, cmd) || cmd == "q") break;

        printf("Listening... press Enter when you are done.\n");
        std::vector<float> audio = record_until_enter();
        if (audio.empty()) continue;

        float peak = 0.0f;
        for (float s : audio) peak = std::max(peak, std::fabs(s));
        printf("[mic peak level: %.3f]\n", peak);
        if (peak >= 0.99f)
            printf("(warning: the mic is clipping - lower the input volume to get 0.3 - 0.8)\n");
        if (peak < 0.02f) {
            printf("(the microphone heard silence - check the input device)\n");
            continue;
        }

        auto t_stt = Clock::now();
        std::string text = transcribe(wctx, audio);
        printf("[speech-to-text took %.2f s]\n", secs_since(t_stt));
        if (text.empty()) {
            printf("(nothing heard)\n");
            speak(piper, "I didn't catch that, sir.");
            continue;
        }
        printf("You: %s\n", text.c_str());

        // The model has no clock, so every user message carries the time. It stays in the
        // saved history too, so the start of the prompt is identical each turn and
        // Ollama can reuse its prompt cache (that is what makes the first token fast).
        time_t now = time(nullptr);
        char tbuf[96];
        strftime(tbuf, sizeof tbuf, "%a %d %b %Y %H:%M", localtime(&now));
        history.push_back({{"role", "user"},
                           {"content", std::string("[time: ") + tbuf + "] " + text}});
        std::string reply = chat(history, piper);
        if (!reply.empty()) history.push_back({{"role", "assistant"}, {"content", reply}});

        // Trim in big chunks (not one pair per turn) so the start of the prompt
        // stays the same for several turns and Ollama can reuse its cache.
        if (history.size() > 13) history.erase(history.begin() + 1, history.begin() + 7);
    }

    pclose(piper);
    whisper_free(wctx);
    curl_global_cleanup();
    printf("ABO DMAGH offline. Goodbye, sir.\n");
    return 0;
}
