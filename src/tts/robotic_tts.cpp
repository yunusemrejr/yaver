#include "tts/robotic_tts.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <poll.h>
#include <signal.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>

namespace yaver::tts {

namespace {

constexpr float kPi = 3.14159265358979323846f;
constexpr float kTwoPi = 2.0f * kPi;
constexpr int kFs = RoboticTTS::kSampleRate;

// Phoneme inventory (compact ARPAbet-like set)
enum Ph : uint8_t {
    PH_SIL = 0,
    PH_AA, // father
    PH_AE, // cat
    PH_AH, // but / schwa
    PH_AO, // law / all
    PH_AW, // cow
    PH_AY, // my
    PH_EH, // bed
    PH_ER, // bird / her
    PH_EY, // say
    PH_IH, // sit
    PH_IY, // see
    PH_OW, // go
    PH_OY, // boy
    PH_UH, // book
    PH_UW, // boot
    PH_B,
    PH_CH,
    PH_D,
    PH_DH, // this
    PH_F,
    PH_G,
    PH_HH,
    PH_JH, // judge
    PH_K,
    PH_L,
    PH_M,
    PH_N,
    PH_NG, // sing
    PH_P,
    PH_R,
    PH_S,
    PH_SH,
    PH_T,
    PH_TH, // think
    PH_V,
    PH_W,
    PH_Y,
    PH_Z,
    PH_ZH, // measure
    PH_COUNT
};

struct PhonemeSpec {
    float f1, f2, f3;
    float bw1, bw2, bw3;
    float f1_end, f2_end, f3_end; // diphthong glide end (0 => steady)
    float voice;      // 0..1 glottal voicing gain
    float asp;        // 0..1 aspiration noise gain
    float fric;       // 0..1 frication noise gain
    float fric_freq;  // Hz bandpass center for frication noise
    float fric_bw;    // Hz bandpass bandwidth
    uint16_t dur_ms;
    uint8_t closure_ms; // plosive/affricate silent closure before burst
    uint8_t is_vowel;
};

constexpr std::array<PhonemeSpec, PH_COUNT> kSpecs = {{
    //               F1    F2    F3   BW1  BW2  BW3   F1e   F2e   F3e   voi   asp   fri  ffrq   fbw  dur clo vow
    /* SIL */ {  500, 1500, 2500, 120, 150, 220,    0,    0,    0, 0.00f,0.00f,0.00f, 3000,1000,  70,  0, 0},
    /* AA  */ {  730, 1090, 2440,  75, 105, 150,    0,    0,    0, 1.00f,0.02f,0.00f, 2000, 800,  92,  0, 1},
    /* AE  */ {  660, 1720, 2410,  70, 110, 150,    0,    0,    0, 1.00f,0.02f,0.00f, 2000, 800,  90,  0, 1},
    /* AH  */ {  560, 1320, 2460,  75, 105, 150,    0,    0,    0, 0.96f,0.02f,0.00f, 2000, 800,  72,  0, 1},
    /* AO  */ {  570,  860, 2410,  75,  95, 150,    0,    0,    0, 1.00f,0.02f,0.00f, 2000, 800,  94,  0, 1},
    /* AW  */ {  700, 1150, 2450,  75, 105, 150,  360,  820, 2320, 1.00f,0.02f,0.00f, 2000, 800, 115,  0, 1},
    /* AY  */ {  710, 1260, 2500,  75, 105, 150,  320, 2120, 2900, 1.00f,0.02f,0.00f, 2000, 800, 115,  0, 1},
    /* EH  */ {  530, 1840, 2480,  68, 100, 150,    0,    0,    0, 1.00f,0.02f,0.00f, 2000, 800,  78,  0, 1},
    /* ER  */ {  490, 1350, 1690,  70, 100, 130,    0,    0,    0, 0.98f,0.02f,0.00f, 2000, 800,  92,  0, 1},
    /* EY  */ {  510, 1890, 2560,  65, 100, 150,  310, 2240, 2950, 1.00f,0.02f,0.00f, 2000, 800, 108,  0, 1},
    /* IH  */ {  400, 1980, 2550,  65, 100, 150,    0,    0,    0, 0.98f,0.02f,0.00f, 2000, 800,  66,  0, 1},
    /* IY  */ {  285, 2290, 3010,  60,  95, 160,    0,    0,    0, 1.00f,0.02f,0.00f, 2000, 800,  88,  0, 1},
    /* OW  */ {  500,  940, 2420,  70,  95, 150,  330,  760, 2320, 1.00f,0.02f,0.00f, 2000, 800, 106,  0, 1},
    /* OY  */ {  540,  860, 2400,  75,  95, 150,  320, 2120, 2900, 1.00f,0.02f,0.00f, 2000, 800, 118,  0, 1},
    /* UH  */ {  440, 1020, 2240,  70,  95, 150,    0,    0,    0, 0.96f,0.02f,0.00f, 2000, 800,  68,  0, 1},
    /* UW  */ {  305,  870, 2250,  62,  90, 150,    0,    0,    0, 1.00f,0.02f,0.00f, 2000, 800,  88,  0, 1},

    /* B   */ {  280,  900, 2150, 120, 160, 240,    0,    0,    0, 0.50f,0.08f,0.32f, 1200, 900,  52, 26, 0},
    /* CH  */ {  420, 1750, 2600, 130, 170, 240,    0,    0,    0, 0.00f,0.12f,0.82f, 2700,1100,  82, 24, 0},
    /* D   */ {  300, 1700, 2550, 120, 160, 240,    0,    0,    0, 0.50f,0.08f,0.36f, 2800,1200,  50, 24, 0},
    /* DH  */ {  360, 1550, 2500, 120, 160, 240,    0,    0,    0, 0.58f,0.04f,0.28f, 3200,1800,  50,  0, 0},
    /* F   */ {  420, 1400, 2500, 160, 200, 260,    0,    0,    0, 0.00f,0.08f,0.62f, 4400,2200,  72,  0, 0},
    /* G   */ {  300, 1250, 2100, 120, 160, 240,    0,    0,    0, 0.50f,0.08f,0.34f, 1800, 950,  54, 28, 0},
    /* HH  */ {  500, 1500, 2500, 140, 180, 250,    0,    0,    0, 0.08f,0.70f,0.10f, 1800,1200,  62,  0, 0},
    /* JH  */ {  380, 1780, 2580, 120, 160, 240,    0,    0,    0, 0.52f,0.08f,0.58f, 2600,1100,  78, 22, 0},
    /* K   */ {  380, 1300, 2150, 140, 180, 250,    0,    0,    0, 0.00f,0.28f,0.52f, 1900,1000,  62, 32, 0},
    /* L   */ {  360, 1050, 2550,  75, 110, 180,    0,    0,    0, 0.86f,0.02f,0.00f, 2000, 800,  60,  0, 0},
    /* M   */ {  270, 1050, 2200,  90, 150, 210,    0,    0,    0, 0.78f,0.01f,0.00f, 1200, 600,  64,  0, 0},
    /* N   */ {  280, 1620, 2500,  90, 150, 210,    0,    0,    0, 0.78f,0.01f,0.00f, 1500, 700,  58,  0, 0},
    /* NG  */ {  290, 1350, 2250,  95, 155, 220,    0,    0,    0, 0.76f,0.01f,0.00f, 1500, 700,  66,  0, 0},
    /* P   */ {  350,  950, 2150, 140, 180, 250,    0,    0,    0, 0.00f,0.28f,0.48f, 1300, 950,  58, 30, 0},
    /* R   */ {  420, 1280, 1640,  80, 105, 140,    0,    0,    0, 0.86f,0.02f,0.00f, 1600, 700,  58,  0, 0},
    /* S   */ {  450, 1800, 2650, 160, 200, 260,    0,    0,    0, 0.00f,0.04f,0.92f, 5400,1900,  84,  0, 0},
    /* SH  */ {  430, 1750, 2600, 150, 190, 250,    0,    0,    0, 0.00f,0.06f,0.88f, 2600,1100,  86,  0, 0},
    /* T   */ {  400, 1750, 2600, 140, 180, 250,    0,    0,    0, 0.00f,0.28f,0.58f, 3400,1300,  56, 28, 0},
    /* TH  */ {  420, 1650, 2550, 160, 200, 260,    0,    0,    0, 0.00f,0.08f,0.58f, 4200,2200,  70,  0, 0},
    /* V   */ {  360, 1200, 2350, 120, 160, 240,    0,    0,    0, 0.62f,0.04f,0.34f, 3900,2000,  58,  0, 0},
    /* W   */ {  310,  700, 2200,  75, 100, 160,    0,    0,    0, 0.88f,0.02f,0.00f, 1000, 600,  56,  0, 0},
    /* Y   */ {  290, 2150, 2900,  70, 100, 160,    0,    0,    0, 0.88f,0.02f,0.00f, 2000, 800,  54,  0, 0},
    /* Z   */ {  380, 1750, 2600, 120, 160, 240,    0,    0,    0, 0.56f,0.02f,0.58f, 5000,1900,  68,  0, 0},
    /* ZH  */ {  390, 1750, 2580, 120, 160, 240,    0,    0,    0, 0.56f,0.02f,0.56f, 2500,1100,  72,  0, 0},
}};

struct PhonemeToken {
    Ph ph = PH_SIL;
    uint8_t stress = 0; // 0=unstressed, 1=primary, 2=secondary
    uint16_t dur_ms = 0;
};

struct LexEntry {
    const char* word;
    const Ph* phs;
    uint8_t len;
};

#define LEX_PH(...) (const Ph[]){__VA_ARGS__}
#define LEX(w, ...) {w, LEX_PH(__VA_ARGS__), static_cast<uint8_t>(sizeof(LEX_PH(__VA_ARGS__)) / sizeof(Ph))}

// Strictly ASCII-sorted irregular & high-frequency English + YAVER lexicon (~220 entries).
static const LexEntry kLexicon[] = {
    LEX("a", PH_AH),
    LEX("about", PH_AH, PH_B, PH_AW, PH_T),
    LEX("action", PH_AE, PH_K, PH_SH, PH_AH, PH_N),
    LEX("active", PH_AE, PH_K, PH_T, PH_IH, PH_V),
    LEX("adapter", PH_AH, PH_D, PH_AE, PH_P, PH_T, PH_ER),
    LEX("after", PH_AE, PH_F, PH_T, PH_ER),
    LEX("again", PH_AH, PH_G, PH_EH, PH_N),
    LEX("agent", PH_EY, PH_JH, PH_AH, PH_N, PH_T),
    LEX("all", PH_AO, PH_L),
    LEX("allow", PH_AH, PH_L, PH_AW),
    LEX("already", PH_AO, PH_L, PH_R, PH_EH, PH_D, PH_IY),
    LEX("also", PH_AO, PH_L, PH_S, PH_OW),
    LEX("always", PH_AO, PH_L, PH_W, PH_EY, PH_Z),
    LEX("am", PH_AE, PH_M),
    LEX("an", PH_AE, PH_N),
    LEX("and", PH_AE, PH_N, PH_D),
    LEX("another", PH_AH, PH_N, PH_AH, PH_DH, PH_ER),
    LEX("answer", PH_AE, PH_N, PH_S, PH_ER),
    LEX("any", PH_EH, PH_N, PH_IY),
    LEX("are", PH_AA, PH_R),
    LEX("around", PH_AH, PH_R, PH_AW, PH_N, PH_D),
    LEX("as", PH_AE, PH_Z),
    LEX("ask", PH_AE, PH_S, PH_K),
    LEX("at", PH_AE, PH_T),
    LEX("audio", PH_AO, PH_D, PH_IY, PH_OW),
    LEX("back", PH_B, PH_AE, PH_K),
    LEX("be", PH_B, PH_IY),
    LEX("because", PH_B, PH_IH, PH_K, PH_AO, PH_Z),
    LEX("been", PH_B, PH_IH, PH_N),
    LEX("before", PH_B, PH_IH, PH_F, PH_AO, PH_R),
    LEX("between", PH_B, PH_IH, PH_T, PH_W, PH_IY, PH_N),
    LEX("blocked", PH_B, PH_L, PH_AA, PH_K, PH_T),
    LEX("both", PH_B, PH_OW, PH_TH),
    LEX("bridge", PH_B, PH_R, PH_IH, PH_JH),
    LEX("build", PH_B, PH_IH, PH_L, PH_D),
    LEX("but", PH_B, PH_AH, PH_T),
    LEX("by", PH_B, PH_AY),
    LEX("call", PH_K, PH_AO, PH_L),
    LEX("can", PH_K, PH_AE, PH_N),
    LEX("change", PH_CH, PH_EY, PH_N, PH_JH),
    LEX("chaos", PH_K, PH_EY, PH_AA, PH_S),
    LEX("check", PH_CH, PH_EH, PH_K),
    LEX("clean", PH_K, PH_L, PH_IY, PH_N),
    LEX("clear", PH_K, PH_L, PH_IH, PH_R),
    LEX("code", PH_K, PH_OW, PH_D),
    LEX("come", PH_K, PH_AH, PH_M),
    LEX("command", PH_K, PH_AH, PH_M, PH_AE, PH_N, PH_D),
    LEX("complete", PH_K, PH_AH, PH_M, PH_P, PH_L, PH_IY, PH_T),
    LEX("config", PH_K, PH_AH, PH_N, PH_F, PH_IH, PH_G),
    LEX("context", PH_K, PH_AA, PH_N, PH_T, PH_EH, PH_K, PH_S, PH_T),
    LEX("could", PH_K, PH_UH, PH_D),
    LEX("create", PH_K, PH_R, PH_IY, PH_EY, PH_T),
    LEX("data", PH_D, PH_EY, PH_T, PH_AH),
    LEX("debug", PH_D, PH_IY, PH_B, PH_AH, PH_G),
    LEX("delete", PH_D, PH_IH, PH_L, PH_IY, PH_T),
    LEX("deny", PH_D, PH_IH, PH_N, PH_AY),
    LEX("did", PH_D, PH_IH, PH_D),
    LEX("do", PH_D, PH_UW),
    LEX("does", PH_D, PH_AH, PH_Z),
    LEX("done", PH_D, PH_AH, PH_N),
    LEX("down", PH_D, PH_AW, PH_N),
    LEX("dynamic", PH_D, PH_AY, PH_N, PH_AE, PH_M, PH_IH, PH_K),
    LEX("each", PH_IY, PH_CH),
    LEX("edit", PH_EH, PH_D, PH_IH, PH_T),
    LEX("eight", PH_EY, PH_T),
    LEX("eighteen", PH_EY, PH_T, PH_IY, PH_N),
    LEX("eighty", PH_EY, PH_T, PH_IY),
    LEX("eleven", PH_IH, PH_L, PH_EH, PH_V, PH_AH, PH_N),
    LEX("engine", PH_EH, PH_N, PH_JH, PH_IH, PH_N),
    LEX("english", PH_IH, PH_NG, PH_G, PH_L, PH_IH, PH_SH),
    LEX("enough", PH_IH, PH_N, PH_AH, PH_F),
    LEX("error", PH_EH, PH_R, PH_ER),
    LEX("even", PH_IY, PH_V, PH_AH, PH_N),
    LEX("every", PH_EH, PH_V, PH_R, PH_IY),
    LEX("execute", PH_EH, PH_K, PH_S, PH_IH, PH_K, PH_Y, PH_UW, PH_T),
    LEX("failed", PH_F, PH_EY, PH_L, PH_D),
    LEX("false", PH_F, PH_AO, PH_L, PH_S),
    LEX("fifteen", PH_F, PH_IH, PH_F, PH_T, PH_IY, PH_N),
    LEX("fifty", PH_F, PH_IH, PH_F, PH_T, PH_IY),
    LEX("file", PH_F, PH_AY, PH_L),
    LEX("files", PH_F, PH_AY, PH_L, PH_Z),
    LEX("find", PH_F, PH_AY, PH_N, PH_D),
    LEX("first", PH_F, PH_ER, PH_S, PH_T),
    LEX("five", PH_F, PH_AY, PH_V),
    LEX("for", PH_F, PH_AO, PH_R),
    LEX("forty", PH_F, PH_AO, PH_R, PH_T, PH_IY),
    LEX("found", PH_F, PH_AW, PH_N, PH_D),
    LEX("four", PH_F, PH_AO, PH_R),
    LEX("fourteen", PH_F, PH_AO, PH_R, PH_T, PH_IY, PH_N),
    LEX("from", PH_F, PH_R, PH_AH, PH_M),
    LEX("get", PH_G, PH_EH, PH_T),
    LEX("give", PH_G, PH_IH, PH_V),
    LEX("go", PH_G, PH_OW),
    LEX("good", PH_G, PH_UH, PH_D),
    LEX("great", PH_G, PH_R, PH_EY, PH_T),
    LEX("had", PH_HH, PH_AE, PH_D),
    LEX("has", PH_HH, PH_AE, PH_Z),
    LEX("have", PH_HH, PH_AE, PH_V),
    LEX("he", PH_HH, PH_IY),
    LEX("hello", PH_HH, PH_AH, PH_L, PH_OW),
    LEX("help", PH_HH, PH_EH, PH_L, PH_P),
    LEX("her", PH_HH, PH_ER),
    LEX("here", PH_HH, PH_IH, PH_R),
    LEX("high", PH_HH, PH_AY),
    LEX("him", PH_HH, PH_IH, PH_M),
    LEX("his", PH_HH, PH_IH, PH_Z),
    LEX("how", PH_HH, PH_AW),
    LEX("hundred", PH_HH, PH_AH, PH_N, PH_D, PH_R, PH_AH, PH_D),
    LEX("i", PH_AY),
    LEX("if", PH_IH, PH_F),
    LEX("in", PH_IH, PH_N),
    LEX("into", PH_IH, PH_N, PH_T, PH_UW),
    LEX("is", PH_IH, PH_Z),
    LEX("it", PH_IH, PH_T),
    LEX("its", PH_IH, PH_T, PH_S),
    LEX("just", PH_JH, PH_AH, PH_S, PH_T),
    LEX("know", PH_N, PH_OW),
    LEX("last", PH_L, PH_AE, PH_S, PH_T),
    LEX("layer", PH_L, PH_EY, PH_ER),
    LEX("light", PH_L, PH_AY, PH_T),
    LEX("like", PH_L, PH_AY, PH_K),
    LEX("line", PH_L, PH_AY, PH_N),
    LEX("lines", PH_L, PH_AY, PH_N, PH_Z),
    LEX("linux", PH_L, PH_IH, PH_N, PH_AH, PH_K, PH_S),
    LEX("load", PH_L, PH_OW, PH_D),
    LEX("loading", PH_L, PH_OW, PH_D, PH_IH, PH_NG),
    LEX("local", PH_L, PH_OW, PH_K, PH_AH, PH_L),
    LEX("loop", PH_L, PH_UW, PH_P),
    LEX("lora", PH_L, PH_AO, PH_R, PH_AH),
    LEX("make", PH_M, PH_EY, PH_K),
    LEX("many", PH_M, PH_EH, PH_N, PH_IY),
    LEX("may", PH_M, PH_EY),
    LEX("me", PH_M, PH_IY),
    LEX("memory", PH_M, PH_EH, PH_M, PH_ER, PH_IY),
    LEX("might", PH_M, PH_AY, PH_T),
    LEX("mode", PH_M, PH_OW, PH_D),
    LEX("model", PH_M, PH_AA, PH_D, PH_AH, PH_L),
    LEX("more", PH_M, PH_AO, PH_R),
    LEX("most", PH_M, PH_OW, PH_S, PH_T),
    LEX("move", PH_M, PH_UW, PH_V),
    LEX("much", PH_M, PH_AH, PH_CH),
    LEX("must", PH_M, PH_AH, PH_S, PH_T),
    LEX("my", PH_M, PH_AY),
    LEX("name", PH_N, PH_EY, PH_M),
    LEX("need", PH_N, PH_IY, PH_D),
    LEX("never", PH_N, PH_EH, PH_V, PH_ER),
    LEX("new", PH_N, PH_UW),
    LEX("next", PH_N, PH_EH, PH_K, PH_S, PH_T),
    LEX("night", PH_N, PH_AY, PH_T),
    LEX("nine", PH_N, PH_AY, PH_N),
    LEX("nineteen", PH_N, PH_AY, PH_N, PH_T, PH_IY, PH_N),
    LEX("ninety", PH_N, PH_AY, PH_N, PH_T, PH_IY),
    LEX("no", PH_N, PH_OW),
    LEX("not", PH_N, PH_AA, PH_T),
    LEX("now", PH_N, PH_AW),
    LEX("number", PH_N, PH_AH, PH_M, PH_B, PH_ER),
    LEX("of", PH_AH, PH_V),
    LEX("off", PH_AO, PH_F),
    LEX("offline", PH_AO, PH_F, PH_L, PH_AY, PH_N),
    LEX("ok", PH_OW, PH_K, PH_EY),
    LEX("okay", PH_OW, PH_K, PH_EY),
    LEX("on", PH_AA, PH_N),
    LEX("once", PH_W, PH_AH, PH_N, PH_S),
    LEX("one", PH_W, PH_AH, PH_N),
    LEX("online", PH_AA, PH_N, PH_L, PH_AY, PH_N),
    LEX("only", PH_OW, PH_N, PH_L, PH_IY),
    LEX("open", PH_OW, PH_P, PH_AH, PH_N),
    LEX("or", PH_AO, PH_R),
    LEX("other", PH_AH, PH_DH, PH_ER),
    LEX("our", PH_AW, PH_ER),
    LEX("out", PH_AW, PH_T),
    LEX("output", PH_AW, PH_T, PH_P, PH_UH, PH_T),
    LEX("over", PH_OW, PH_V, PH_ER),
    LEX("passed", PH_P, PH_AE, PH_S, PH_T),
    LEX("path", PH_P, PH_AE, PH_TH),
    LEX("people", PH_P, PH_IY, PH_P, PH_AH, PH_L),
    LEX("permission", PH_P, PH_ER, PH_M, PH_IH, PH_SH, PH_AH, PH_N),
    LEX("please", PH_P, PH_L, PH_IY, PH_Z),
    LEX("prompt", PH_P, PH_R, PH_AA, PH_M, PH_P, PH_T),
    LEX("query", PH_K, PH_W, PH_IH, PH_R, PH_IY),
    LEX("quiet", PH_K, PH_W, PH_AY, PH_AH, PH_T),
    LEX("read", PH_R, PH_IY, PH_D),
    LEX("ready", PH_R, PH_EH, PH_D, PH_IY),
    LEX("result", PH_R, PH_IH, PH_Z, PH_AH, PH_L, PH_T),
    LEX("results", PH_R, PH_IH, PH_Z, PH_AH, PH_L, PH_T, PH_S),
    LEX("right", PH_R, PH_AY, PH_T),
    LEX("risk", PH_R, PH_IH, PH_S, PH_K),
    LEX("robot", PH_R, PH_OW, PH_B, PH_AA, PH_T),
    LEX("run", PH_R, PH_AH, PH_N),
    LEX("running", PH_R, PH_AH, PH_N, PH_IH, PH_NG),
    LEX("safe", PH_S, PH_EY, PH_F),
    LEX("sandbox", PH_S, PH_AE, PH_N, PH_D, PH_B, PH_AA, PH_K, PH_S),
    LEX("saved", PH_S, PH_EY, PH_V, PH_D),
    LEX("say", PH_S, PH_EY),
    LEX("says", PH_S, PH_EH, PH_Z),
    LEX("score", PH_S, PH_K, PH_AO, PH_R),
    LEX("search", PH_S, PH_ER, PH_CH),
    LEX("second", PH_S, PH_EH, PH_K, PH_AH, PH_N, PH_D),
    LEX("see", PH_S, PH_IY),
    LEX("seven", PH_S, PH_EH, PH_V, PH_AH, PH_N),
    LEX("seventeen", PH_S, PH_EH, PH_V, PH_AH, PH_N, PH_T, PH_IY, PH_N),
    LEX("seventy", PH_S, PH_EH, PH_V, PH_AH, PH_N, PH_T, PH_IY),
    LEX("she", PH_SH, PH_IY),
    LEX("shell", PH_SH, PH_EH, PH_L),
    LEX("shield", PH_SH, PH_IY, PH_L, PH_D),
    LEX("should", PH_SH, PH_UH, PH_D),
    LEX("six", PH_S, PH_IH, PH_K, PH_S),
    LEX("sixteen", PH_S, PH_IH, PH_K, PH_S, PH_T, PH_IY, PH_N),
    LEX("sixty", PH_S, PH_IH, PH_K, PH_S, PH_T, PH_IY),
    LEX("so", PH_S, PH_OW),
    LEX("some", PH_S, PH_AH, PH_M),
    LEX("speech", PH_S, PH_P, PH_IY, PH_CH),
    LEX("start", PH_S, PH_T, PH_AA, PH_R, PH_T),
    LEX("state", PH_S, PH_T, PH_EY, PH_T),
    LEX("status", PH_S, PH_T, PH_AE, PH_T, PH_AH, PH_S),
    LEX("stop", PH_S, PH_T, PH_AA, PH_P),
    LEX("system", PH_S, PH_IH, PH_S, PH_T, PH_AH, PH_M),
    LEX("systems", PH_S, PH_IH, PH_S, PH_T, PH_AH, PH_M, PH_Z),
    LEX("take", PH_T, PH_EY, PH_K),
    LEX("ten", PH_T, PH_EH, PH_N),
    LEX("test", PH_T, PH_EH, PH_S, PH_T),
    LEX("tests", PH_T, PH_EH, PH_S, PH_T, PH_S),
    LEX("than", PH_DH, PH_AE, PH_N),
    LEX("thank", PH_TH, PH_AE, PH_NG, PH_K),
    LEX("thanks", PH_TH, PH_AE, PH_NG, PH_K, PH_S),
    LEX("that", PH_DH, PH_AE, PH_T),
    LEX("the", PH_DH, PH_AH),
    LEX("their", PH_DH, PH_EH, PH_R),
    LEX("them", PH_DH, PH_EH, PH_M),
    LEX("then", PH_DH, PH_EH, PH_N),
    LEX("there", PH_DH, PH_EH, PH_R),
    LEX("these", PH_DH, PH_IY, PH_Z),
    LEX("they", PH_DH, PH_EY),
    LEX("thing", PH_TH, PH_IH, PH_NG),
    LEX("think", PH_TH, PH_IH, PH_NG, PH_K),
    LEX("third", PH_TH, PH_ER, PH_D),
    LEX("thirteen", PH_TH, PH_ER, PH_T, PH_IY, PH_N),
    LEX("thirty", PH_TH, PH_ER, PH_T, PH_IY),
    LEX("this", PH_DH, PH_IH, PH_S),
    LEX("those", PH_DH, PH_OW, PH_Z),
    LEX("though", PH_DH, PH_OW),
    LEX("thought", PH_TH, PH_AO, PH_T),
    LEX("thousand", PH_TH, PH_AW, PH_Z, PH_AH, PH_N, PH_D),
    LEX("three", PH_TH, PH_R, PH_IY),
    LEX("through", PH_TH, PH_R, PH_UW),
    LEX("time", PH_T, PH_AY, PH_M),
    LEX("to", PH_T, PH_UW),
    LEX("token", PH_T, PH_OW, PH_K, PH_AH, PH_N),
    LEX("tokens", PH_T, PH_OW, PH_K, PH_AH, PH_N, PH_Z),
    LEX("tool", PH_T, PH_UW, PH_L),
    LEX("tools", PH_T, PH_UW, PH_L, PH_Z),
    LEX("true", PH_T, PH_R, PH_UW),
    LEX("turkish", PH_T, PH_ER, PH_K, PH_IH, PH_SH),
    LEX("turn", PH_T, PH_ER, PH_N),
    LEX("twelve", PH_T, PH_W, PH_EH, PH_L, PH_V),
    LEX("twenty", PH_T, PH_W, PH_EH, PH_N, PH_T, PH_IY),
    LEX("two", PH_T, PH_UW),
    LEX("up", PH_AH, PH_P),
    LEX("us", PH_AH, PH_S),
    LEX("use", PH_Y, PH_UW, PH_Z),
    LEX("user", PH_Y, PH_UW, PH_Z, PH_ER),
    LEX("using", PH_Y, PH_UW, PH_Z, PH_IH, PH_NG),
    LEX("verification", PH_V, PH_EH, PH_R, PH_AH, PH_F, PH_IH, PH_K, PH_EY, PH_SH, PH_AH, PH_N),
    LEX("verify", PH_V, PH_EH, PH_R, PH_AH, PH_F, PH_AY),
    LEX("version", PH_V, PH_ER, PH_ZH, PH_AH, PH_N),
    LEX("very", PH_V, PH_EH, PH_R, PH_IY),
    LEX("voice", PH_V, PH_OY, PH_S),
    LEX("want", PH_W, PH_AA, PH_N, PH_T),
    LEX("warning", PH_W, PH_AO, PH_R, PH_N, PH_IH, PH_NG),
    LEX("was", PH_W, PH_AA, PH_Z),
    LEX("we", PH_W, PH_IY),
    LEX("weight", PH_W, PH_EY, PH_T),
    LEX("weights", PH_W, PH_EY, PH_T, PH_S),
    LEX("welcome", PH_W, PH_EH, PH_L, PH_K, PH_AH, PH_M),
    LEX("well", PH_W, PH_EH, PH_L),
    LEX("were", PH_W, PH_ER),
    LEX("what", PH_W, PH_AH, PH_T),
    LEX("when", PH_W, PH_EH, PH_N),
    LEX("where", PH_W, PH_EH, PH_R),
    LEX("which", PH_W, PH_IH, PH_CH),
    LEX("who", PH_HH, PH_UW),
    LEX("why", PH_W, PH_AY),
    LEX("will", PH_W, PH_IH, PH_L),
    LEX("with", PH_W, PH_IH, PH_DH),
    LEX("without", PH_W, PH_IH, PH_TH, PH_AW, PH_T),
    LEX("word", PH_W, PH_ER, PH_D),
    LEX("work", PH_W, PH_ER, PH_K),
    LEX("working", PH_W, PH_ER, PH_K, PH_IH, PH_NG),
    LEX("world", PH_W, PH_ER, PH_L, PH_D),
    LEX("would", PH_W, PH_UH, PH_D),
    LEX("write", PH_R, PH_AY, PH_T),
    LEX("yaver", PH_Y, PH_AA, PH_V, PH_ER),
    LEX("yes", PH_Y, PH_EH, PH_S),
    LEX("you", PH_Y, PH_UW),
    LEX("your", PH_Y, PH_AO, PH_R),
    LEX("zero", PH_Z, PH_IH, PH_R, PH_OW),
};
constexpr size_t kLexiconCount = sizeof(kLexicon) / sizeof(kLexicon[0]);

#undef LEX
#undef LEX_PH

const LexEntry* lookup_lexicon(std::string_view word) noexcept {
    size_t lo = 0;
    size_t hi = kLexiconCount;
    while (lo < hi) {
        const size_t mid = lo + (hi - lo) / 2;
        const std::string_view key(kLexicon[mid].word);
        const int cmp = key.compare(word);
        if (cmp == 0) return &kLexicon[mid];
        if (cmp < 0) lo = mid + 1;
        else hi = mid;
    }
    return nullptr;
}

inline bool is_ascii_alpha(char c) noexcept {
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z');
}

inline bool is_ascii_digit(char c) noexcept {
    return c >= '0' && c <= '9';
}

inline char to_lower_ascii(char c) noexcept {
    return (c >= 'A' && c <= 'Z') ? static_cast<char>(c - 'A' + 'a') : c;
}

inline bool is_vowel_char(char c) noexcept {
    return c == 'a' || c == 'e' || c == 'i' || c == 'o' || c == 'u' || c == 'y';
}

// Fast sorted lookup for language detection word sets
bool word_in_list(std::string_view w, const char* const* list, size_t n) noexcept {
    size_t lo = 0, hi = n;
    while (lo < hi) {
        const size_t mid = lo + (hi - lo) / 2;
        const int cmp = std::string_view(list[mid]).compare(w);
        if (cmp == 0) return true;
        if (cmp < 0) lo = mid + 1;
        else hi = mid;
    }
    return false;
}

// Strictly sorted common English words
constexpr const char* kEnglishWords[] = {
    "a", "about", "action", "active", "adapter", "after", "again", "agent", "all", "allow",
    "also", "am", "an", "and", "any", "are", "around", "as", "at", "be",
    "because", "been", "before", "between", "blocked", "build", "but", "by", "can", "check",
    "clean", "code", "command", "complete", "context", "could", "create", "data", "debug", "delete",
    "did", "do", "does", "done", "down", "dynamic", "edit", "engine", "english", "error",
    "execute", "failed", "false", "file", "files", "find", "first", "for", "found", "from",
    "get", "give", "go", "good", "great", "had", "has", "have", "he", "hello",
    "help", "her", "here", "hi", "high", "him", "his", "how", "i", "if",
    "in", "into", "is", "it", "its", "just", "know", "layer", "like", "line",
    "lines", "load", "loading", "local", "loop", "make", "may", "me", "memory", "mode",
    "model", "more", "most", "must", "my", "need", "new", "next", "no", "not",
    "now", "of", "off", "offline", "ok", "okay", "on", "one", "online", "only",
    "open", "or", "other", "our", "out", "output", "over", "passed", "path", "permission",
    "please", "query", "read", "ready", "result", "results", "right", "risk", "run", "running",
    "safe", "sandbox", "saved", "search", "see", "she", "shell", "shield", "should", "so",
    "some", "speech", "start", "state", "status", "stop", "system", "systems", "take", "test",
    "tests", "than", "thank", "thanks", "that", "the", "their", "them", "then", "there",
    "these", "they", "thing", "think", "this", "those", "thought", "through", "time", "to",
    "token", "tokens", "tool", "tools", "true", "turn", "two", "up", "us", "use",
    "using", "verification", "verify", "version", "very", "voice", "was", "we", "welcome", "well",
    "were", "what", "when", "where", "which", "who", "why", "will", "with", "without",
    "work", "working", "world", "would", "write", "yaver", "yes", "you", "your",
};

// Strictly sorted common Turkish words (including ASCII-folded forms!)
constexpr const char* kTurkishWords[] = {
    "acik", "adim", "ama", "artik", "asagi", "bana", "basarili", "ben", "benim", "bir",
    "biz", "bizim", "bu", "bunu", "bunun", "calisiyor", "cok", "cunku", "daha", "degil",
    "deneme", "dosya", "dosyalar", "duzenle", "ekle", "evet", "gibi", "goster", "gunaydin", "harika",
    "hata", "hayir", "hazir", "hem", "her", "hic", "icin", "ile", "ise", "iyi",
    "kadar", "kaldir", "kaydet", "ki", "komut", "kontrol", "kullan", "lutfen", "merhaba", "mi",
    "mu", "nasil", "nasilsin", "ne", "neden", "nerede", "olabilir", "olan", "olarak", "oldu",
    "olur", "onayla", "oysa", "ozet", "sadece", "sag", "sana", "selam", "sen", "senin",
    "sil", "silme", "simdi", "siz", "sonra", "sonuc", "su", "tamam", "tesekkur", "tum",
    "uyari", "var", "ve", "veya", "ya", "yani", "yap", "yaz", "yeni", "yok",
    "yukle",
};

constexpr const char* kEnglishBigrams[] = {
    "th", "he", "in", "er", "an", "re", "on", "at", "en", "nd",
    "ti", "es", "or", "te", "of", "ed", "is", "it", "al", "ar",
    "st", "to", "nt", "ng", "se", "ha", "ou", "io", "le", "ve",
    "co", "me", "de", "hi", "ri", "ro", "ic", "ne", "ea", "ra",
    "ce", "li", "ch", "ll", "be", "ma", "si", "om", "ur", "wh",
};

// Decode a single UTF-8 codepoint starting at pos; advances pos.
uint32_t next_utf8(std::string_view s, size_t& pos) noexcept {
    if (pos >= s.size()) return 0;
    const unsigned char c0 = static_cast<unsigned char>(s[pos]);
    if (c0 < 0x80) {
        ++pos;
        return c0;
    }
    if ((c0 & 0xE0) == 0xC0 && pos + 1 < s.size()) {
        const unsigned char c1 = static_cast<unsigned char>(s[pos + 1]);
        if ((c1 & 0xC0) == 0x80) {
            pos += 2;
            return ((c0 & 0x1Fu) << 6) | (c1 & 0x3Fu);
        }
    }
    if ((c0 & 0xF0) == 0xE0 && pos + 2 < s.size()) {
        const unsigned char c1 = static_cast<unsigned char>(s[pos + 1]);
        const unsigned char c2 = static_cast<unsigned char>(s[pos + 2]);
        if ((c1 & 0xC0) == 0x80 && (c2 & 0xC0) == 0x80) {
            pos += 3;
            return ((c0 & 0x0Fu) << 12) | ((c1 & 0x3Fu) << 6) | (c2 & 0x3Fu);
        }
    }
    if ((c0 & 0xF8) == 0xF0 && pos + 3 < s.size()) {
        const unsigned char c1 = static_cast<unsigned char>(s[pos + 1]);
        const unsigned char c2 = static_cast<unsigned char>(s[pos + 2]);
        const unsigned char c3 = static_cast<unsigned char>(s[pos + 3]);
        if ((c1 & 0xC0) == 0x80 && (c2 & 0xC0) == 0x80 && (c3 & 0xC0) == 0x80) {
            pos += 4;
            return ((c0 & 0x07u) << 18) | ((c1 & 0x3Fu) << 12) | ((c2 & 0x3Fu) << 6) | (c3 & 0x3Fu);
        }
    }
    ++pos;
    return c0;
}

bool is_turkish_specific_cp(uint32_t cp) noexcept {
    // ğ(0x11F) Ğ(0x11E) ı(0x131) İ(0x130) ş(0x15F) Ş(0x15E)
    return cp == 0x011F || cp == 0x011E || cp == 0x0131 || cp == 0x0130 ||
           cp == 0x015F || cp == 0x015E;
}

bool is_non_english_letter_cp(uint32_t cp) noexcept {
    if (cp < 0x80) return false;
    // Latin-1 Supplement / Latin Extended letters (diacritics: ç ö ü é à ñ ß etc.)
    if (cp >= 0x00C0 && cp <= 0x024F) return true;
    // Greek, Cyrillic, Arabic, Hebrew, CJK, Hangul, Kana
    if ((cp >= 0x0370 && cp <= 0x06FF) || (cp >= 0x3040 && cp <= 0x9FFF) ||
        (cp >= 0xAC00 && cp <= 0xD7AF)) return true;
    return false;
}

void strip_tag_block(std::string_view in, std::string_view open_tag, std::string_view close_tag,
                     std::string& out) {
    out.clear();
    out.reserve(in.size());
    size_t pos = 0;
    while (pos < in.size()) {
        const size_t open = in.find(open_tag, pos);
        if (open == std::string_view::npos) {
            out.append(in.substr(pos));
            break;
        }
        out.append(in.substr(pos, open - pos));
        out.push_back(' ');
        const size_t close = in.find(close_tag, open + open_tag.size());
        if (close == std::string_view::npos) {
            // Unclosed block during streaming: discard remainder
            break;
        }
        pos = close + close_tag.size();
    }
}

void strip_code_fences(std::string_view in, std::string& out) {
    out.clear();
    out.reserve(in.size());
    size_t pos = 0;
    while (pos < in.size()) {
        const size_t open = in.find("```", pos);
        if (open == std::string_view::npos) {
            out.append(in.substr(pos));
            break;
        }
        out.append(in.substr(pos, open - pos));
        out.push_back(' ');
        const size_t close = in.find("```", open + 3);
        if (close == std::string_view::npos) {
            break;
        }
        pos = close + 3;
    }
}

void append_number_0_999(int n, std::string& out) {
    static constexpr const char* kOnes[20] = {
        "zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine",
        "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen",
        "seventeen", "eighteen", "nineteen"
    };
    static constexpr const char* kTens[10] = {
        "", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"
    };
    if (n < 0) {
        out.append("minus ");
        n = -n;
    }
    if (n >= 100) {
        out.append(kOnes[n / 100]);
        out.append(" hundred");
        n %= 100;
        if (n > 0) out.push_back(' ');
        else return;
    }
    if (n < 20) {
        out.append(kOnes[n]);
    } else {
        out.append(kTens[n / 10]);
        if (n % 10 > 0) {
            out.push_back(' ');
            out.append(kOnes[n % 10]);
        }
    }
}

void append_digits_wordwise(std::string_view digits, std::string& out) {
    static constexpr const char* kDigitNames[10] = {
        "zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"
    };
    if (digits.empty()) return;
    // Strip leading zeros except when all zeros
    size_t start = 0;
    while (start + 1 < digits.size() && digits[start] == '0') ++start;
    const std::string_view trimmed = digits.substr(start);
    if (trimmed.size() <= 3) {
        int val = 0;
        for (char c : trimmed) val = val * 10 + (c - '0');
        append_number_0_999(val, out);
        return;
    }
    for (size_t i = 0; i < digits.size(); ++i) {
        if (i > 0) out.push_back(' ');
        out.append(kDigitNames[digits[i] - '0']);
    }
}

void expand_word_or_abbr(std::string_view raw, std::string& out) {
    if (raw.empty()) return;
    std::string lower;
    lower.reserve(raw.size());
    for (char c : raw) lower.push_back(to_lower_ascii(c));

    // Exact uppercase/known acronym & abbreviation expansions
    if (raw == "CPU") { out.append("see pee you"); return; }
    if (raw == "GPU") { out.append("gee pee you"); return; }
    if (raw == "API") { out.append("ay pee eye"); return; }
    if (raw == "CLI") { out.append("see el eye"); return; }
    if (raw == "TUI") { out.append("tee you eye"); return; }
    if (raw == "TTS") { out.append("tee tee ess"); return; }
    if (raw == "URL") { out.append("you are el"); return; }
    if (raw == "KV")  { out.append("kay vee"); return; }
    if (raw == "ML")  { out.append("em el"); return; }
    if (raw == "SQL") { out.append("sequel"); return; }
    if (raw == "RAM") { out.append("ram"); return; }
    if (raw == "OK")  { out.append("okay"); return; }
    if (raw == "UI")  { out.append("you eye"); return; }
    if (raw == "ID")  { out.append("eye dee"); return; }
    if (raw == "JSON"){ out.append("jay son"); return; }
    if (raw == "PCM") { out.append("pee see em"); return; }
    if (raw == "DSP") { out.append("dee ess pee"); return; }
    if (raw == "UTF") { out.append("you tee eff"); return; }
    if (raw == "Hz")  { out.append("hertz"); return; }

    if (lower == "etc") { out.append("et cetera"); return; }
    if (lower == "vs")  { out.append("versus"); return; }
    if (lower == "dr")  { out.append("doctor"); return; }
    if (lower == "mr")  { out.append("mister"); return; }
    if (lower == "ms")  { out.append("milliseconds"); return; }

    out.append(lower);
}

// Compact rule-based English Letter-to-Sound fallback
void word_to_phonemes_lts(std::string_view word, std::vector<PhonemeToken>& out) {
    if (word.empty()) return;

    auto push = [&](Ph ph, uint8_t stress = 0) {
        out.push_back({ph, stress, kSpecs[ph].dur_ms});
    };

    // Strip simple suffixes first to handle English morphology cleanly
    std::string_view stem = word;
    std::array<Ph, 6> suffix{};
    size_t suffix_len = 0;
    auto set_suffix = [&](std::initializer_list<Ph> phs) {
        suffix_len = 0;
        for (Ph p : phs) {
            if (suffix_len < suffix.size()) suffix[suffix_len++] = p;
        }
    };

    if (stem.size() >= 6 && (stem.ends_with("tion") || stem.ends_with("sion"))) {
        stem.remove_suffix(4);
        set_suffix({PH_SH, PH_AH, PH_N});
    } else if (stem.size() >= 6 && stem.ends_with("ture")) {
        stem.remove_suffix(4);
        set_suffix({PH_CH, PH_ER});
    } else if (stem.size() >= 6 && stem.ends_with("ment")) {
        stem.remove_suffix(4);
        set_suffix({PH_M, PH_AH, PH_N, PH_T});
    } else if (stem.size() >= 6 && stem.ends_with("ness")) {
        stem.remove_suffix(4);
        set_suffix({PH_N, PH_AH, PH_S});
    } else if (stem.size() >= 6 && stem.ends_with("less")) {
        stem.remove_suffix(4);
        set_suffix({PH_L, PH_AH, PH_S});
    } else if (stem.size() >= 5 && stem.ends_with("ful")) {
        stem.remove_suffix(3);
        set_suffix({PH_F, PH_UH, PH_L});
    } else if (stem.size() >= 5 && stem.ends_with("ing")) {
        stem.remove_suffix(3);
        set_suffix({PH_IH, PH_NG});
    } else if (stem.size() >= 5 && stem.ends_with("ies")) {
        stem.remove_suffix(3);
        set_suffix({PH_IY, PH_Z});
    } else if (stem.size() >= 5 && stem.ends_with("ly")) {
        stem.remove_suffix(2);
        set_suffix({PH_L, PH_IY});
    } else if (stem.size() >= 5 && stem.ends_with("ed")) {
        const char prev = stem[stem.size() - 3];
        stem.remove_suffix(2);
        if (prev == 't' || prev == 'd') set_suffix({PH_IH, PH_D});
        else if (prev == 'k' || prev == 'p' || prev == 's' || prev == 'f' || prev == 'h')
            set_suffix({PH_T});
        else set_suffix({PH_D});
    }

    // Check magic-e on stem: consonant + vowel + consonant + 'e'
    bool magic_e = false;
    if (stem.size() >= 4 && stem.back() == 'e' &&
        !is_vowel_char(stem[stem.size() - 2]) &&
        is_vowel_char(stem[stem.size() - 3])) {
        magic_e = true;
    }

    size_t i = 0;
    const size_t n = magic_e ? stem.size() - 1 : stem.size();
    bool primary_assigned = false;

    auto emit_vowel = [&](Ph v) {
        out.push_back({v, static_cast<uint8_t>(primary_assigned ? 0 : 1), kSpecs[v].dur_ms});
        primary_assigned = true;
    };

    while (i < n) {
        const char c = stem[i];
        const char next = (i + 1 < n) ? stem[i + 1] : '\0';
        const char next2 = (i + 2 < n) ? stem[i + 2] : '\0';
        const char next3 = (i + 3 < n) ? stem[i + 3] : '\0';

        // Collapse doubled consonants
        if (!is_vowel_char(c) && c == next && c != 'l') {
            ++i;
            continue;
        }

        // Trigraphs / tetragraphs
        if (c == 'e' && next == 'i' && next2 == 'g' && next3 == 'h') {
            emit_vowel(PH_EY); i += 4; continue;
        }
        if (c == 'i' && next == 'g' && next2 == 'h') {
            emit_vowel(PH_AY); i += 3; continue;
        }
        if (c == 't' && next == 'c' && next2 == 'h') {
            push(PH_CH); i += 3; continue;
        }

        // Silent initial pairs
        if (i == 0 && c == 'k' && next == 'n') { push(PH_N); i += 2; continue; }
        if (i == 0 && c == 'w' && next == 'r') { push(PH_R); i += 2; continue; }
        if (i == 0 && c == 'g' && next == 'n') { push(PH_N); i += 2; continue; }

        // Consonant digraphs
        if (c == 't' && next == 'h') {
            const bool voiced = (i > 0 && is_vowel_char(stem[i - 1]) && is_vowel_char(next2));
            push(voiced ? PH_DH : PH_TH);
            i += 2;
            continue;
        }
        if (c == 's' && next == 'h') { push(PH_SH); i += 2; continue; }
        if (c == 'c' && next == 'h') { push(PH_CH); i += 2; continue; }
        if (c == 'p' && next == 'h') { push(PH_F); i += 2; continue; }
        if (c == 'c' && next == 'k') { push(PH_K); i += 2; continue; }
        if (c == 'w' && next == 'h') { push(PH_W); i += 2; continue; }
        if (c == 'n' && next == 'g') { push(PH_NG); i += 2; continue; }
        if (c == 'n' && next == 'k') { push(PH_NG); push(PH_K); i += 2; continue; }
        if (c == 'q' && next == 'u') { push(PH_K); push(PH_W); i += 2; continue; }

        // Vowel digraphs
        if (c == 'e' && next == 'e') { emit_vowel(PH_IY); i += 2; continue; }
        if (c == 'e' && next == 'a') { emit_vowel(PH_IY); i += 2; continue; }
        if (c == 'o' && next == 'o') { emit_vowel(next2 == 'k' ? PH_UH : PH_UW); i += 2; continue; }
        if (c == 'o' && next == 'u') { emit_vowel(PH_AW); i += 2; continue; }
        if (c == 'o' && next == 'w') { emit_vowel((i + 2 >= n) ? PH_OW : PH_AW); i += 2; continue; }
        if (c == 'o' && (next == 'i' || next == 'y')) { emit_vowel(PH_OY); i += 2; continue; }
        if (c == 'a' && (next == 'i' || next == 'y')) { emit_vowel(PH_EY); i += 2; continue; }
        if (c == 'a' && (next == 'u' || next == 'w')) { emit_vowel(PH_AO); i += 2; continue; }
        if (c == 'e' && (next == 'i' || next == 'y')) { emit_vowel(PH_EY); i += 2; continue; }
        if (c == 'i' && next == 'e') { emit_vowel(PH_IY); i += 2; continue; }
        if (c == 'o' && (next == 'a' || next == 'e')) { emit_vowel(PH_OW); i += 2; continue; }
        if (c == 'u' && next == 'e') { emit_vowel(PH_UW); i += 2; continue; }
        if (c == 'u' && next == 'i') { emit_vowel(PH_UW); i += 2; continue; }

        // R-colored vowels
        if ((c == 'e' || c == 'i' || c == 'u') && next == 'r' && !is_vowel_char(next2)) {
            emit_vowel(PH_ER); i += 2; continue;
        }
        if (c == 'a' && next == 'r' && !is_vowel_char(next2)) {
            emit_vowel(PH_AA); push(PH_R); i += 2; continue;
        }
        if (c == 'o' && next == 'r' && !is_vowel_char(next2)) {
            emit_vowel(PH_AO); push(PH_R); i += 2; continue;
        }

        // Magic-e long vowel when at stem.size() - 3
        const bool is_magic_pos = magic_e && (i + 2 == n);

        // Single letters
        switch (c) {
            case 'a': emit_vowel(is_magic_pos ? PH_EY : PH_AE); break;
            case 'e': emit_vowel(is_magic_pos ? PH_IY : PH_EH); break;
            case 'i': emit_vowel(is_magic_pos ? PH_AY : PH_IH); break;
            case 'o': emit_vowel(is_magic_pos ? PH_OW : PH_AA); break;
            case 'u': emit_vowel(is_magic_pos ? PH_UW : PH_AH); break;
            case 'y':
                if (i == 0) push(PH_Y);
                else if (n <= 3 && !primary_assigned) emit_vowel(PH_AY);
                else emit_vowel(PH_IY);
                break;
            case 'b': push(PH_B); break;
            case 'c':
                push((next == 'e' || next == 'i' || next == 'y') ? PH_S : PH_K);
                break;
            case 'd': push(PH_D); break;
            case 'f': push(PH_F); break;
            case 'g':
                push((next == 'e' || next == 'i' || next == 'y') ? PH_JH : PH_G);
                break;
            case 'h': push(PH_HH); break;
            case 'j': push(PH_JH); break;
            case 'k': push(PH_K); break;
            case 'l': push(PH_L); break;
            case 'm': push(PH_M); break;
            case 'n': push(PH_N); break;
            case 'p': push(PH_P); break;
            case 'q': push(PH_K); break;
            case 'r': push(PH_R); break;
            case 's':
                if (i > 0 && is_vowel_char(stem[i - 1]) && (next == '\0' || is_vowel_char(next)))
                    push(PH_Z);
                else
                    push(PH_S);
                break;
            case 't': push(PH_T); break;
            case 'v': push(PH_V); break;
            case 'w': push(PH_W); break;
            case 'x': push(PH_K); push(PH_S); break;
            case 'z': push(PH_Z); break;
            default: break;
        }
        ++i;
    }

    for (size_t s = 0; s < suffix_len; ++s) {
        push(suffix[s], 0);
    }
}

void word_to_phonemes(std::string_view word, std::vector<PhonemeToken>& out) {
    if (word.empty()) return;
    if (const LexEntry* entry = lookup_lexicon(word)) {
        bool stressed = false;
        for (uint8_t k = 0; k < entry->len; ++k) {
            const Ph ph = entry->phs[k];
            uint8_t st = 0;
            if (!stressed && kSpecs[ph].is_vowel) {
                st = 1;
                stressed = true;
            }
            out.push_back({ph, st, kSpecs[ph].dur_ms});
        }
        return;
    }
    word_to_phonemes_lts(word, out);
}

// 2nd-order digital resonator (Klatt building block)
struct Resonator {
    float a = 0.0f;
    float b = 0.0f;
    float c = 0.0f;
    float y1 = 0.0f;
    float y2 = 0.0f;

    void set_params(float freq_hz, float bw_hz) noexcept {
        freq_hz = std::clamp(freq_hz, 80.0f, 0.45f * static_cast<float>(kFs));
        bw_hz = std::clamp(bw_hz, 30.0f, 3500.0f);
        const float r = std::exp(-kPi * bw_hz / static_cast<float>(kFs));
        c = -(r * r);
        b = 2.0f * r * std::cos(kTwoPi * freq_hz / static_cast<float>(kFs));
        a = 1.0f - b - c;
    }

    inline float process(float x) noexcept {
        const float y = a * x + b * y1 + c * y2;
        y2 = y1;
        y1 = y;
        return y;
    }

    void reset() noexcept { y1 = 0.0f; y2 = 0.0f; }
};

struct XorShift32 {
    uint32_t s = 0x9E3779B9u;
    inline float next_bipolar() noexcept {
        uint32_t x = s;
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        s = x;
        return static_cast<float>(static_cast<int32_t>(x)) * (1.0f / 2147483648.0f);
    }
};

// Rosenberg-style soft glottal pulse (rich, buzzier harmonics for robotic clarity)
inline float glottal_pulse(float phase) noexcept {
    constexpr float tp = 0.40f;
    constexpr float tn = 0.16f;
    if (phase < tp) {
        return 0.5f * (1.0f - std::cos(kPi * (phase / tp)));
    }
    if (phase < tp + tn) {
        return std::cos(0.5f * kPi * ((phase - tp) / tn));
    }
    return 0.0f;
}

// Quantized sci-fi robotic pitch table (118 - 138 Hz)
constexpr std::array<float, 5> kRobotPitchHz = {118.0f, 123.0f, 128.0f, 133.0f, 138.0f};

void text_to_phoneme_stream(std::string_view normalized, std::vector<PhonemeToken>& tokens) {
    tokens.clear();
    tokens.reserve(normalized.size() + 8);
    tokens.push_back({PH_SIL, 0, 25});

    size_t i = 0;
    while (i < normalized.size()) {
        const char c = normalized[i];
        if (is_ascii_alpha(c)) {
            const size_t start = i;
            while (i < normalized.size() && (is_ascii_alpha(normalized[i]) || normalized[i] == '\'')) {
                ++i;
            }
            std::string word;
            word.reserve(i - start);
            for (size_t k = start; k < i; ++k) {
                if (normalized[k] != '\'') word.push_back(to_lower_ascii(normalized[k]));
            }
            word_to_phonemes(word, tokens);
            // Tiny inter-word gap keeps robotic words super crisp
            tokens.push_back({PH_SIL, 0, 24});
            continue;
        }
        if (c == ',' || c == ';' || c == ':') {
            tokens.push_back({PH_SIL, 0, 95});
        } else if (c == '.' || c == '!' || c == '?') {
            tokens.push_back({PH_SIL, 0, 145});
        }
        ++i;
    }
    tokens.push_back({PH_SIL, 0, 45});
}

std::vector<int16_t> synthesize_phonemes_klatt_robotic(const std::vector<PhonemeToken>& tokens) {
    if (tokens.empty()) return {};

    size_t total_samples = 0;
    for (const auto& t : tokens) {
        total_samples += static_cast<size_t>(t.dur_ms) * static_cast<size_t>(kFs) / 1000u;
    }
    if (total_samples == 0) return {};

    std::vector<int16_t> out(total_samples, 0);

    Resonator r1, r2, r3, r_fric;
    XorShift32 rng;

    // 3.8 ms metallic comb filter delay line (84 samples @ 22050 Hz)
    constexpr size_t kCombDelay = static_cast<size_t>(kFs * 0.0038f);
    std::array<float, kCombDelay> comb_buf{};
    size_t comb_idx = 0;

    float glottal_phase = 0.0f;
    float ring_phase = 0.0f;
    float prev_glottal = 0.0f;
    float dc_x1 = 0.0f, dc_y1 = 0.0f;

    // Current smoothed formant & excitation state
    float cur_f1 = kSpecs[PH_SIL].f1, cur_f2 = kSpecs[PH_SIL].f2, cur_f3 = kSpecs[PH_SIL].f3;
    float cur_bw1 = kSpecs[PH_SIL].bw1, cur_bw2 = kSpecs[PH_SIL].bw2, cur_bw3 = kSpecs[PH_SIL].bw3;
    float cur_voi = 0.0f, cur_asp = 0.0f, cur_fri = 0.0f;

    size_t write_pos = 0;
    int pitch_step = 2; // center 128 Hz
    size_t vowel_counter = 0;

    for (size_t idx = 0; idx < tokens.size(); ++idx) {
        const PhonemeToken tok = tokens[idx];
        const PhonemeSpec& sp = kSpecs[tok.ph];
        const size_t seg_samples = std::max<size_t>(1u, static_cast<size_t>(tok.dur_ms) * kFs / 1000u);
        const size_t clo_samples = std::min(seg_samples / 2u,
                                            static_cast<size_t>(sp.closure_ms) * kFs / 1000u);

        // Quantized robotic pitch contour (118..138 Hz)
        if (sp.is_vowel) {
            if (tok.stress == 1) {
                pitch_step = ((vowel_counter % 3u) == 0u) ? 4 : 3; // 138 or 133 Hz
            } else {
                pitch_step = ((vowel_counter % 2u) == 0u) ? 2 : 1; // 128 or 123 Hz
            }
            if (idx + 3 >= tokens.size()) pitch_step = 0; // robotic cadence drop 118 Hz
            ++vowel_counter;
        }
        const float f0 = kRobotPitchHz[static_cast<size_t>(pitch_step)];
        r_fric.set_params(sp.fric_freq, sp.fric_bw);

        const float f1_start = sp.f1, f2_start = sp.f2, f3_start = sp.f3;
        const float f1_end = (sp.f1_end > 0.0f) ? sp.f1_end : sp.f1;
        const float f2_end = (sp.f2_end > 0.0f) ? sp.f2_end : sp.f2;
        const float f3_end = (sp.f3_end > 0.0f) ? sp.f3_end : sp.f3;

        // Smooth coarticulation coefficient (~18 ms time constant)
        constexpr float kCoart = 0.0085f;
        constexpr int kCtrlDiv = 32; // update resonator coeffs every 32 samples (~1.45 ms)

        for (size_t s = 0; s < seg_samples && write_pos < total_samples; ++s, ++write_pos) {
            const bool in_closure = (s < clo_samples);
            const float u = (seg_samples > 1) ? static_cast<float>(s) / static_cast<float>(seg_samples - 1) : 0.0f;

            const float tgt_f1 = f1_start + (f1_end - f1_start) * u;
            const float tgt_f2 = f2_start + (f2_end - f2_start) * u;
            const float tgt_f3 = f3_start + (f3_end - f3_start) * u;
            const float tgt_voi = in_closure ? 0.0f : sp.voice;
            const float tgt_asp = in_closure ? 0.0f : sp.asp;
            const float tgt_fri = in_closure ? 0.0f : sp.fric;

            cur_f1 += (tgt_f1 - cur_f1) * kCoart;
            cur_f2 += (tgt_f2 - cur_f2) * kCoart;
            cur_f3 += (tgt_f3 - cur_f3) * kCoart;
            cur_bw1 += (sp.bw1 - cur_bw1) * kCoart;
            cur_bw2 += (sp.bw2 - cur_bw2) * kCoart;
            cur_bw3 += (sp.bw3 - cur_bw3) * kCoart;
            cur_voi += (tgt_voi - cur_voi) * 0.030f;
            cur_asp += (tgt_asp - cur_asp) * 0.045f;
            cur_fri += (tgt_fri - cur_fri) * 0.055f;

            if ((s & (kCtrlDiv - 1)) == 0) {
                r1.set_params(cur_f1, cur_bw1);
                r2.set_params(cur_f2, cur_bw2);
                r3.set_params(cur_f3, cur_bw3);
            }

            // Glottal source with subtle first-difference radiation lift
            glottal_phase += f0 / static_cast<float>(kFs);
            if (glottal_phase >= 1.0f) glottal_phase -= 1.0f;
            const float gp = glottal_pulse(glottal_phase);
            const float g_rad = (gp - 0.88f * prev_glottal) * 2.2f;
            prev_glottal = gp;

            const float noise = rng.next_bipolar();

            // Cascade 3-formant bank for voiced + aspirated energy
            const float voiced_in = (g_rad * cur_voi + noise * cur_asp * 0.32f) * 0.65f;
            const float c1 = r1.process(voiced_in);
            const float c2 = r2.process(c1);
            const float cascade_out = r3.process(c2);

            // Parallel bandpass fricative / plosive burst branch
            const float fric_out = r_fric.process(noise) * cur_fri * 0.42f;

            float sig = cascade_out * 1.9f + fric_out;

            // Gentle DC blocker
            const float dc_y = sig - dc_x1 + 0.995f * dc_y1;
            dc_x1 = sig;
            dc_y1 = dc_y;
            sig = dc_y;

            // Robotic DSP Stage 1: harmonic-locked subtle ring modulation (92 Hz)
            ring_phase += 92.0f / static_cast<float>(kFs);
            if (ring_phase >= 1.0f) ring_phase -= 1.0f;
            const float ring = std::sin(kTwoPi * ring_phase);
            sig = 0.84f * sig + 0.16f * (sig * ring);

            // Robotic DSP Stage 2: metallic comb filter (3.8 ms, feedback 0.28)
            const float delayed = comb_buf[comb_idx];
            comb_buf[comb_idx] = std::clamp(sig + 0.28f * delayed, -4.0f, 4.0f);
            comb_idx = (comb_idx + 1u) % kCombDelay;
            sig = sig + 0.30f * delayed;

            // Robotic DSP Stage 3: soft-clip limiter
            constexpr float kNorm = 1.0f / 0.817754f; // 1 / tanh(1.15)
            float limited = std::tanh(sig * 1.15f) * kNorm * 0.78f;

            // Short boundary fade (4 ms) to guarantee zero clicks
            constexpr size_t kFade = 88u;
            if (write_pos < kFade) {
                limited *= static_cast<float>(write_pos) / static_cast<float>(kFade);
            } else if (total_samples - write_pos <= kFade) {
                limited *= static_cast<float>(total_samples - write_pos - 1u) / static_cast<float>(kFade);
            }

            if (!std::isfinite(limited)) limited = 0.0f;
            out[write_pos] = static_cast<int16_t>(std::clamp(limited * 32767.0f, -32767.0f, 32767.0f));
        }
    }

    return out;
}

std::string resolve_executable_in_path(const char* name) noexcept {
    const char* path_env = std::getenv("PATH");
    if (!path_env || !*path_env) return {};
    std::string_view p(path_env);
    while (!p.empty()) {
        const size_t colon = p.find(':');
        const std::string_view dir = (colon == std::string_view::npos) ? p : p.substr(0, colon);
        if (!dir.empty()) {
            std::string full(dir);
            if (full.back() != '/') full.push_back('/');
            full.append(name);
            struct stat st{};
            if (::stat(full.c_str(), &st) == 0 && S_ISREG(st.st_mode) &&
                ::access(full.c_str(), X_OK) == 0) {
                return full;
            }
        }
        if (colon == std::string_view::npos) break;
        p.remove_prefix(colon + 1);
    }
    return {};
}

int try_pidfd_open(pid_t pid) noexcept {
#ifdef SYS_pidfd_open
    const long fd = ::syscall(SYS_pidfd_open, pid, 0);
    return (fd >= 0) ? static_cast<int>(fd) : -1;
#else
    (void)pid;
    return -1;
#endif
}

float compute_rms(const int16_t* samples, size_t n) noexcept {
    if (n == 0) return 0.0f;
    double acc = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double v = static_cast<double>(samples[i]) / 32768.0;
        acc += v * v;
    }
    return std::clamp(static_cast<float>(std::sqrt(acc / static_cast<double>(n)) * 2.6), 0.0f, 1.0f);
}

void reap_player_pid(pid_t pid, bool send_sigterm) noexcept {
    if (pid <= 0) return;
    if (send_sigterm) {
        ::kill(pid, SIGTERM);
    }
    int status = 0;
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(150);
    while (true) {
        const pid_t r = ::waitpid(pid, &status, WNOHANG);
        if (r == pid) return;
        if (r < 0) {
            if (errno == EINTR) continue;
            return;
        }
        if (std::chrono::steady_clock::now() >= deadline) break;
        ::usleep(10000);
    }
    ::kill(pid, SIGKILL);
    while (::waitpid(pid, &status, 0) < 0 && errno == EINTR) {}
}

} // namespace

RoboticTTS::RoboticTTS() {
    int wake_fds[2] = {-1, -1};
    if (::pipe2(wake_fds, O_CLOEXEC | O_NONBLOCK) == 0) {
        wake_read_fd_ = wake_fds[0];
        wake_write_fd_ = wake_fds[1];
    }
    player_path_ = resolve_executable_in_path("pw-cat");
    if (!player_path_.empty()) {
        player_is_pipewire_ = true;
    } else {
        player_path_ = resolve_executable_in_path("aplay");
        if (!player_path_.empty()) {
            player_is_alsa_ = true;
        }
    }
    worker_ = std::thread(&RoboticTTS::worker_loop, this);
}

RoboticTTS::~RoboticTTS() {
    stop_worker_.store(true, std::memory_order_release);
    epoch_.fetch_add(1, std::memory_order_acq_rel);
    signal_wake_pipe();
    cv_.notify_all();
    kill_active_player();
    if (worker_.joinable()) worker_.join();
    if (wake_read_fd_ >= 0) {
        ::close(wake_read_fd_);
        wake_read_fd_ = -1;
    }
    if (wake_write_fd_ >= 0) {
        ::close(wake_write_fd_);
        wake_write_fd_ = -1;
    }
}

bool RoboticTTS::is_likely_english(std::string_view text) noexcept {
    if (text.empty()) return false;

    // Strip fenced code blocks and tag blocks quickly using stack-local scan
    std::string cleaned;
    cleaned.reserve(text.size());
    std::string tmp;
    strip_tag_block(text, "<think>", "</think>", cleaned);
    strip_tag_block(cleaned, "<tool_call>", "</tool_call>", tmp);
    strip_tag_block(tmp, "<tool_response>", "</tool_response>", cleaned);
    strip_code_fences(cleaned, tmp);

    // Count letters, code punctuation, JSON markers, diacritics, and words
    size_t alpha_count = 0;
    size_t code_punct = 0;
    size_t quote_colon_hits = 0;
    size_t turkish_cp_hits = 0;
    size_t non_en_cp_hits = 0;

    for (size_t i = 0; i < tmp.size();) {
        const uint32_t cp = next_utf8(tmp, i);
        if (cp < 0x80) {
            const char c = static_cast<char>(cp);
            if (is_ascii_alpha(c)) ++alpha_count;
            else if (c == '{' || c == '}' || c == '[' || c == ']' || c == ';' ||
                     c == '=' || c == '<' || c == '>' || c == '\\' || c == '|') {
                ++code_punct;
            } else if (c == ':' && i >= 2 && tmp[i - 2] == '"') {
                ++quote_colon_hits;
            }
        } else {
            if (is_turkish_specific_cp(cp)) ++turkish_cp_hits;
            if (is_non_english_letter_cp(cp)) ++non_en_cp_hits;
        }
    }

    if (alpha_count < 2) return false;
    if (turkish_cp_hits > 0) return false;
    if (non_en_cp_hits > 0 && non_en_cp_hits * 12 >= alpha_count) return false;

    // Reject JSON & code-heavy lines
    if (quote_colon_hits >= 1 && code_punct >= 2) return false;
    if (code_punct * 5 >= alpha_count && code_punct >= 3) return false;

    // Tokenize words & score English vs Turkish + bigrams
    size_t total_words = 0;
    size_t en_hits = 0;
    size_t tr_hits = 0;
    size_t bigram_total = 0;
    size_t bigram_en = 0;

    size_t pos = 0;
    std::string word;
    while (pos < tmp.size()) {
        while (pos < tmp.size() && !is_ascii_alpha(tmp[pos])) ++pos;
        if (pos >= tmp.size()) break;
        word.clear();
        while (pos < tmp.size() && is_ascii_alpha(tmp[pos])) {
            word.push_back(to_lower_ascii(tmp[pos]));
            ++pos;
        }
        if (word.empty()) continue;
        ++total_words;
        if (word_in_list(word, kTurkishWords, sizeof(kTurkishWords) / sizeof(kTurkishWords[0]))) {
            ++tr_hits;
        }
        if (word_in_list(word, kEnglishWords, sizeof(kEnglishWords) / sizeof(kEnglishWords[0]))) {
            ++en_hits;
        }
        for (size_t k = 0; k + 1 < word.size(); ++k) {
            ++bigram_total;
            const std::string_view bg(word.data() + k, 2);
            for (const char* ref : kEnglishBigrams) {
                if (bg == ref) {
                    ++bigram_en;
                    break;
                }
            }
        }
    }

    if (total_words == 0) return false;
    if (tr_hits >= 1 && tr_hits >= en_hits) return false;
    if (tr_hits >= 2 && tr_hits * 2 >= en_hits) return false;

    if (en_hits >= 2) return true;
    if (en_hits == 1 && total_words <= 4 && tr_hits == 0) return true;

    // Short ASCII fallback via English bigram density
    if (non_en_cp_hits == 0 && tr_hits == 0 && bigram_total >= 4 &&
        (bigram_en * 100u) / bigram_total >= 28u) {
        return true;
    }

    return false;
}

std::string RoboticTTS::normalize_text(std::string_view text) {
    if (text.empty()) return {};

    std::string a, b;
    strip_tag_block(text, "<think>", "</think>", a);
    strip_tag_block(a, "<tool_call>", "</tool_call>", b);
    strip_tag_block(b, "<tool_response>", "</tool_response>", a);
    strip_code_fences(a, b);

    // Strip URLs and markdown links [label](url) -> label
    std::string c;
    c.reserve(b.size());
    size_t i = 0;
    while (i < b.size()) {
        // Markdown link [label](url)
        if (b[i] == '[') {
            const size_t rb = b.find(']', i + 1);
            if (rb != std::string::npos && rb + 1 < b.size() && b[rb + 1] == '(') {
                const size_t rp = b.find(')', rb + 2);
                if (rp != std::string::npos) {
                    c.append(b, i + 1, rb - i - 1);
                    i = rp + 1;
                    continue;
                }
            }
        }
        // URLs http://, https://, www.
        if (std::string_view(b).substr(i).starts_with("http://") ||
            std::string_view(b).substr(i).starts_with("https://") ||
            std::string_view(b).substr(i).starts_with("www.")) {
            while (i < b.size() && !std::isspace(static_cast<unsigned char>(b[i]))) ++i;
            c.push_back(' ');
            continue;
        }
        // Inline markdown formatting characters
        const char ch = b[i];
        if (ch == '*' || ch == '`' || ch == '~' || ch == '#' || ch == '_') {
            c.push_back(ch == '_' ? ' ' : ' ');
            ++i;
            continue;
        }
        c.push_back(ch);
        ++i;
    }

    // Token-level normalization: expand numbers, abbreviations, symbols
    std::string out;
    out.reserve(c.size() + 32);
    auto push_space = [&]() {
        if (!out.empty() && out.back() != ' ') out.push_back(' ');
    };

    i = 0;
    while (i < c.size()) {
        const char ch = c[i];
        if (is_ascii_alpha(ch)) {
            const size_t start = i;
            while (i < c.size() && (is_ascii_alpha(c[i]) || c[i] == '\'')) ++i;
            const std::string_view word(c.data() + start, i - start);
            // Skip standalone e.g. / i.e. dot patterns
            if (word == "e" && i + 2 < c.size() && c[i] == '.' && c[i + 1] == 'g' && c[i + 2] == '.') {
                push_space();
                out.append("for example");
                i += 3;
                continue;
            }
            if (word == "i" && i + 2 < c.size() && c[i] == '.' && c[i + 1] == 'e' && c[i + 2] == '.') {
                push_space();
                out.append("that is");
                i += 3;
                continue;
            }
            push_space();
            expand_word_or_abbr(word, out);
            continue;
        }
        if (is_ascii_digit(ch)) {
            const size_t start = i;
            while (i < c.size() && is_ascii_digit(c[i])) ++i;
            push_space();
            append_digits_wordwise(std::string_view(c.data() + start, i - start), out);
            continue;
        }
        if (ch == '.' || ch == '!' || ch == '?' || ch == ':' || ch == ';' || ch == ',') {
            if (!out.empty() && out.back() == ' ') out.pop_back();
            out.push_back(ch);
            out.push_back(' ');
        } else if (ch == '%') {
            push_space();
            out.append("percent");
        } else if (ch == '&') {
            push_space();
            out.append("and");
        } else if (ch == '=') {
            push_space();
            out.append("equals");
        } else if (ch == '\n' || ch == '\r' || ch == '\t' || ch == ' ') {
            push_space();
        } else if (ch == '-' || ch == '/') {
            push_space();
        }
        ++i;
    }

    while (!out.empty() && out.back() == ' ') out.pop_back();
    return out;
}

size_t RoboticTTS::estimate_phoneme_count(std::string_view text) {
    const std::string norm = normalize_text(text);
    std::vector<PhonemeToken> toks;
    text_to_phoneme_stream(norm, toks);
    return toks.size();
}

std::vector<int16_t> RoboticTTS::synthesize_to_pcm(std::string_view text) const {
    const std::string norm = normalize_text(text);
    if (norm.empty()) return {};
    bool has_alpha = false;
    for (char c : norm) {
        if (is_ascii_alpha(c)) {
            has_alpha = true;
            break;
        }
    }
    if (!has_alpha) return {};

    std::vector<PhonemeToken> toks;
    text_to_phoneme_stream(norm, toks);
    return synthesize_phonemes_klatt_robotic(toks);
}

void RoboticTTS::reset_stream_state_locked() {
    raw_stream_buf_.clear();
    clause_buf_.clear();
    in_code_fence_ = false;
    in_think_tag_ = false;
    in_tool_call_tag_ = false;
    in_tool_resp_tag_ = false;
}

void RoboticTTS::append_filtered_stream_locked(std::string_view token) {
    raw_stream_buf_.append(token);

    // Process buffer while avoiding splitting potential opening/closing tags across chunks
    size_t i = 0;
    const size_t n = raw_stream_buf_.size();
    while (i < n) {
        const std::string_view rem(raw_stream_buf_.data() + i, n - i);

        // Hold back partial fence or tag at tail so next token completes it cleanly
        if (rem.size() < 16) {
            const bool maybe_tag = (rem[0] == '<' && (
                std::string_view("<think>").starts_with(rem) ||
                std::string_view("</think>").starts_with(rem) ||
                std::string_view("<tool_call>").starts_with(rem) ||
                std::string_view("</tool_call>").starts_with(rem) ||
                std::string_view("<tool_response>").starts_with(rem) ||
                std::string_view("</tool_response>").starts_with(rem)));
            const bool maybe_fence = (rem[0] == '`' && rem.size() < 3);
            if (maybe_tag || maybe_fence) break;
        }

        if (rem.starts_with("```")) {
            if (!in_think_tag_ && !in_tool_call_tag_ && !in_tool_resp_tag_) {
                in_code_fence_ = !in_code_fence_;
                clause_buf_.push_back(' ');
            }
            i += 3;
            continue;
        }
        if (rem.starts_with("<think>")) {
            in_think_tag_ = true;
            i += 7;
            continue;
        }
        if (rem.starts_with("</think>")) {
            in_think_tag_ = false;
            i += 8;
            continue;
        }
        if (rem.starts_with("<tool_call>")) {
            in_tool_call_tag_ = true;
            i += 11;
            continue;
        }
        if (rem.starts_with("</tool_call>")) {
            in_tool_call_tag_ = false;
            i += 12;
            continue;
        }
        if (rem.starts_with("<tool_response>")) {
            in_tool_resp_tag_ = true;
            i += 15;
            continue;
        }
        if (rem.starts_with("</tool_response>")) {
            in_tool_resp_tag_ = false;
            i += 16;
            continue;
        }

        if (!in_code_fence_ && !in_think_tag_ && !in_tool_call_tag_ && !in_tool_resp_tag_) {
            clause_buf_.push_back(raw_stream_buf_[i]);
        }
        ++i;
    }

    if (i > 0) raw_stream_buf_.erase(0, i);
}

void RoboticTTS::enqueue_clause_locked(std::string clause) {
    if (!enabled_.load(std::memory_order_relaxed)) return;
    if (!is_likely_english(clause)) return;
    std::string norm = normalize_text(clause);
    bool has_alpha = false;
    for (char c : norm) {
        if (is_ascii_alpha(c)) {
            has_alpha = true;
            break;
        }
    }
    if (!has_alpha) return;

    if (queue_.size() >= kMaxQueuedClauses) {
        queue_.pop_front();
        ++stats_.clauses_dropped;
    }
    queue_.push_back(std::move(norm));
    ++stats_.clauses_enqueued;
    cv_.notify_one();
}

void RoboticTTS::extract_ready_clauses_locked(bool force_all) {
    size_t scan = 0;
    size_t words_since_start = 0;
    bool in_word = false;

    while (scan < clause_buf_.size()) {
        const char ch = clause_buf_[scan];
        const bool is_ws = (ch == ' ' || ch == '\t' || ch == '\r' || ch == '\n');
        if (!is_ws && !in_word) {
            in_word = true;
            ++words_since_start;
        } else if (is_ws) {
            in_word = false;
        }

        const bool hard_break = (ch == '.' || ch == '!' || ch == '?' || ch == ':' ||
                                 ch == ';' || ch == '\n');
        const bool soft_break = (ch == ',' && words_since_start >= 10);

        if (hard_break || soft_break) {
            std::string piece = clause_buf_.substr(0, scan + 1);
            clause_buf_.erase(0, scan + 1);
            scan = 0;
            words_since_start = 0;
            in_word = false;
            enqueue_clause_locked(std::move(piece));
            continue;
        }
        ++scan;
    }

    if (force_all && !clause_buf_.empty()) {
        std::string piece = std::move(clause_buf_);
        clause_buf_.clear();
        enqueue_clause_locked(std::move(piece));
    }
}

void RoboticTTS::feed_token(std::string_view token) {
    if (token.empty() || !enabled_.load(std::memory_order_relaxed)) return;
    std::lock_guard<std::mutex> lock(mutex_);
    append_filtered_stream_locked(token);
    extract_ready_clauses_locked(false);
}

void RoboticTTS::flush() {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!in_code_fence_ && !in_think_tag_ && !in_tool_call_tag_ && !in_tool_resp_tag_) {
        if (!raw_stream_buf_.empty()) {
            clause_buf_.append(raw_stream_buf_);
            raw_stream_buf_.clear();
        }
    } else {
        raw_stream_buf_.clear();
    }
    extract_ready_clauses_locked(true);
}

void RoboticTTS::reset_parser_state() {
    std::lock_guard<std::mutex> lock(mutex_);
    reset_stream_state_locked();
}

void RoboticTTS::stop_speaking() {
    epoch_.fetch_add(1, std::memory_order_acq_rel);
    {
        std::lock_guard<std::mutex> lock(mutex_);
        queue_.clear();
        reset_stream_state_locked();
    }
    signal_wake_pipe();
    cv_.notify_all();
    kill_active_player();
    speaking_.store(false, std::memory_order_relaxed);
    current_level_.store(0.0f, std::memory_order_relaxed);
    idle_cv_.notify_all();
}

void RoboticTTS::wait_idle(int timeout_ms) {
    std::unique_lock<std::mutex> lock(mutex_);
    idle_cv_.wait_for(lock, std::chrono::milliseconds(std::max(0, timeout_ms)), [this]() {
        return queue_.empty() && !busy_processing_.load(std::memory_order_acquire);
    });
}

void RoboticTTS::set_enabled(bool enabled) {
    const bool prev = enabled_.exchange(enabled, std::memory_order_acq_rel);
    if (prev && !enabled) {
        stop_speaking();
    }
}

void RoboticTTS::set_audio_output(bool allow_audio) {
    audio_output_.store(allow_audio, std::memory_order_release);
}

TTSStats RoboticTTS::stats() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return stats_;
}

void RoboticTTS::signal_wake_pipe() noexcept {
    if (wake_write_fd_ < 0) return;
    const uint8_t b = 1;
    while (::write(wake_write_fd_, &b, 1) < 0 && errno == EINTR) {}
}

void RoboticTTS::drain_wake_pipe() noexcept {
    if (wake_read_fd_ < 0) return;
    uint8_t buf[64];
    while (true) {
        const ssize_t n = ::read(wake_read_fd_, buf, sizeof(buf));
        if (n > 0) continue;
        if (n < 0 && errno == EINTR) continue;
        break;
    }
}

void RoboticTTS::kill_active_player() noexcept {
    signal_wake_pipe();
    int pid = -1;
    {
        std::unique_lock<std::mutex> plock(proc_mutex_);
        // Ensure worker is not currently inside poll() on active_fd_ before closing it.
        proc_cv_.wait(plock, [this]() { return !polling_fd_; });
        pid = active_pid_;
        if (active_fd_ >= 0) {
            ::close(active_fd_);
            active_fd_ = -1;
        }
        active_pid_ = -1;
    }
    if (pid > 0) {
        reap_player_pid(static_cast<pid_t>(pid), true);
    }
}

void RoboticTTS::emit_silent_level_envelope(const std::vector<int16_t>& pcm, uint64_t expected_epoch) {
    if (pcm.empty()) return;
    constexpr size_t kFrame = 441u; // 20 ms
    std::unique_lock<std::mutex> lock(mutex_);
    for (size_t off = 0; off < pcm.size(); off += kFrame) {
        if (stop_worker_.load(std::memory_order_relaxed) ||
            epoch_.load(std::memory_order_acquire) != expected_epoch) {
            break;
        }
        const size_t n = std::min(kFrame, pcm.size() - off);
        const float rms = compute_rms(pcm.data() + off, n);
        current_level_.store(rms, std::memory_order_relaxed);
        // Compact 1 ms cadence keeps silent envelope responsive and interruptible
        // without exceeding caller wait_idle() budgets.
        if (cv_.wait_for(lock, std::chrono::milliseconds(1), [this, expected_epoch]() {
                return stop_worker_.load(std::memory_order_relaxed) ||
                       epoch_.load(std::memory_order_acquire) != expected_epoch;
            })) {
            break;
        }
    }
    current_level_.store(0.0f, std::memory_order_relaxed);
}

void RoboticTTS::play_pcm_pipe(const std::vector<int16_t>& pcm, uint64_t expected_epoch) {
    if (pcm.empty()) return;

    const bool use_pw = player_is_pipewire_;
    const bool use_alsa = player_is_alsa_;
    if (player_path_.empty() || (!use_pw && !use_alsa)) {
        emit_silent_level_envelope(pcm, expected_epoch);
        return;
    }

    {
        std::lock_guard<std::mutex> lock(mutex_);
        stats_.using_pipewire = use_pw;
        stats_.using_alsa = use_alsa;
    }

    drain_wake_pipe();
    if (stop_worker_.load(std::memory_order_relaxed) ||
        epoch_.load(std::memory_order_acquire) != expected_epoch) {
        return;
    }

    int pipefd[2] = {-1, -1};
    if (::pipe2(pipefd, O_CLOEXEC) != 0) {
        emit_silent_level_envelope(pcm, expected_epoch);
        return;
    }

    const pid_t pid = ::fork();
    if (pid < 0) {
        ::close(pipefd[0]);
        ::close(pipefd[1]);
        emit_silent_level_envelope(pcm, expected_epoch);
        return;
    }

    if (pid == 0) {
        // Child process: redirect stdin from pipe, discard stdout/stderr
        ::dup2(pipefd[0], STDIN_FILENO);
        ::close(pipefd[0]);
        ::close(pipefd[1]);
        const int devnull = ::open("/dev/null", O_WRONLY);
        if (devnull >= 0) {
            ::dup2(devnull, STDOUT_FILENO);
            ::dup2(devnull, STDERR_FILENO);
            ::close(devnull);
        }
        if (use_pw) {
            char* const argv[] = {
                const_cast<char*>("pw-cat"),
                const_cast<char*>("--playback"),
                const_cast<char*>("--raw"),
                const_cast<char*>("--format=s16"),
                const_cast<char*>("--rate=22050"),
                const_cast<char*>("--channels=1"),
                const_cast<char*>("-"),
                nullptr
            };
            ::execv(player_path_.c_str(), argv);
        } else {
            char* const argv[] = {
                const_cast<char*>("aplay"),
                const_cast<char*>("-q"),
                const_cast<char*>("-f"),
                const_cast<char*>("S16_LE"),
                const_cast<char*>("-r"),
                const_cast<char*>("22050"),
                const_cast<char*>("-c"),
                const_cast<char*>("1"),
                const_cast<char*>("-"),
                nullptr
            };
            ::execv(player_path_.c_str(), argv);
        }
        _exit(127);
    }

    ::close(pipefd[0]);
    const int wfd = pipefd[1];
    const int flags = ::fcntl(wfd, F_GETFL, 0);
    if (flags >= 0) {
        ::fcntl(wfd, F_SETFL, flags | O_NONBLOCK);
    }
    bool cancelled_before_start = false;
    {
        std::lock_guard<std::mutex> plock(proc_mutex_);
        if (stop_worker_.load(std::memory_order_relaxed) ||
            epoch_.load(std::memory_order_acquire) != expected_epoch) {
            ::close(wfd);
            cancelled_before_start = true;
        } else {
            active_pid_ = static_cast<int>(pid);
            active_fd_ = wfd;
        }
    }
    if (cancelled_before_start) {
        reap_player_pid(pid, true);
        return;
    }

    // Stream 20 ms chunks so TUI mouth/eye equalizer animates smoothly in sync.
    // Guard every write under proc_mutex_ on an O_NONBLOCK pipe and wait via poll()
    // with the wake self-pipe so cancellations wake immediately with zero FD races.
    constexpr size_t kChunkSamples = 441u;
    size_t offset = 0;
    bool cancelled = false;
    while (offset < pcm.size()) {
        if (stop_worker_.load(std::memory_order_relaxed) ||
            epoch_.load(std::memory_order_acquire) != expected_epoch) {
            cancelled = true;
            break;
        }
        const size_t n = std::min(kChunkSamples, pcm.size() - offset);
        current_level_.store(compute_rms(pcm.data() + offset, n), std::memory_order_relaxed);

        const uint8_t* ptr = reinterpret_cast<const uint8_t*>(pcm.data() + offset);
        size_t bytes_left = n * sizeof(int16_t);
        bool write_ok = true;
        while (bytes_left > 0) {
            int fd_to_poll = -1;
            {
                std::lock_guard<std::mutex> plock(proc_mutex_);
                if (stop_worker_.load(std::memory_order_relaxed) ||
                    epoch_.load(std::memory_order_acquire) != expected_epoch ||
                    active_pid_ != static_cast<int>(pid) || active_fd_ < 0) {
                    cancelled = true;
                    write_ok = false;
                    break;
                }
                const ssize_t wr = ::write(active_fd_, ptr, bytes_left);
                if (wr > 0) {
                    ptr += wr;
                    bytes_left -= static_cast<size_t>(wr);
                    continue;
                }
                if (wr == 0) {
                    write_ok = false;
                    break;
                }
                if (errno == EINTR) continue;
                if (errno == EAGAIN || errno == EWOULDBLOCK) {
                    fd_to_poll = active_fd_;
                    polling_fd_ = true;
                } else {
                    write_ok = false;
                    break;
                }
            }
            if (fd_to_poll >= 0) {
                struct pollfd pfds[2]{};
                pfds[0].fd = fd_to_poll;
                pfds[0].events = POLLOUT;
                nfds_t nfds = 1;
                int timeout_ms = 50;
                if (wake_read_fd_ >= 0) {
                    pfds[1].fd = wake_read_fd_;
                    pfds[1].events = POLLIN;
                    nfds = 2;
                    timeout_ms = 250;
                }
                const int pr = ::poll(pfds, nfds, timeout_ms);
                {
                    std::lock_guard<std::mutex> plock(proc_mutex_);
                    polling_fd_ = false;
                }
                proc_cv_.notify_all();
                if (pr > 0 && nfds == 2 && (pfds[1].revents & POLLIN) != 0) {
                    drain_wake_pipe();
                }
                if (pr > 0 && (pfds[0].revents & (POLLERR | POLLHUP | POLLNVAL)) != 0) {
                    write_ok = false;
                    break;
                }
            }
        }
        if (!write_ok) break;
        offset += n;
    }

    // Close pipe write end so player receives EOF and can drain remaining audio.
    // Open pidfd (when supported) under proc_mutex_ so wait uses poll() with zero sleep loops.
    int pidfd = -1;
    {
        std::lock_guard<std::mutex> plock(proc_mutex_);
        if (active_pid_ == static_cast<int>(pid)) {
            if (active_fd_ >= 0) {
                ::close(active_fd_);
                active_fd_ = -1;
            }
            pidfd = try_pidfd_open(pid);
        }
    }

    // Wait cleanly for player exit (escalating immediately if cancelled).
    while (true) {
        int pid_to_kill = -1;
        {
            std::lock_guard<std::mutex> plock(proc_mutex_);
            if (active_pid_ != static_cast<int>(pid)) break;
            int status = 0;
            const pid_t r = ::waitpid(pid, &status, WNOHANG);
            if (r == pid || (r < 0 && errno != EINTR)) {
                active_pid_ = -1;
                break;
            }
            if (cancelled ||
                stop_worker_.load(std::memory_order_relaxed) ||
                epoch_.load(std::memory_order_acquire) != expected_epoch) {
                pid_to_kill = active_pid_;
                active_pid_ = -1;
            }
        }
        if (pid_to_kill > 0) {
            reap_player_pid(static_cast<pid_t>(pid_to_kill), true);
            break;
        }
        struct pollfd pfds[2]{};
        nfds_t nfds = 0;
        int timeout_ms = 20;
        if (pidfd >= 0) {
            pfds[nfds].fd = pidfd;
            pfds[nfds].events = POLLIN;
            ++nfds;
            timeout_ms = (wake_read_fd_ >= 0) ? -1 : 50;
        }
        if (wake_read_fd_ >= 0) {
            pfds[nfds].fd = wake_read_fd_;
            pfds[nfds].events = POLLIN;
            ++nfds;
        }
        if (nfds > 0) {
            const int pr = ::poll(pfds, nfds, timeout_ms);
            if (pr > 0 && wake_read_fd_ >= 0) {
                const auto& wpfd = pfds[nfds - 1];
                if (wpfd.fd == wake_read_fd_ && (wpfd.revents & POLLIN) != 0) {
                    drain_wake_pipe();
                }
            }
        } else {
            ::poll(nullptr, 0, 20);
        }
    }
    if (pidfd >= 0) ::close(pidfd);
    current_level_.store(0.0f, std::memory_order_relaxed);
}

void RoboticTTS::worker_loop() {
    // Block SIGPIPE only on this worker thread so broken audio pipe never crashes process
    sigset_t mask;
    sigemptyset(&mask);
    sigaddset(&mask, SIGPIPE);
    pthread_sigmask(SIG_BLOCK, &mask, nullptr);

    while (true) {
        std::string clause;
        uint64_t job_epoch = 0;
        {
            std::unique_lock<std::mutex> lock(mutex_);
            cv_.wait(lock, [this]() {
                return stop_worker_.load(std::memory_order_acquire) || !queue_.empty();
            });
            if (stop_worker_.load(std::memory_order_acquire)) {
                busy_processing_.store(false, std::memory_order_release);
                idle_cv_.notify_all();
                break;
            }
            clause = std::move(queue_.front());
            queue_.pop_front();
            job_epoch = epoch_.load(std::memory_order_acquire);
            busy_processing_.store(true, std::memory_order_release);
        }

        if (enabled_.load(std::memory_order_relaxed) &&
            epoch_.load(std::memory_order_acquire) == job_epoch) {
            speaking_.store(true, std::memory_order_relaxed);
            const auto t0 = std::chrono::steady_clock::now();
            std::vector<PhonemeToken> toks;
            text_to_phoneme_stream(clause, toks);
            std::vector<int16_t> pcm = synthesize_phonemes_klatt_robotic(toks);
            const double synth_ms =
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();

            {
                std::lock_guard<std::mutex> lock(mutex_);
                ++stats_.clauses_synthesized;
                stats_.samples_synthesized += pcm.size();
                stats_.last_synth_ms = synth_ms;
            }

            if (!pcm.empty() && epoch_.load(std::memory_order_acquire) == job_epoch &&
                enabled_.load(std::memory_order_relaxed)) {
                if (audio_output_.load(std::memory_order_relaxed)) {
                    play_pcm_pipe(pcm, job_epoch);
                } else {
                    emit_silent_level_envelope(pcm, job_epoch);
                }
            }
        }

        {
            std::lock_guard<std::mutex> lock(mutex_);
            if (queue_.empty()) {
                speaking_.store(false, std::memory_order_relaxed);
                current_level_.store(0.0f, std::memory_order_relaxed);
            }
            busy_processing_.store(false, std::memory_order_release);
        }
        idle_cv_.notify_all();
    }
}

} // namespace yaver::tts
