// benchmarks/synthetic/graphgen/src/graphgen_toy.cpp
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

static std::vector<std::string> split_csv(const char* s) {
  std::vector<std::string> out;
  if (!s) return out;
  std::string cur;
  for (const char* p = s; *p; ++p) {
    if (*p == ',') {
      if (!cur.empty()) out.push_back(cur);
      cur.clear();
    } else if (*p != ' ' && *p != '\t' && *p != '\n' && *p != '\r') {
      cur.push_back(*p);
    }
  }
  if (!cur.empty()) out.push_back(cur);
  return out;
}

static bool want_key(const std::vector<std::string>& keys, const std::string& k) {
  for (const auto& x : keys)
    if (x == k) return true;
  return false;
}

static void die(const char* msg) {
  std::fprintf(stderr, "[graphgen_toy FAIL] %s\n", msg);
  std::exit(2);
}

static int parse_int_arg(int argc, char** argv, const char* name, int def) {
  for (int i = 1; i + 1 < argc; ++i) {
    if (std::strcmp(argv[i], name) == 0) return std::atoi(argv[i + 1]);
  }
  return def;
}

static std::string parse_str_arg(int argc, char** argv, const char* name, const char* def) {
  for (int i = 1; i + 1 < argc; ++i) {
    if (std::strcmp(argv[i], name) == 0) return std::string(argv[i + 1]);
  }
  return std::string(def);
}

// Stage 6.1: graph file contains {"kernels": K}
static int read_K_json(const std::string& path) {
  FILE* f = std::fopen(path.c_str(), "rb");
  if (!f) die("cannot open graph file");
  std::fseek(f, 0, SEEK_END);
  long sz = std::ftell(f);
  std::fseek(f, 0, SEEK_SET);
  if (sz <= 0) { std::fclose(f); die("empty graph file"); }

  std::string s;
  s.resize((size_t)sz);
  if (std::fread(s.data(), 1, (size_t)sz, f) != (size_t)sz) {
    std::fclose(f);
    die("failed to read graph file");
  }
  std::fclose(f);

  const std::string key = "\"kernels\"";
  size_t p = s.find(key);
  if (p == std::string::npos) die("graph json missing \"kernels\"");
  p = s.find(':', p + key.size());
  if (p == std::string::npos) die("graph json malformed (no ':' after kernels)");
  p++;

  while (p < s.size() && (s[p] == ' ' || s[p] == '\t' || s[p] == '\n' || s[p] == '\r')) p++;
  if (p >= s.size() || (s[p] < '0' || s[p] > '9')) die("graph json malformed (kernels not an int)");

  int K = 0;
  while (p < s.size() && (s[p] >= '0' && s[p] <= '9')) {
    K = K * 10 + (s[p] - '0');
    p++;
  }
  if (K <= 0) die("kernels must be > 0");
  return K;
}

int main(int argc, char** argv) {
  const std::string graph_path = parse_str_arg(argc, argv, "--graph", "graphs/g1_chain.json");
  const int bytes = parse_int_arg(argc, argv, "--bytes", 1024);
  const int num_buf = parse_int_arg(argc, argv, "--num-buf", 64);

  // METRICS controls what TIME keys to print.
  // If unset/empty, print everything (debug-friendly default).
  const char* metrics_env = std::getenv("METRICS");
  auto want = split_csv(metrics_env);

  // Optional: used only if you enable runner mode "first_n" and ask for krest.
  // If unset, krest will include nothing beyond cap (cap = very large).
  int max_kernels_cap = 0;
  if (const char* cap_env = std::getenv("MAX_KERNELS")) {
    max_kernels_cap = std::atoi(cap_env);
    if (max_kernels_cap < 0) max_kernels_cap = 0;
  }

  if (bytes <= 0 || num_buf <= 0) die("bytes and num-buf must be > 0");

  const int K = read_K_json(graph_path);
  const size_t total_bytes = (size_t)bytes * (size_t)num_buf;

  // Host slab, mapped as a single contiguous region.
  std::vector<uint8_t> H(total_bytes, 1);
  uint8_t* h = H.data();

  // Warmup inside source
  {
    int x = 1;
    #pragma omp target map(tofrom:x)
    { x += 1; }
    if (x != 2) die("warmup failed");
  }

  // Snapshot a few host bytes that must change (post-offload)
  const size_t idx0 = 0;
  const size_t idx1 = (total_bytes > 1) ? (total_bytes / 2) : 0;
  const size_t idx2 = (total_bytes > 2) ? (total_bytes - 1) : 0;

  const uint8_t pre0 = h[idx0];
  const uint8_t pre1 = h[idx1];
  const uint8_t pre2 = h[idx2];

  double enter = 0.0, exit = 0.0, td = 0.0;
  std::vector<double> kt((size_t)K, 0.0);

  auto td0 = std::chrono::steady_clock::now();

  // ENTER: allocation + H2D
  auto e0 = std::chrono::steady_clock::now();
  #pragma omp target enter data map(to: h[0:total_bytes])
  auto e1 = std::chrono::steady_clock::now();
  enter = std::chrono::duration<double>(e1 - e0).count();

  // K kernels inside mapped region: NO map clauses
  for (int k = 0; k < K; ++k) {
    auto k0 = std::chrono::steady_clock::now();

    #pragma omp target
    {
      // Minimal deterministic write pattern.
      for (int i = 0; i < num_buf; ++i) {
        size_t base = (size_t)i * (size_t)bytes;
        size_t off  = (size_t)((k * 17) % bytes);
        size_t idx  = base + off;
        h[idx] = (uint8_t)(h[idx] + 1);
      }

      // Also touch three global indices so the host-side check is robust.
      h[0] = (uint8_t)(h[0] + 1);
      if (total_bytes > 1) h[total_bytes / 2] = (uint8_t)(h[total_bytes / 2] + 1);
      if (total_bytes > 2) h[total_bytes - 1] = (uint8_t)(h[total_bytes - 1] + 1);
    }

    auto k1 = std::chrono::steady_clock::now();
    kt[(size_t)k] = std::chrono::duration<double>(k1 - k0).count();
  }

  // EXIT: D2H + deallocation
  auto x0 = std::chrono::steady_clock::now();
  #pragma omp target exit data map(from: h[0:total_bytes])
  auto x1 = std::chrono::steady_clock::now();
  exit = std::chrono::duration<double>(x1 - x0).count();

  auto td1 = std::chrono::steady_clock::now();
  td = std::chrono::duration<double>(td1 - td0).count();

  // Host-side correctness check: those bytes must have changed.
  const bool changed = (h[idx0] != pre0) || (h[idx1] != pre1) || (h[idx2] != pre2);
  if (!changed) die("host slab did not change (unexpected)");

  // Aggregate kernel metrics
  double kern = 0.0;
  for (double x : kt) kern += x;

  // Optional: sum of kernels beyond cap (used only if you request TIME krest)
  double krest = 0.0;
  if (max_kernels_cap > 0 && max_kernels_cap < K) {
    for (int k = max_kernels_cap; k < K; ++k) krest += kt[(size_t)k];
  }

  // Emit metrics (honor METRICS; if empty, print everything)
  const bool all = want.empty();

  if (all || want_key(want, "enter"))
    std::printf("TIME enter=%.9f\n", enter);

  // Per-kernel times only if requested (or in "all" mode)
  if (all) {
    for (int k = 0; k < K; ++k)
      std::printf("TIME k%d=%.9f\n", k, kt[(size_t)k]);
  } else {
    for (int k = 0; k < K; ++k) {
      std::string key = "k" + std::to_string(k);
      if (want_key(want, key))
        std::printf("TIME %s=%.9f\n", key.c_str(), kt[(size_t)k]);
    }
  }

  if (all || want_key(want, "kern"))
    std::printf("TIME kern=%.9f\n", kern);

  if (all || want_key(want, "krest"))
    std::printf("TIME krest=%.9f\n", krest);

  if (all || want_key(want, "exit"))
    std::printf("TIME exit=%.9f\n", exit);

  if (all || want_key(want, "td"))
    std::printf("TIME td=%.9f\n", td);

  return 0;
}