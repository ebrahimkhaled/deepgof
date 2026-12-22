// network.cpp -- see network.h
#include "network.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <sstream>
#include <stdexcept>
#include "bfnet.h"
#include "sha256.h"
#include "simd.h"

namespace dg {

void Net::shape(const Design&, const Fitted&, const Outcomes&, int, Work&, double*, double*) const {
  throw std::runtime_error("these networks do not tell where a misfit is");
}

// ---------------------------------------------------------------- EqNet
void EqBody::load(const Tensors& t, const std::string& prefix, int hidden, int layers) {
  trunk_.load(t, prefix, D_TOK, D_ROW, hidden, layers);
  const std::vector<float>& l = t.get(prefix + "lin.weight", hidden, hidden);
  lin_.assign(l.begin(), l.end());
}

void EqBody::pooled(const Design& d, const Fitted& f, Work& w, std::vector<double>& out) const {
  const int H = trunk_.hidden, D = trunk_.width, p = d.p;
  trunk_.forward(d.tok.data(), f.rowf.data(), d.n, p, w.h, w.trunk);
  std::vector<double> mx(2 * H, -std::numeric_limits<double>::infinity()), mean(2 * H, 0.0);
  for (int j = 0; j < p; ++j) {
    const double* sum = &w.trunk.sum[(std::size_t)j * D];
    for (int k = 0; k < H; ++k) {
      const double v[2] = {sum[k] / d.n, dot(&lin_[(std::size_t)k * H], sum, H) / std::sqrt((double)d.n)};
      for (int e = 0; e < 2; ++e) { double& m = mx[e * H + k]; m = std::max(m, v[e]); mean[e * H + k] += v[e] / p; }
    }
  }
  out.insert(out.end(), mx.begin(), mx.end());
  out.insert(out.end(), mean.begin(), mean.end());
}

EqNet::EqNet(const Tensors& t, const Config& c) {
  body_.load(t, "", c.hidden, c.layers);
  rho_.load(t, "rho", {4 * c.hidden + D_SET, c.head, c.head, 1});
}

// the outcome is in the row features of f
void EqNet::score(const Design& d, const Fitted& f, const Outcomes& y, Work& w, double* out, Detail*) const {
  if (y.count != 1) throw std::logic_error("EqNet takes one outcome vector at a time");
  std::vector<double> x;
  body_.pooled(d, f, w, x);
  x.insert(x.end(), d.sets.begin(), d.sets.end());
  out[0] = rho_(x)[0];
}

// ---------------------------------------------------------------- weight file
std::string Model::field(const std::string& key) const {
  for (const auto& f : header_) if (f.first == key) return f.second;
  throw std::runtime_error("weight file: no field '" + key + "' in the header");
}

Model::Model(const unsigned char* bytes, std::size_t len) {
  const std::string magic = "deepgof weights 1\n";
  if (len < magic.size() || std::memcmp(bytes, magic.data(), magic.size()) != 0)
    throw std::runtime_error("this is not a weight file of package deepgof");
  std::size_t pos = magic.size();
  struct Shape { std::string name; int rows, cols; };
  std::vector<Shape> shapes;
  for (;;) {
    std::size_t end = pos;
    while (end < len && bytes[end] != '\n') ++end;
    if (end == len) throw std::runtime_error("weight file: the header does not end");
    const std::string line(bytes + pos, bytes + end);
    pos = end + 1;
    if (line.empty()) break;
    const std::size_t colon = line.find(": ");
    if (colon == std::string::npos) throw std::runtime_error("weight file: cannot read the header line '" + line + "'");
    const std::string key = line.substr(0, colon), value = line.substr(colon + 2);
    if (key == "tensor") {
      std::istringstream in(value);
      Shape s;
      if (!(in >> s.name >> s.rows >> s.cols) || s.rows < 0 || s.cols < 0) throw std::runtime_error("weight file: bad tensor line");
      shapes.push_back(s);
    } else {
      header_.push_back(std::make_pair(key, value));
    }
  }
  if (Sha256::hex(bytes + pos, len - pos) != field("sha256"))
    throw std::runtime_error("weight file: the checksum is wrong, the file is damaged");

  cfg_.arch = field("architecture");
  cfg_.randomised = field("residual") == "randomised";
  std::istringstream in(field("config"));
  std::string item;
  while (in >> item) {
    const std::size_t eq = item.find('=');
    if (eq == std::string::npos) throw std::runtime_error("weight file: bad config entry '" + item + "'");
    const std::string key = item.substr(0, eq);
    const int value = std::stoi(item.substr(eq + 1));
    struct { const char* name; int* at; } known[] = {
      {"hidden", &cfg_.hidden}, {"layers", &cfg_.layers}, {"head", &cfg_.head}, {"h1", &cfg_.h1}, {"r1", &cfg_.r1},
      {"h0", &cfg_.h0}, {"r0", &cfg_.r0}, {"h2", &cfg_.h2}, {"r2", &cfg_.r2}, {"h3", &cfg_.h3}, {"r3", &cfg_.r3},
      {"hq", &cfg_.hq}, {"hv", &cfg_.hv}, {"lev", &cfg_.lev},
      {"joint", &cfg_.joint}, {"psi", &cfg_.psi}, {"mean", &cfg_.mean}, {"nodes", &cfg_.nodes}, {"nodes2", &cfg_.nodes2},
      {"sym", &cfg_.sym}, {"pw", &cfg_.pw}, {"pure", &cfg_.pure}, {"cut", &cfg_.cut}, {"emb", &cfg_.emb}, {"eq", &cfg_.eq}};
    bool found = false;
    for (auto& k : known) if (key == k.name) { *k.at = value; found = true; }
    if (!found) throw std::runtime_error("weight file: unknown config entry '" + key + "'");
  }
  std::istringstream range(field("clip"));
  if (!(range >> cfg_.least_rows >> cfg_.most_rows >> cfg_.most_columns)) throw std::runtime_error("weight file: bad field 'clip'");
  cfg_.steps = std::stoi(field("steps"));
  const std::string combine = field("combine");
  if (combine != "mean" && combine != "lme") throw std::runtime_error("weight file: bad field 'combine'");
  cfg_.average_exp = combine == "lme";

  const int count = std::stoi(field("networks"));
  const std::string numbers = field("numbers");
  if (numbers != "float32" && numbers != "int16") throw std::runtime_error("weight file: bad field 'numbers'");
  const bool scaled = numbers == "int16";
  // a vector counts as one row
  const auto rows = [](const Shape& s) { return (std::size_t)(s.cols ? s.rows : 1); };
  const auto cols = [](const Shape& s) { return (std::size_t)(s.cols ? s.cols : s.rows); };
  std::size_t per = 0;
  for (const Shape& s : shapes) per += rows(s) * (scaled ? 4 + 2 * cols(s) : 4 * cols(s));
  if (count < 1 || len - pos != per * count) throw std::runtime_error("weight file: wrong number of weights");
  const unsigned char* b = bytes + pos;
  const auto next_float = [&b] {
    const std::uint32_t u = (std::uint32_t)b[0] | (std::uint32_t)b[1] << 8 | (std::uint32_t)b[2] << 16 | (std::uint32_t)b[3] << 24;
    float x;
    std::memcpy(&x, &u, 4);
    b += 4;
    return x;
  };
  for (int i = 0; i < count; ++i) {
    Tensors t;
    for (const Shape& s : shapes) {
      std::vector<float> v(rows(s) * cols(s)), scale(scaled ? rows(s) : 0);
      for (float& x : scale) x = next_float();
      for (std::size_t k = 0; k < v.size(); ++k) {
        if (!scaled) { v[k] = next_float(); continue; }
        const int u = b[0] | b[1] << 8, value = u < 32768 ? u : u - 65536;
        v[k] = (float)(value * (scale[k / cols(s)] / 32767.0));
        b += 2;
      }
      t.add(s.name, s.rows, s.cols, v);
    }
    if (cfg_.arch == "eqnet") nets_.push_back(std::unique_ptr<Net>(new EqNet(t, cfg_)));
    else if (cfg_.arch == "bfnet") nets_.push_back(std::unique_ptr<Net>(new BFNet(t, cfg_)));
    else throw std::runtime_error("weight file: unknown architecture '" + cfg_.arch + "'");
    if (!t.unread().empty()) throw std::runtime_error("weight file: the package has no use for " + t.unread());
  }
}

}  // namespace dg
