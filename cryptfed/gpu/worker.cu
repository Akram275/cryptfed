// CrypTFed GPU worker: evaluates compiled CKKS aggregation graphs with FIDESlib.
//
// The Python side (cryptfed/compiler/gpu.py) starts one worker per CKKS context
// and drives it over stdin. The worker reads the context, public key and
// evaluation keys that the pip OpenFHE build serialized, keeps every value of
// the graph on the GPU, and writes back the ciphertexts it is asked for. The two
// OpenFHE builds (pip and FIDESlib's) never share a process; they exchange
// OpenFHE's binary serialization, which both read.
//
// Protocol: one command per line on stdin, answers on stdout (anything else the
// libraries print goes to stderr). Only `context`, `sync` and `save` answer, with
// one line, "ok ..." or "err <message>". After an error the worker skips every
// command up to the next one that answers, which reports the first error.
//
//   context <dir> <slots> <device>   cc.bin, pk.bin, mult.bin, auto.bin in <dir>
//   load <id> <file>                 a serialized ciphertext, moved to the GPU
//   vec <id> <file>                  <slots> float64 values (a plaintext vector)
//   add <d> <a> <b> | addc <d> <a> <c> | addv <d> <a> <vec>
//   mul <d> <a> <b> | mulc <d> <a> <c> | mulv <d> <a> <vec>
//   neg <d> <a>                      without a level (limb-wise times -1)
//   sum <d> <a> <n>                  every slot = sum of the first n (n a power of 2)
//   cheb <d> <a> <lo> <hi> <k> c...  OpenFHE convention: c0/2 + sum c_i T_i
//   free <a> | save <a> <file> | sync | quit

#include <fideslib.hpp>
#include <CKKS/Ciphertext.cuh>
#include <CKKS/Context.cuh>
#include <CKKS/RNSPoly.cuh>
#include <CKKS/openfhe-interface/RawCiphertext.cuh>
#include <cuda_runtime.h>

#include "openfhe.h"
#include "ciphertext-ser.h"
#include "cryptocontext-ser.h"
#include "key/key-ser.h"
#include "scheme/ckksrns/ckksrns-ser.h"

#include <cstdint>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <map>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

#include <unistd.h>

using namespace fideslib;
using LCt = lbcrypto::Ciphertext<lbcrypto::DCRTPoly>;
using Ct  = Ciphertext<DCRTPoly>;

namespace {

CryptoContext<DCRTPoly> ctx;
LCt templ;                                                  // shape for ciphertexts written back
int slots = 0;
std::unordered_map<int64_t, Ct> cts;
std::unordered_map<int64_t, std::vector<double>> vecs;
std::map<std::tuple<int64_t, size_t, size_t>, Plaintext> encoded;   // (vec, level, scale degree)

Ct& get(int64_t id) {
	auto it = cts.find(id);
	if (it == cts.end()) throw std::runtime_error("unknown value " + std::to_string(id));
	return it->second;
}

void open_context(const std::string& dir, int n, int device) {
	{
		// FIDESlib reads its device settings next to the context; the rotations are
		// the ones OpenFHE's EvalSumKeyGen made keys for (powers of two).
		std::ofstream dev(dir + "/cc.bin.dev");
		dev << "1 { " << device << " }\nAutoLoadCiphertexts: 1\nAutoLoadPlaintexts: 1\nRotationIndexes: { ";
		for (int s = 1; s < n; s *= 2) dev << s << " ";
		dev << "}\nKeyDist: 1\nBootstrapSlots: { }\n";
	}
	if (!Serial::DeserializeFromFile(dir + "/cc.bin", ctx, BINARY)) throw std::runtime_error("cannot read the context");
	PublicKey<DCRTPoly> pk;
	if (!Serial::DeserializeFromFile(dir + "/pk.bin", pk, BINARY)) throw std::runtime_error("cannot read the public key");
	std::ifstream mult(dir + "/mult.bin", std::ios::binary), rot(dir + "/auto.bin", std::ios::binary);
	if (!lbcrypto::CryptoContextImpl<lbcrypto::DCRTPoly>::DeserializeEvalMultKey(mult, lbcrypto::SerType::BINARY))
		throw std::runtime_error("cannot read the relinearization key");
	if (!lbcrypto::CryptoContextImpl<lbcrypto::DCRTPoly>::DeserializeEvalAutomorphismKey(rot, lbcrypto::SerType::BINARY))
		throw std::runtime_error("cannot read the rotation keys");
	ctx->LoadContext(pk);
	slots = n;
}

void load(int64_t id, const std::string& file) {
	LCt c;
	if (!lbcrypto::Serial::DeserializeFromFile(file, c, lbcrypto::SerType::BINARY))
		throw std::runtime_error("cannot read ciphertext " + file);
	if (!templ || c->GetElements()[0].GetNumOfElements() > templ->GetElements()[0].GetNumOfElements()) templ = c;
	Ct r = std::make_shared<CiphertextImpl<DCRTPoly>>(CryptoContext<DCRTPoly>(ctx));
	r->cpu = std::make_any<LCt>(c);
	ctx->LoadCiphertext(r);
	cts[id] = r;
}

void read_vec(int64_t id, const std::string& file) {
	std::ifstream in(file, std::ios::binary);
	std::vector<double> v(slots);
	if (!in.read(reinterpret_cast<char*>(v.data()), sizeof(double) * slots)) throw std::runtime_error("cannot read " + file);
	vecs[id] = std::move(v);
}

// A plaintext vector encoded at the ciphertext's level; FLEXIBLEAUTO rescales a
// ciphertext of scale degree 2 before it meets a plaintext.
Plaintext& plaintext(int64_t id, const Ct& ct) {
	size_t level = ct->GetLevel() + (ct->GetNoiseScaleDeg() > 1 ? 1 : 0);
	auto key = std::make_tuple(id, level, size_t{1});
	auto it = encoded.find(key);
	if (it != encoded.end()) return it->second;
	auto v = vecs.find(id);
	if (v == vecs.end()) throw std::runtime_error("unknown vector " + std::to_string(id));
	Plaintext pt = ctx->MakeCKKSPackedPlaintext(v->second, 1, level);
	ctx->LoadPlaintext(pt);
	return encoded.emplace(key, pt).first->second;
}

// -a without a level: both polynomials times q_i - 1 limb-wise.
Ct negate(const Ct& a) {
	ctx->LoadCiphertext(const_cast<Ct&>(a));
	Ct r = std::make_shared<CiphertextImpl<DCRTPoly>>(*a);
	auto g = std::static_pointer_cast<FIDESlib::CKKS::Ciphertext>(ctx->GetDeviceCiphertext(r->gpu));
	std::vector<uint64_t> residues(g->getLevel() + 1);
	for (size_t i = 0; i < residues.size(); ++i) residues[i] = g->cc.prime[i].p - 1;
	g->c0.multScalar(residues);
	g->c1.multScalar(residues);
	return r;
}

Ct slot_sum(const Ct& a, int n) {
	Ct acc = a;
	for (int k = 1; k < n; k *= 2) acc = ctx->EvalAdd(acc, ctx->EvalRotate(acc, k));
	return acc;
}

void save(int64_t id, const std::string& file) {
	Ct& c = get(id);
	auto g = std::static_pointer_cast<FIDESlib::CKKS::Ciphertext>(ctx->GetDeviceCiphertext(c->gpu));
	FIDESlib::CKKS::RawCipherText raw;
	g->store(raw);
	LCt out = std::make_shared<lbcrypto::CiphertextImpl<lbcrypto::DCRTPoly>>(*templ);
	FIDESlib::CKKS::GetOpenFHECipherText(out, raw);
	if (!lbcrypto::Serial::SerializeToFile(file, out, lbcrypto::SerType::BINARY))
		throw std::runtime_error("cannot write " + file);
}

void run(const std::string& op, std::istringstream& in) {
	int64_t d, a, b;
	if (op == "load" || op == "vec") {
		std::string file;
		in >> d >> file;
		if (op == "load") load(d, file);
		else read_vec(d, file);
	} else if (op == "add" || op == "mul") {
		in >> d >> a >> b;
		cts[d] = op == "add" ? ctx->EvalAdd(get(a), get(b)) : ctx->EvalMult(get(a), get(b));
	} else if (op == "addc" || op == "mulc") {
		double c;
		in >> d >> a >> c;
		cts[d] = op == "addc" ? ctx->EvalAdd(get(a), c) : ctx->EvalMult(get(a), c);
	} else if (op == "addv" || op == "mulv") {
		in >> d >> a >> b;
		Ct& x = get(a);
		cts[d] = op == "addv" ? ctx->EvalAdd(x, plaintext(b, x)) : ctx->EvalMult(x, plaintext(b, x));
	} else if (op == "neg") {
		in >> d >> a;
		cts[d] = negate(get(a));
	} else if (op == "sum") {
		int n;
		in >> d >> a >> n;
		cts[d] = slot_sum(get(a), n);
	} else if (op == "cheb") {
		double lo, hi;
		size_t k;
		in >> d >> a >> lo >> hi >> k;
		std::vector<double> coeffs(k);
		for (auto& c : coeffs) in >> c;
		Ct x = get(a);
		if (lo != -1.0 || hi != 1.0) {
			// Map [lo, hi] onto [-1, 1] here: FIDESlib 2.1.3 evaluates series on an
			// interval not centred on 0 wrongly. One scalar product, the level
			// OpenFHE also spends on the map.
			x = ctx->EvalAdd(ctx->EvalMult(x, 2.0 / (hi - lo)), -(hi + lo) / (hi - lo));
		}
		cts[d] = ctx->EvalChebyshevSeries(x, coeffs, -1.0, 1.0);
	} else if (op == "free") {
		in >> a;
		cts.erase(a);
	} else {
		throw std::runtime_error("unknown command " + op);
	}
	if (in.fail()) throw std::runtime_error("malformed command " + op);
}

}  // namespace

int main() {
	// Answers go to a private copy of stdout; FIDESlib prints to stdout, which now
	// goes to stderr with every other message.
	FILE* answer = fdopen(dup(1), "w");
	dup2(2, 1);
	std::string line, error;
	while (std::getline(std::cin, line)) {
		std::istringstream in(line);
		std::string op;
		in >> op;
		if (op.empty()) continue;
		if (op == "quit") break;
		const bool answers = op == "context" || op == "sync" || op == "save";
		try {
			if (error.empty()) {
				if (op == "context") {
					std::string dir;
					int n, device;
					in >> dir >> n >> device;
					open_context(dir, n, device);
				} else if (op == "save") {
					int64_t a;
					std::string file;
					in >> a >> file;
					cudaDeviceSynchronize();
					save(a, file);
				} else if (op == "sync") {
					cudaDeviceSynchronize();
				} else {
					run(op, in);
				}
			}
		} catch (const std::exception& e) {
			if (error.empty()) error = op + ": " + e.what();
		}
		if (answers) {
			if (error.empty()) std::fputs("ok\n", answer);
			else std::fprintf(answer, "err %s\n", error.c_str());
			std::fflush(answer);
			error.clear();
		}
	}
	return 0;
}
