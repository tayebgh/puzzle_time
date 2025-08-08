#ifndef CRYPTO_CUH
#define CRYPTO_CUH

#include <cuda_runtime.h>
#include <stdint.h>

// SHA-256 constants
static const uint32_t k[64] = {
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2
};

// SHA-256 utility functions
__device__ __host__ __forceinline__ uint32_t rotr(uint32_t x, uint32_t n) {
    return (x >> n) | (x << (32 - n));
}

__device__ __host__ __forceinline__ uint32_t choose(uint32_t e, uint32_t f, uint32_t g) {
    return (e & f) ^ (~e & g);
}

__device__ __host__ __forceinline__ uint32_t majority(uint32_t a, uint32_t b, uint32_t c) {
    return (a & b) ^ (a & c) ^ (b & c);
}

__device__ __host__ __forceinline__ uint32_t sig0(uint32_t x) {
    return rotr(x, 2) ^ rotr(x, 13) ^ rotr(x, 22);
}

__device__ __host__ __forceinline__ uint32_t sig1(uint32_t x) {
    return rotr(x, 6) ^ rotr(x, 11) ^ rotr(x, 25);
}

__device__ __host__ __forceinline__ uint32_t lsig0(uint32_t x) {
    return rotr(x, 7) ^ rotr(x, 18) ^ (x >> 3);
}

__device__ __host__ __forceinline__ uint32_t lsig1(uint32_t x) {
    return rotr(x, 17) ^ rotr(x, 19) ^ (x >> 10);
}

// SHA-256 main transform function
__device__ __host__ void sha256_transform(uint32_t state[8], const uint8_t block[64]) {
    uint32_t w[64];
    for (int i = 0; i < 16; ++i) {
        w[i] = (uint32_t)block[i * 4] << 24 | (uint32_t)block[i * 4 + 1] << 16 | (uint32_t)block[i * 4 + 2] << 8 | (uint32_t)block[i * 4 + 3];
    }

    for (int i = 16; i < 64; ++i) {
        w[i] = lsig1(w[i - 2]) + w[i - 7] + lsig0(w[i - 15]) + w[i - 16];
    }

    uint32_t a = state[0];
    uint32_t b = state[1];
    uint32_t c = state[2];
    uint32_t d = state[3];
    uint32_t e = state[4];
    uint32_t f = state[5];
    uint32_t g = state[6];
    uint32_t h = state[7];

    for (int i = 0; i < 64; ++i) {
        uint32_t t1 = h + sig1(e) + choose(e, f, g) + k[i] + w[i];
        uint32_t t2 = sig0(a) + majority(a, b, c);
        h = g;
        g = f;
        f = e;
        e = d + t1;
        d = c;
        c = b;
        b = a;
        a = t1 + t2;
    }

    state[0] += a;
    state[1] += b;
    state[2] += c;
    state[3] += d;
    state[4] += e;
    state[5] += f;
    state[6] += g;
    state[7] += h;
}

// SHA-256 main function
__device__ __host__ void sha256(uint8_t *hash, const uint8_t *data, size_t len) {
    uint32_t state[8] = {
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
        0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19
    };

    uint8_t block[64];
    size_t offset = 0;

    while (offset + 64 <= len) {
        sha256_transform(state, data + offset);
        offset += 64;
    }

    size_t remaining = len - offset;
    for(size_t i = 0; i < remaining; ++i) {
        block[i] = data[offset + i];
    }

    block[remaining] = 0x80;

    if (remaining + 9 > 64) {
        for(size_t i = remaining + 1; i < 64; ++i) {
            block[i] = 0;
        }
        sha256_transform(state, block);
        for(size_t i = 0; i < 56; ++i) {
            block[i] = 0;
        }
    } else {
        for(size_t i = remaining + 1; i < 56; ++i) {
            block[i] = 0;
        }
    }

    uint64_t bit_len = len * 8;
    for (int i = 0; i < 8; ++i) {
        block[56 + i] = (uint8_t)(bit_len >> (56 - i * 8));
    }

    sha256_transform(state, block);

    for (int i = 0; i < 8; ++i) {
        hash[i * 4 + 0] = (state[i] >> 24) & 0xff;
        hash[i * 4 + 1] = (state[i] >> 16) & 0xff;
        hash[i * 4 + 2] = (state[i] >> 8) & 0xff;
        hash[i * 4 + 3] = (state[i] >> 0) & 0xff;
    }
}

// RIPEMD-160 implementation
__device__ __host__ __forceinline__ uint32_t f_ripemd(int i, uint32_t x, uint32_t y, uint32_t z) {
    if (i < 16) return x ^ y ^ z;
    if (i < 32) return (x & y) | (~x & z);
    if (i < 48) return (x | ~y) ^ z;
    if (i < 64) return (x & z) | (y & ~z);
    return x ^ (y | ~z);
}

__device__ __host__ void ripemd160(uint8_t* hash, const uint8_t* data, size_t len);
static __device__ __host__ void ripemd160_transform(uint32_t* state, const uint32_t* x);

#define ROTL(x, n) (((x) << (n)) | ((x) >> (32 - (n))))

#define F1(x, y, z) ((x) ^ (y) ^ (z))
#define F2(x, y, z) (((x) & (y)) | (~(x) & (z)))
#define F3(x, y, z) (((x) | ~(y)) ^ (z))
#define F4(x, y, z) (((x) & (z)) | ((y) & ~(z)))
#define F5(x, y, z) ((x) ^ ((y) | ~(z)))

#define R1(a, b, c, d, e, x, s) (a) = ROTL(((a) + F1((b), (c), (d)) + (x)), (s)) + (e); (c) = ROTL((c), 10)
#define R2(a, b, c, d, e, x, s) (a) = ROTL(((a) + F2((b), (c), (d)) + (x) + 0x5a827999), (s)) + (e); (c) = ROTL((c), 10)
#define R3(a, b, c, d, e, x, s) (a) = ROTL(((a) + F3((b), (c), (d)) + (x) + 0x6ed9eba1), (s)) + (e); (c) = ROTL((c), 10)
#define R4(a, b, c, d, e, x, s) (a) = ROTL(((a) + F4((b), (c), (d)) + (x) + 0x8f1bbcdc), (s)) + (e); (c) = ROTL((c), 10)
#define R5(a, b, c, d, e, x, s) (a) = ROTL(((a) + F5((b), (c), (d)) + (x) + 0xa953fd4e), (s)) + (e); (c) = ROTL((c), 10)

#define S1(a, b, c, d, e, x, s) (a) = ROTL(((a) + F5((b), (c), (d)) + (x) + 0x50a28be6), (s)) + (e); (c) = ROTL((c), 10)
#define S2(a, b, c, d, e, x, s) (a) = ROTL(((a) + F4((b), (c), (d)) + (x) + 0x5c4dd124), (s)) + (e); (c) = ROTL((c), 10)
#define S3(a, b, c, d, e, x, s) (a) = ROTL(((a) + F3((b), (c), (d)) + (x) + 0x6d703ef3), (s)) + (e); (c) = ROTL((c), 10)
#define S4(a, b, c, d, e, x, s) (a) = ROTL(((a) + F2((b), (c), (d)) + (x) + 0x7a6d76e9), (s)) + (e); (c) = ROTL((c), 10)
#define S5(a, b, c, d, e, x, s) (a) = ROTL(((a) + F1((b), (c), (d)) + (x)), (s)) + (e); (c) = ROTL((c), 10)

__device__ __host__ void ripemd160(uint8_t* hash, const uint8_t* data, size_t len)
{
	uint32_t state[5] = {0x67452301, 0xefcdab89, 0x98badcfe, 0x10325476, 0xc3d2e1f0};
	uint32_t x[16];
	size_t i;
	for (i = 0; len - i >= 64; i += 64) {
		for (int j = 0; j < 16; j++)
			x[j] = data[i + j * 4] | (data[i + j * 4 + 1] << 8) | (data[i + j * 4 + 2] << 16) | (data[i + j * 4 + 3] << 24);
		ripemd160_transform(state, x);
	}
	uint8_t
	buffer[64];
	for (int j = 0; j < i; j++)
		buffer[j] = data[i+j];
	buffer[len - i] = 0x80;
	for (int j = len - i + 1; j < 64; j++)
		buffer[j] = 0;
	if (len - i >= 56) {
		for (int j = 0; j < 16; j++)
			x[j] = buffer[j * 4] | (buffer[j * 4 + 1] << 8) | (buffer[j * 4 + 2] << 16) | (buffer[j * 4 + 3] << 24);
		ripemd160_transform(state, x);
		for (int j = 0; j < 14; j++)
			x[j] = 0;
	} else {
		for (int j = 0; j < 14; j++)
			x[j] = buffer[j*4] | (buffer[j*4+1] << 8) | (buffer[j*4+2] << 16) | (buffer[j*4+3] << 24);
	}
	x[14] = (uint32_t)(len << 3);
	x[15] = (uint32_t)(len >> 29);
	ripemd160_transform(state, x);
	for (i = 0; i < 5; i++) {
		hash[i * 4] = state[i] & 0xff;
		hash[i * 4 + 1] = (state[i] >> 8) & 0xff;
		hash[i * 4 + 2] = (state[i] >> 16) & 0xff;
		hash[i * 4 + 3] = (state[i] >> 24) & 0xff;
	}
}

static __device__ __host__ void ripemd160_transform(uint32_t* state, const uint32_t* x)
{
	uint32_t a = state[0], b = state[1], c = state[2], d = state[3], e = state[4];
	uint32_t aa = a, bb = b, cc = c, dd = d, ee = e;
	R1(a, b, c, d, e, x[0], 11); R1(d, e, a, b, c, x[1], 14); R1(c, d, e, a, b, x[2], 15); R1(b, c, d, e, a, x[3], 12);
	R1(a, b, c, d, e, x[4], 5); R1(d, e, a, b, c, x[5], 8); R1(c, d, e, a, b, x[6], 7); R1(b, c, d, e, a, x[7], 9);
	R1(a, b, c, d, e, x[8], 11); R1(d, e, a, b, c, x[9], 13); R1(c, d, e, a, b, x[10], 14); R1(b, c, d, e, a, x[11], 15);
	R1(a, b, c, d, e, x[12], 6); R1(d, e, a, b, c, x[13], 7); R1(c, d, e, a, b, x[14], 9); R1(b, c, d, e, a, x[15], 8);

	R2(a, b, c, d, e, x[7], 7); R2(d, e, a, b, c, x[4], 6); R2(c, d, e, a, b, x[13], 8); R2(b, c, d, e, a, x[1], 13);
	R2(a, b, c, d, e, x[10], 11); R2(d, e, a, b, c, x[6], 9); R2(c, d, e, a, b, x[15], 7); R2(b, c, d, e, a, x[3], 15);
	R2(a, b, c, d, e, x[12], 7); R2(d, e, a, b, c, x[0], 12); R2(c, d, e, a, b, x[9], 15); R2(b, c, d, e, a, x[5], 9);
	R2(a, b, c, d, e, x[2], 11); R2(d, e, a, b, c, x[14], 7); R2(c, d, e, a, b, x[11], 13); R2(b, c, d, e, a, x[8], 12);

	R3(a, b, c, d, e, x[3], 11); R3(d, e, a, b, c, x[10], 13); R3(c, d, e, a, b, x[14], 6); R3(b, c, d, e, a, x[4], 7);
	R3(a, b, c, d, e, x[9], 14); R3(d, e, a, b, c, x[15], 9); R3(c, d, e, a, b, x[8], 13); R3(b, c, d, e, a, x[1], 15);
	R3(a, b, c, d, e, x[2], 14); R3(d, e, a, b, c, x[7], 8); R3(c, d, e, a, b, x[0], 13); R3(b, c, d, e, a, x[6], 6);
	R3(a, b, c, d, e, x[13], 5); R3(d, e, a, b, c, x[11], 12); R3(c, d, e, a, b, x[5], 7); R3(b, c, d, e, a, x[12], 5);

	R4(a, b, c, d, e, x[1], 11); R4(d, e, a, b, c, x[9], 12); R4(c, d, e, a, b, x[11], 14); R4(b, c, d, e, a, x[10], 15);
	R4(a, b, c, d, e, x[0], 14); R4(d, e, a, b, c, x[8], 15); R4(c, d, e, a, b, x[12], 9); R4(b, c, d, e, a, x[4], 8);
	R4(a, b, c, d, e, x[13], 9); R4(d, e, a, b, c, x[3], 14); R4(c, d, e, a, b, x[7], 5); R4(b, c, d, e, a, x[15], 6);
	R4(a, b, c, d, e, x[14], 8); R4(d, e, a, b, c, x[5], 6); R4(c, d, e, a, b, x[6], 5); R4(b, c, d, e, a, x[2], 12);

	R5(a, b, c, d, e, x[4], 9); R5(d, e, a, b, c, x[0], 15); R5(c, d, e, a, b, x[5], 5); R5(b, c, d, e, a, x[9], 11);
	R5(a, b, c, d, e, x[7], 6); R5(d, e, a, b, c, x[12], 8); R5(c, d, e, a, b, x[2], 13); R5(b, c, d, e, a, x[10], 12);
	R5(a, b, c, d, e, x[14], 5); R5(d, e, a, b, c, x[1], 12); R5(c, d, e, a, b, x[3], 13); R5(b, c, d, e, a, x[8], 14);
	R5(a, b, c, d, e, x[11], 11); R5(d, e, a, b, c, x[6], 8); R5(c, d, e, a, b, x[15], 5); R5(b, c, d, e, a, x[13], 6);

	S1(aa, bb, cc, dd, ee, x[5], 8); S1(dd, ee, aa, bb, cc, x[14], 9); S1(cc, dd, ee, aa, bb, x[7], 9); S1(bb, cc, dd, ee, aa, x[0], 11);
	S1(aa, bb, cc, dd, ee, x[9], 13); S1(dd, ee, aa, bb, cc, x[2], 15); S1(cc, dd, ee, aa, bb, x[11], 15); S1(bb, cc, dd, ee, aa, x[4], 5);
	S1(aa, bb, cc, dd, ee, x[13], 7); S1(dd, ee, aa, bb, cc, x[6], 7); S1(cc, dd, ee, aa, bb, x[15], 8); S1(bb, cc, dd, ee, aa, x[8], 11);
	S1(aa, bb, cc, dd, ee, x[1], 14); S1(dd, ee, aa, bb, cc, x[10], 14); S1(cc, dd, ee, aa, bb, x[3], 12); S1(bb, cc, dd, ee, aa, x[12], 6);

	S2(aa, bb, cc, dd, ee, x[6], 9); S2(dd, ee, aa, bb, cc, x[11], 13); S2(cc, dd, ee, aa, bb, x[3], 15); S2(bb, cc, dd, ee, aa, x[7], 7);
	S2(aa, bb, cc, dd, ee, x[0], 12); S2(dd, ee, aa, bb, cc, x[13], 8); S2(cc, dd, ee, aa, bb, x[5], 9); S2(bb, cc, dd, ee, aa, x[10], 11);
	S2(aa, bb, cc, dd, ee, x[14], 7); S2(dd, ee, aa, bb, cc, x[15], 7); S2(cc, dd, ee, aa, bb, x[12], 8); S2(bb, cc, dd, ee, aa, x[9], 12);
	S2(aa, bb, cc, dd, ee, x[1], 13); S2(dd, ee, aa, bb, cc, x[2], 11); S2(cc, dd, ee, aa, bb, x[4], 7); S2(bb, cc, dd, ee, aa, x[8], 13);

	S3(aa, bb, cc, dd, ee, x[15], 9); S3(dd, ee, aa, bb, cc, x[5], 7); S3(cc, dd, ee, aa, bb, x[1], 15); S3(bb, cc, dd, ee, aa, x[3], 11);
	S3(aa, bb, cc, dd, ee, x[7], 8); S3(dd, ee, aa, bb, cc, x[14], 6); S3(cc, dd, ee, aa, bb, x[6], 6); S3(bb, cc, dd, ee, aa, x[9], 14);
	S3(aa, bb, cc, dd, ee, x[11], 12); S3(dd, ee, aa, bb, cc, x[8], 13); S3(cc, dd, ee, aa, bb, x[12], 5); S3(bb, cc, dd, ee, aa, x[2], 14);
	S3(aa, bb, cc, dd, ee, x[10], 13); S3(dd, ee, aa, bb, cc, x[0], 13); S3(cc, dd, ee, aa, bb, x[4], 7); S3(bb, cc, dd, ee, aa, x[13], 5);

	S4(aa, bb, cc, dd, ee, x[8], 15); S4(dd, ee, aa, bb, cc, x[6], 5); S4(cc, dd, ee, aa, bb, x[4], 8); S4(bb, cc, dd, ee, aa, x[1], 11);
	S4(aa, bb, cc, dd, ee, x[3], 14); S4(dd, ee, aa, bb, cc, x[11], 14); S4(cc, dd, ee, aa, bb, x[15], 6); S4(bb, cc, dd, ee, aa, x[0], 14);
	S4(aa, bb, cc, dd, ee, x[5], 6); S4(dd, ee, aa, bb, cc, x[12], 9); S4(cc, dd, ee, aa, bb, x[2], 12); S4(bb, cc, dd, ee, aa, x[13], 9);
	S4(aa, bb, cc, dd, ee, x[9], 12); S4(dd, ee, aa, bb, cc, x[7], 5); S4(cc, dd, ee, aa, bb, x[10], 15); S4(bb, cc, dd, ee, aa, x[14], 8);

	S5(aa, bb, cc, dd, ee, x[12], 8); S5(dd, ee, aa, bb, cc, x[15], 5); S5(cc, dd, ee, aa, bb, x[10], 12); S5(bb, cc, dd, ee, aa, x[4], 9);
	S5(aa, bb, cc, dd, ee, x[1], 12); S5(dd, ee, aa, bb, cc, x[5], 5); S5(cc, dd, ee, aa, bb, x[8], 14); S5(bb, cc, dd, ee, aa, x[7], 6);
	S5(aa, bb, cc, dd, ee, x[6], 8); S5(dd, ee, aa, bb, cc, x[2], 13); S5(cc, dd, ee, aa, bb, x[13], 6); S5(bb, cc, dd, ee, aa, x[14], 5);
	S5(aa, bb, cc, dd, ee, x[0], 15); S5(dd, ee, aa, bb, cc, x[3], 13); S5(cc, dd, ee, aa, bb, x[9], 11); S5(bb, cc, dd, ee, aa, x[11], 11);

	dd += c + state[1];
	state[1] = state[2] + d + ee;
	state[2] = state[3] + e + aa;
	state[3] = state[4] + a + bb;
	state[4] = state[0] + b + cc;
	state[0] = dd;
}

// Base58Check implementation
static const char b58_digits[] = "123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz";

__device__ __host__ bool b58_encode(char* b58, size_t* b58_len, const uint8_t* data, size_t data_len)
{
	if (data_len == 0) {
		*b58_len = 0;
		return true;
	}
	size_t be_len = data_len * 138 / 100 + 1;
	uint8_t* be = (uint8_t*)malloc(be_len);
	if (!be)
		return false;
	for (size_t i = 0; i < data_len; i++)
		be[i] = data[i];

	size_t z = 0;
	while (z < data_len && be[z] == 0)
		z++;

	size_t b58_size = (data_len - z) * 138 / 100 + 1;
	uint8_t* b58_rev = (uint8_t*)malloc(b58_size);
	if (!b58_rev) {
		free(be);
		return false;
	}

	size_t i = z, j, b58_rev_len = 0;
	while (i < data_len) {
		uint32_t rem = 0;
		for (j = i; j < data_len; j++) {
			rem = (rem << 8) | be[j];
			be[j] = rem / 58;
			rem %= 58;
		}
		b58_rev[b58_rev_len++] = rem;
		while (i < data_len && be[i] == 0)
			i++;
	}

	free(be);

	if (*b58_len < z + b58_rev_len) {
		*b58_len = z + b58_rev_len;
		free(b58_rev);
		return false;
	}

	for (i = 0; i < z; i++)
		b58[i] = '1';
	for (j = 0; j < b58_rev_len; j++)
		b58[z + j] = b58_digits[b58_rev[b58_rev_len - 1 - j]];
	*b58_len = z + b58_rev_len;

	free(b58_rev);
	return true;
}

#endif // CRYPTO_CUH
