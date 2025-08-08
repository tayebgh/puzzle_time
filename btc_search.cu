#include <iostream>
#include <fstream>
#include <vector>
#include <string>
#include <iomanip>
#include <limits>

#include <cuda_runtime.h>
#include "secp256k1.cuh"
#include "crypto.cuh"

// Struct to hold found results on the device
struct FoundDevice {
    char address[64];
    char priv_key_hex[65];
};

// --- Device-side helper functions ---

// Device function to calculate nCr
__device__ uint64_t nCr_device(int n, int r) {
    if (r < 0 || r > n) return 0;
    if (r == 0 || r == n) return 1;
    if (r > n / 2) r = n - r;
    uint64_t res = 1;
    for (int i = 1; i <= r; ++i) {
        res = res * (n - i + 1) / i;
    }
    return res;
}

// Device function to get the k-th combination
__device__ void unrank_combination(uint64_t k, int n, int r, int* result) {
    for (int i = 1; i <= r; ++i) {
        int j = (i > 1) ? result[i - 2] + 1 : 1;
        while (true) {
            uint64_t combinations = nCr_device(n - j, r - i);
            if (k < combinations) {
                result[i - 1] = j;
                break;
            }
            k -= combinations;
            j++;
        }
    }
}

// Device function to add two BigInts (no carry, assumes result fits in 256 bits)
__device__ void add_bigint_device(BigInt* res, const BigInt* a, const BigInt* b) {
    ptx_u256Add(res, a, b);
}

// Device function to convert BigInt to hex string
__device__ void bigint_to_hex_device(const BigInt* bi, char* hex_str) {
    const char* hex_chars = "0123456789abcdef";
    for (int i = 7; i >= 0; --i) {
        uint32_t word = bi->data[i];
        for (int j = 7; j >= 0; --j) {
            uint8_t nibble = (word >> (j * 4)) & 0xF;
            *hex_str++ = hex_chars[nibble];
        }
    }
    *hex_str = '\0';
}

// Device-compatible Base58 encoding
__device__ bool b58_encode_device(char* b58, size_t* b58_len, const uint8_t* data, size_t data_len) {
    uint8_t temp[34]; // Max size for address encoding
    for(size_t i = 0; i < data_len; i++) temp[i] = data[i];

    size_t z = 0;
    while (z < data_len && temp[z] == 0) z++;

    char b58_rev[48];
    size_t b58_rev_len = 0;

    size_t i = z;
    while (i < data_len) {
        uint32_t rem = 0;
        for (size_t j = i; j < data_len; j++) {
            rem = (rem << 8) | temp[j];
            temp[j] = rem / 58;
            rem %= 58;
        }
        b58_rev[b58_rev_len++] = b58_digits[rem];
        while (i < data_len && temp[i] == 0) i++;
    }

    if (*b58_len < z + b58_rev_len) {
        *b58_len = z + b58_rev_len;
        return false;
    }

    for (i = 0; i < z; i++) b58[i] = '1';
    for (size_t j = 0; j < b58_rev_len; j++) b58[z + j] = b58_rev[b58_rev_len - 1 - j];
    b58[z + b58_rev_len] = '\0';
    *b58_len = z + b58_rev_len;

    return true;
}

// Main CUDA kernel
__global__ void find_addresses_kernel(const BigInt* groups_dev, int r, uint64_t total_combos, uint64_t start_combo_idx, FoundDevice* found_buffer, int* found_count) {
    uint64_t combo_idx = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x + start_combo_idx;
    if (combo_idx >= total_combos) return;

    int combo[71];
    unrank_combination(combo_idx, 70, r, combo);

    BigInt combo_sum;
    init_bigint(&combo_sum, 0);
    for (int i = 0; i < r; ++i) {
        add_bigint_device(&combo_sum, &combo_sum, &groups_dev[combo[i] + 1]); // +1 to adjust for python's range(1, n_groups)
    }

    BigInt z;
    ptx_u256Sub(&z, &groups_dev[0], &combo_sum);

    if (is_zero(&z) || z.data[7] & 0x80000000) return;

    ECPointJac pub_key_jac;
    scalar_multiply_jac_device(&pub_key_jac, &const_G_jacobian, &z);

    ECPoint pub_key;
    jacobian_to_affine(&pub_key, &pub_key_jac);

    if (pub_key.infinity) return;

    uint8_t serialized_pub_key[33];
    serialized_pub_key[0] = (pub_key.y.data[0] & 1) ? 0x03 : 0x02;
    for(int i=0; i<8; ++i) {
        for(int j=0; j<4; ++j) {
            serialized_pub_key[1 + i*4 + j] = (pub_key.x.data[7-i] >> (24 - j*8)) & 0xFF;
        }
    }

    uint8_t sha_hash[32];
    sha256(sha_hash, serialized_pub_key, 33);

    uint8_t ripemd_hash[20];
    ripemd160(ripemd_hash, sha_hash, 32);

    uint8_t to_encode[25];
    to_encode[0] = 0;
    for(int i=0; i<20; ++i) to_encode[i+1] = ripemd_hash[i];

    uint8_t checksum_full[32];
    sha256(checksum_full, to_encode, 21);
    sha256(checksum_full, checksum_full, 32);
    for(int i=0; i<4; ++i) to_encode[21+i] = checksum_full[i];

    char address[64];
    size_t addr_len = 64;
    b58_encode_device(address, &addr_len, to_encode, 25);

    if (address[0] == '1' && address[1] == 'P' && address[2] == 'W') {
        int found_idx = atomicAdd(found_count, 1);
        if (found_idx < 1000) {
            for(size_t i=0; i<addr_len; ++i) found_buffer[found_idx].address[i] = address[i];
            found_buffer[found_idx].address[addr_len] = '\0';
            bigint_to_hex_device(&z, found_buffer[found_idx].priv_key_hex);
        }
    }
}

// --- Host functions ---

void init_secp256k1_constants() {
    BigInt p, n;
    ECPointJac G_jac;
    p.data[0] = 0xFFFFFC2F; p.data[1] = 0xFFFFFFFE; p.data[2] = 0xFFFFFFFF; p.data[3] = 0xFFFFFFFF;
    p.data[4] = 0xFFFFFFFF; p.data[5] = 0xFFFFFFFF; p.data[6] = 0xFFFFFFFF; p.data[7] = 0xFFFFFFFF;
    n.data[0] = 0xD0364141; n.data[1] = 0xBFD25E8C; n.data[2] = 0xAF48A03B; n.data[3] = 0xBAAEDCE6;
    n.data[4] = 0xFFFFFFFE; n.data[5] = 0xFFFFFFFF; n.data[6] = 0xFFFFFFFF; n.data[7] = 0xFFFFFFFF;
    G_jac.X.data[0] = 0x16F81798; G_jac.X.data[1] = 0x59F2815B; G_jac.X.data[2] = 0x2DCE28D9; G_jac.X.data[3] = 0x029BFCDB;
    G_jac.X.data[4] = 0xCE870B07; G_jac.X.data[5] = 0x55A06295; G_jac.X.data[6] = 0xF9DCBBAC; G_jac.X.data[7] = 0x79BE667E;
    G_jac.Y.data[0] = 0xFB10D4B8; G_jac.Y.data[1] = 0x9C47D08F; G_jac.Y.data[2] = 0xA6855419; G_jac.Y.data[3] = 0xFD17B448;
    G_jac.Y.data[4] = 0x0E1108A8; G_jac.Y.data[5] = 0x5DA4FBFC; G_jac.Y.data[6] = 0x26A3C465; G_jac.Y.data[7] = 0x483ADA77;
    init_bigint(&G_jac.Z, 1);
    G_jac.infinity = false;
    CHECK_CUDA(cudaMemcpyToSymbol(const_p, &p, sizeof(BigInt)));
    CHECK_CUDA(cudaMemcpyToSymbol(const_n, &n, sizeof(BigInt)));
    CHECK_CUDA(cudaMemcpyToSymbol(const_G_jacobian, &G_jac, sizeof(ECPointJac)));
}

uint64_t nCr_host(int n, int r) {
    if (r < 0 || r > n) return 0;
    if (r == 0 || r == n) return 1;
    if (r > n / 2) r = n - r;
    uint64_t res = 1;
    for (int i = 1; i <= r; ++i) {
        if (res > std::numeric_limits<uint64_t>::max() / (n - i + 1)) return 0; // Overflow check
        res *= (n - i + 1);
        res /= i;
    }
    return res;
}

const char* CHECKPOINT_FILE = "btc_checkpoint.txt";

void save_checkpoint(int r, uint64_t combo_index) {
    std::ofstream file(CHECKPOINT_FILE);
    if (file.is_open()) file << r << "," << combo_index;
}

void load_checkpoint(int& r, uint64_t& combo_index) {
    std::ifstream file(CHECKPOINT_FILE);
    if (file.is_open()) {
        char comma;
        file >> r >> comma >> combo_index;
    }
}

int main(int argc, char** argv) {
    init_secp256k1_constants();
    std::cout << "Successfully initialized constants." << std::endl;

    std::vector<BigInt> groups(71);
    init_bigint(&groups[0], 0);
    groups[0].data[2] = 1 << 7;
    init_bigint(&groups[1], 0);
    for (int i = 2; i < 71; ++i) {
        int power = 70 - i;
        init_bigint(&groups[i], 0);
        if (power < 32) groups[i].data[0] = 1U << power;
        else groups[i].data[1] = 1U << (power - 32);
    }
    std::cout << "Groups array created." << std::endl;

    BigInt* groups_dev;
    FoundDevice* found_buffer_dev;
    int* found_count_dev;
    CHECK_CUDA(cudaMalloc(&groups_dev, groups.size() * sizeof(BigInt)));
    CHECK_CUDA(cudaMemcpy(groups_dev, groups.data(), groups.size() * sizeof(BigInt), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMalloc(&found_buffer_dev, 1000 * sizeof(FoundDevice)));
    CHECK_CUDA(cudaMalloc(&found_count_dev, sizeof(int)));
    CHECK_CUDA(cudaMemset(found_count_dev, 0, sizeof(int)));

    int start_r = 38;
    int end_r = 71;
    uint64_t start_combo_idx = 0;

    load_checkpoint(start_r, start_combo_idx);
    std::cout << "Resuming from r=" << start_r << ", combo_index=" << start_combo_idx << std::endl;

    for (int r = start_r; r <= end_r; ++r) {
        uint64_t total_combos = nCr_host(70, r);
        std::cout << "\nProcessing combinations of size " << r << " (total " << total_combos << ")" << std::endl;

        if (total_combos == 0) continue;

        int threads_per_block = 256;
        uint64_t combinations_per_launch = (uint64_t)threads_per_block * 65535 * 16;

        for (uint64_t current_combo = start_combo_idx; current_combo < total_combos; current_combo += combinations_per_launch) {
            uint64_t num_to_process = combinations_per_launch;
            if (current_combo + num_to_process > total_combos) {
                num_to_process = total_combos - current_combo;
            }

            dim3 blocks((num_to_process + threads_per_block - 1) / threads_per_block);
            dim3 threads(threads_per_block);

            find_addresses_kernel<<<blocks, threads>>>(groups_dev, r, total_combos, current_combo, found_buffer_dev, found_count_dev);
            CHECK_CUDA(cudaGetLastError());
            CHECK_CUDA(cudaDeviceSynchronize());

            save_checkpoint(r, current_combo + num_to_process);

            int found_count_host = 0;
            CHECK_CUDA(cudaMemcpy(&found_count_host, found_count_dev, sizeof(int), cudaMemcpyDeviceToHost));
            if (found_count_host > 0) {
                std::vector<FoundDevice> found_buffer_host(found_count_host);
                CHECK_CUDA(cudaMemcpy(found_buffer_host.data(), found_buffer_dev, found_count_host * sizeof(FoundDevice), cudaMemcpyDeviceToHost));

                std::ofstream outfile("btc_combinations.txt", std::ios_base::app);
                for (int i = 0; i < found_count_host; ++i) {
                    outfile << found_buffer_host[i].address << ":" << found_buffer_host[i].priv_key_hex << std::endl;
                    std::cout << "FOUND: " << found_buffer_host[i].address << ":" << found_buffer_host[i].priv_key_hex << std::endl;
                }
                CHECK_CUDA(cudaMemset(found_count_dev, 0, sizeof(int)));
            }
        }
        start_combo_idx = 0;
    }

    cudaFree(groups_dev);
    cudaFree(found_buffer_dev);
    cudaFree(found_count_dev);

    std::cout << "\n✅ All combinations processed and saved." << std::endl;

    return 0;
}
