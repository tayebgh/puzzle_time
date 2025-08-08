import itertools
import os
import secp256k1 as ice

# ---------------------------
# CONFIGURATION
# ---------------------------
OUTPUT_FILE = "btc_combinations.txt"
CHECKPOINT_FILE = "btc_checkpoint.txt"
BATCH_SIZE = 100  # write results every 10k keys
START_R = 38         # start combination length
END_R = 71          # end combination length (71 other groups + a fixed)

# ---------------------------
# GROUPS
# ---------------------------
groups = [2**71] + [2**i for i in range(69, -1, -1)]  # a, a03...a72
groups[1] = 0  # a02 = 0
n_groups = len(groups)

# ---------------------------
# HELPER FUNCTIONS
# ---------------------------
def int_to_compressed_address(priv_int):
    """Convert integer to compressed BTC address using ice.privatekey_to_address."""
    priv_hex = f"{priv_int:064x}"
    address = ice.privatekey_to_address(0, True, priv_int)
    return address, priv_hex

def load_checkpoint():
    """Load last processed (r, combo_index) from checkpoint."""
    if os.path.exists(CHECKPOINT_FILE):
        with open(CHECKPOINT_FILE, "r") as f:
            data = f.read().strip()
            if data:
                r, combo_index = map(int, data.split(","))
                return r, combo_index
    return START_R, 0

def save_checkpoint(r, combo_index):
    """Save current progress to checkpoint."""
    with open(CHECKPOINT_FILE, "w") as f:
        f.write(f"{r},{combo_index}")

# ---------------------------
# MAIN GENERATION LOOP
# ---------------------------
start_r, start_combo_index = load_checkpoint()
print(f"Resuming from r={start_r}, combo_index={start_combo_index}")

with open(OUTPUT_FILE, "a") as f:
    for r in range(start_r, END_R + 1):
        total_combos = 1
        for i in range(71, 71 - r, -1):  # compute nCr efficiently
            total_combos *= i
        for i in range(1, r + 1):
            total_combos //= i

        print(f"\nProcessing combinations of size {r} (total {total_combos:,})")

        batch = []
        for combo_index, combo in enumerate(itertools.combinations(range(1, n_groups), r)):
            if r == start_r and combo_index < start_combo_index:
                continue  # skip until checkpoint

            combo_sum = sum(groups[i] for i in combo)
            z = groups[0] - combo_sum
            if z > 0:
                address, priv_hex = int_to_compressed_address(z)
                if address.startswith("1PW"):
                    batch.append(f"{address}:{priv_hex}\n")

            # Write in batches
            if len(batch) >= BATCH_SIZE:
                f.writelines(batch)
                batch.clear()
                save_checkpoint(r, combo_index)
                percent = (combo_index + 1) / total_combos * 100
                print(f"r={r} | {combo_index+1:,}/{total_combos:,} ({percent:.2f}%)")

        # Write any remaining in batch
        if batch:
            f.writelines(batch)
            batch.clear()
            save_checkpoint(r, combo_index)

        # Reset start_combo_index after first batch
        start_combo_index = 0

print("✅ All combinations processed and saved.")
