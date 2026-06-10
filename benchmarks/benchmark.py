import subprocess
import itertools
import matplotlib.pyplot as plt
import numpy as np
import csv
import os 
import pandas as pd 

if __name__ == "__main__":
    # Define parameter ranges
    n_qubits_range = range(4, 32, 2)
    n_shots_range = [1000000]
    bitflip_noise_options = [True]
    depolarizing_noise_options = [True]
    prob = 0.01
    beta = 1.135
    gamma = 1.358
    circuit_depth_range = [1]
    circuit_types = ["qft"]
    circuit_type_str = "_".join(circuit_types)
    output_csv = f"benchmark_results_{circuit_type_str}2.csv"
    output_plot = f"benchmark_results_{circuit_type_str}2.png"

    # Test params
    # n_qubits_range = range(2, 10, 2)
    # n_shots = 1000000
    # bitflip_noise_options = [False, True]
    # depolarizing_noise_options = [False, True]
    # prob = 0.01
    # beta = 1.135
    # gamma = 1.358
    # circuit_depth_range = [1]    
    # output_csv = "benchmark_test.csv"
    # output_plot = "benchmark_test.png"

    # Store results
    results = {}

    # Compile the benchmark_qaoa executable
    subprocess.run("cmake -B build && cd build && make", shell=True, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    combinations = itertools.product(n_qubits_range, n_shots_range, bitflip_noise_options, depolarizing_noise_options, circuit_depth_range, circuit_types)
    accessed_results = {}

    if os.path.exists(output_csv):
        df = pd.read_csv(output_csv)
        for _,row in df.iterrows():
            accessed_results[(row["n_qubits"], row["n_shots"], row["bitflip_noise"], row["depolarizing_noise"], row["circuit_depth"], row["circuit_type"])] = row["time_taken"]
    else:
        # Write csv columns, only if csv doesn't already exist!
        with open(output_csv, "w", newline="") as csvfile:
            writer = csv.writer(csvfile)
            writer.writerow(["n_qubits", "n_shots", "bitflip_noise", "depolarizing_noise", "circuit_depth", "circuit_type", "time_taken"])


    # Iterate over all parameter combinations
    print(f"Got results: {accessed_results}")
    for n_qubits, n_shots, bitflip_noise, depolarizing_noise, circuit_depth, circuit_type in combinations:
        # We already have the benchmark for this
        search_key = (n_qubits, n_shots, bitflip_noise, depolarizing_noise, circuit_depth, circuit_type)
        if search_key in accessed_results:
            time_taken = accessed_results[search_key]
            #print(f"{search_key} already computed, time taken = {time_taken}")

        else:        
            # Construct the command
            cmd = [
                "./build/benchmarks/benchmark_circuits",
                # "--add_smart_sampling",
                "--n_qubits", str(n_qubits),
                "--n_shots", str(n_shots),
                "--prob", str(prob),
                "--beta", str(beta),
                "--gamma", str(gamma),
                "--circuit_depth", str(circuit_depth),
                "--circuit_type", str(circuit_type)
            ]
            
            if bitflip_noise:
                cmd.append("--add_bitflip_noise")
            if depolarizing_noise:
                cmd.append("--add_depolarizing_noise")
            
            # Run the command and capture stdout
            cmd_str = " ".join(cmd)
            result = subprocess.run(cmd, capture_output=True, text=True)

            if result.returncode == 0:
                time_taken = float(result.stdout.strip())/1000
                key = (bitflip_noise, depolarizing_noise, circuit_depth)
                if key not in results:
                    results[key] = {}
                if n_qubits not in results[key]:
                    results[key][n_qubits] = []
                results[key][n_qubits].append(time_taken)
                with open(output_csv, "a", newline="") as csvfile:
                    writer = csv.writer(csvfile)
                    writer.writerow([n_qubits, n_shots, bitflip_noise, depolarizing_noise, circuit_depth, circuit_type, time_taken])

            else:
                print(f"Error running command: {' '.join(cmd)}")
                print(f"Error message: {result.stderr}")
                
    # Write results to CSV
    # with open(output_csv, "w", newline="") as csvfile:
    #     writer = csv.writer(csvfile)
    #     writer.writerow(["n_qubits", "bitflip_noise", "depolarizing_noise", "circuit_depth", "time_taken"])
    #     for (bitflip_noise, depolarizing_noise, circuit_depth), data in results.items():
    #         for n_qubits, times in data.items():
    #             for time in times:
    #                 writer.writerow([n_qubits, bitflip_noise, depolarizing_noise, circuit_depth, time])

# Plot results
fig, axes = plt.subplots(2, 2, figsize=(12, 10), sharex=True, sharey=True)
axes = axes.flatten()
titles = ["No Bitflip, No Depolarizing", "Bitflip, No Depolarizing", "No Bitflip, Depolarizing", "Bitflip, Depolarizing"]

for idx, (bitflip_noise, depolarizing_noise) in enumerate(itertools.product(bitflip_noise_options, depolarizing_noise_options)):
    ax = axes[idx]
    for circuit_depth in circuit_depth_range:
        key = (bitflip_noise, depolarizing_noise, circuit_depth)
        if key in results:
            qubit_values = sorted(results[key].keys())
            time_values = [np.mean(results[key][q]) for q in qubit_values]
            variance = [np.std(results[key][q]) for q in qubit_values]
            label = f"Depth: {circuit_depth}, Var: {np.mean(variance):.4f}"
            ax.plot(qubit_values, time_values, marker='o', label=label)
            ax.fill_between(qubit_values, np.array(time_values) - np.array(variance), np.array(time_values) + np.array(variance), alpha=0.2)
    ax.set_title(titles[idx])
    ax.set_xlabel("Number of Qubits")
    ax.set_ylabel("Time Taken (s)")
    ax.legend()
    ax.grid()

plt.suptitle("Benchmark Execution Time vs. Qubit Count")
plt.tight_layout(rect=[0, 0, 1, 0.96])
plt.savefig(output_plot)
plt.show()
