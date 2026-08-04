from collections import Counter
import networkx as nx

def maxcut_obj(solution, graph):
    """Given a bit string as a solution, this function returns
    the number of edges shared between the two partitions
    of the graph.
    Args:
        solution: (str) solution bit string
        graph: networkx graph
    Returns:
        obj: (float) Objective
    """
    # pylint: disable=invalid-name
    obj = 0
    for i, j in graph.edges():
        if solution[i] != solution[j]:
            obj -= 1
    return obj

def compute_expectation(counts, graph):
    """Computes expectation value based on measurement results
    Args:
        counts: (dict) key as bit string, val as count
        graph: networkx graph
    Returns:
        avg: float
             expectation value
    """
    avg = 0
    sum_count = 0
    for bit_string, count in counts.items():
        obj = maxcut_obj(bit_string, graph)
        avg += obj * count
        sum_count += count
    return avg/sum_count

# Read the file and store numbers in a list
file_path = "samples_output.txt"  # Change this to your actual file path
nqubits = 2
with open(file_path, "r") as file:
    data = [format(int(line.strip()), f'0{nqubits}b') for line in file]  # Convert lines to integers
# Create a Counter to count occurrences of each number
counts = Counter(data)

# Print the frequency of each number
print("Frequency of entries:")
for key, value in counts.items():
    print(f"{key}: {value} times")

graph = nx.Graph()
graph.add_nodes_from([0, 1])
graph.add_edges_from([(0, 1)])
nx.draw(graph, with_labels=True, alpha=0.8, node_size=500)

print(compute_expectation(counts,graph))


