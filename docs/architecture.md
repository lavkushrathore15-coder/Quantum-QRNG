# Quantum-QRNG Architecture & Design Notes

## 1. Quantum Circuit Theory (`src/qrng_circuit.py`)

Each qubit is allocated in the computational basis state $|0\rangle$. Applying a Hadamard gate $H$ maps $|0\rangle$ to $|+\rangle = \frac{1}{\sqrt{2}}(|0\rangle + |1\rangle)$. Across $n$ qubits:

$$
H^{\otimes n} |0\rangle^{\otimes n} = \frac{1}{\sqrt{2^n}} \sum_{x \in \{0,1\}^n} |x\rangle
$$

Projective measurement in the $Z$-basis yields every $n$-bit string $x$ with ideal Born probability $2^{-n}$.

## 2. Qiskit Bit Ordering (`src/quantum_backend.py` & `src/random_utils.py`)

Qiskit represents classical bitstrings in **little-endian** order:

```text
Qiskit string :  b_{n-1} ... b_1 b_0
Classical bit :  c[n-1]  ... c[1] c[0]
Source qubit  :  q[n-1]  ... q[1] q[0]
```

- `bit_order="qiskit_little_endian"` keeps Qiskit's native `c[n-1]...c[0]` layout (default, matching `get_counts()` keys).
- `bit_order="qubit_order"` reverses each bitstring to `c[0]c[1]...c[n-1]` so character index `i` matches qubit `q[i]`.

Both `raw_bitstrings` (from `result.get_memory()`) and `counts` keys are normalized with the exact same `bit_order`.

## 3. Chronological Sequence Integrity

When testing randomness (e.g., runs test, autocorrelation, Von Neumann debiasing), bit order over time matters. Calling `simulator.run(isa_circuit, shots=shots, memory=True)` and reading `result.get_memory()` preserves the actual chronological order of shots. The codebase never reconstructs sequences from aggregated histograms (`get_counts()`).

## 4. Simulator vs. Real QPU Provenance

Every `QRNGExecutionResult` explicitly carries:
- `is_simulated = True`
- `entropy_source_type = "simulated_quantum_circuit_measurement"`
- `scientific_label` explaining that `AerSimulator` samples simulated Born probabilities using classical PRNGs rather than physical quantum hardware entropy (`"real_quantum_hardware_measurement"`).

## 5. Package Compatibility Notes

- `requirements.txt` uses Python 3.10+ compatible lower bounds (`qiskit>=2.0.0,<3.0.0`, `qiskit-aer>=0.17.0`, `streamlit>=1.40.0`, `numpy>=1.26.0`, `scipy>=1.13.0`, `pandas>=2.2.0`, `matplotlib>=3.8.0`, `plotly>=5.24.0`, `pylatexenc>=2.10`, `pytest>=8.0.0`).
- On Python 3.13.5 (Windows x64), `pip` resolves prebuilt binary wheels: `qiskit 2.6.3` (`Requires-Python >=3.10`), `qiskit-aer 0.18.4` (`Requires-Python >=3.11`), `numpy 2.5.5` (`>=3.12`), `scipy 1.18.1` (`>=3.12`), `pandas 3.1.2` (`>=3.11`), and `streamlit 1.68.0` (`>=3.11`). On Python 3.10 environments, `pip` automatically selects the latest Python 3.10-compatible releases (such as `qiskit-aer 0.17.x`).
- `pylatexenc` is included because `QuantumCircuit.draw(output="mpl")` raises `MissingOptionalLibraryError` without it.
