"""Build a pruned local Qwen3-4B variant for the Ollama chat backend."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import tempfile

import numpy as np
from tokenizers import Tokenizer

from gguf import GGUF


ROOT = Path(__file__).resolve().parents[1]
QUERY_WEIGHT = "blk.0.attn_q.weight"
MODEL_FILE = "qwen3-4b-sparsegpt.gguf"


def installed_qwen3():
    root = Path(os.environ.get("OLLAMA_MODELS", Path.home() / ".ollama/models"))
    manifest = root / "manifests/registry.ollama.ai/library/qwen3/4b"
    layers = json.loads(manifest.read_text())["layers"]
    return {
        layer["mediaType"].removeprefix("application/vnd.ollama.image."):
            root / "blobs" / layer["digest"].replace(":", "-")
        for layer in layers
    }


def input_activations(model, paths, token_budget):
    tokenizer = Tokenizer.from_file(str(ROOT / "local_rag/assets/qwen3-tokenizer.json"))
    per_file = (token_budget + len(paths) - 1) // len(paths)
    token_ids = [
        token
        for path in paths
        for token in tokenizer.encode(path.read_text(encoding="utf-8"), add_special_tokens=False).ids[:per_file]
    ][:token_budget]
    if not token_ids:
        raise ValueError("The calibration files yielded no tokens.")

    # Qwen3 starts block 0 with token embeddings followed by attention
    # RMSNorm. This yields the actual inputs to Q, K, and V without
    # allocating the other layers or opening a model runner.
    unique_ids, order = np.unique(token_ids, return_inverse=True)
    emb = model.rows("token_embd.weight", unique_ids)[order]
    scale = model.rows("blk.0.attn_norm.weight")[0]
    epsilon = model.metadata["qwen3.attention.layer_norm_rms_epsilon"]
    rms_inverse = np.reciprocal(np.sqrt(np.mean(emb * emb, axis=1, keepdims=True) + epsilon))
    return ((emb * rms_inverse) * scale).T.astype(np.float64)


def inverse_cholesky_factor(x):
    # Algorithm 1 expects the upper factor of the inverse damped
    # Hessian. Appendix A sets lambda to 1% of the average diagonal.
    hessian = x @ x.T
    diagonal = np.diag_indices_from(hessian)
    hessian[diagonal] += 0.01 * hessian[diagonal].mean()
    lower_inverse = np.linalg.solve(np.linalg.cholesky(hessian), np.eye(len(hessian)))
    return np.linalg.cholesky(lower_inverse.T @ lower_inverse).T


def reconstruct(scratch, weights, factor, sparsity, pattern):
    # This process boundary stays outside chat. NumPy prepares the
    # matrices and the C++ executable runs the adaptive mask and sweep.
    source = Path(__file__).with_name("algorithm.cpp")
    binary = scratch / "sparsegpt"
    subprocess.run(
        ["/usr/bin/clang++", "-std=c++20", "-O3", "-Wall", "-Wextra",
         "-framework", "Accelerate", str(source), "-o", str(binary)], check=True,
    )
    weight_path, factor_path, result_path = (scratch / name for name in ("weights", "factor", "result"))
    np.asarray(weights, dtype="<f8").tofile(weight_path)
    np.asarray(factor, dtype="<f8").tofile(factor_path)
    subprocess.run(
        [str(binary), str(weights.shape[0]), str(weights.shape[1]), str(sparsity), pattern,
         str(weight_path), str(factor_path), str(result_path)],
        check=True,
    )
    return np.fromfile(result_path, dtype="<f8").reshape(weights.shape)


def write_modelfile(directory, layers):
    # Carry over Qwen's template and stop parameters so the app can use
    # the same structured responses and thinking modes with the variant.
    template = layers["template"].read_text()
    lines = [f"FROM ./{MODEL_FILE}", f'TEMPLATE """{template}"""']
    if "params" in layers:
        for name, value in json.loads(layers["params"].read_text()).items():
            values = value if isinstance(value, list) else [value]
            lines.extend(f"PARAMETER {name} {json.dumps(item)}" for item in values)
    if "license" in layers:
        lines.append('LICENSE """' + layers["license"].read_text() + '"""')
    (directory / "Modelfile").write_text("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--calibration", type=Path, nargs="+", help="Local UTF-8 text files.")
    parser.add_argument("--tokens", type=int, default=512, help="Calibration token budget.")
    parser.add_argument("--sparsity", type=float, default=0.25, help="Unstructured fraction to prune.")
    parser.add_argument("--pattern", choices=("unstructured", "2:4"), default="unstructured")
    parser.add_argument("--output", type=Path, default=ROOT / "data-4b/pruning/qwen3-4b")
    args = parser.parse_args()
    if args.tokens < 1 or not 0 < args.sparsity < 1:
        parser.error("Use a positive token budget and an unstructured sparsity fraction between 0 and 1.")

    output = args.output.resolve()
    if output.exists():
        parser.error(f"Choose a new output directory. {output} already exists.")
    output.parent.mkdir(parents=True, exist_ok=True)
    paths = args.calibration or sorted((ROOT / "benchmarks/corpus").glob("*.md"))
    layers = installed_qwen3()
    model = GGUF(layers["model"])
    if model.metadata["general.architecture"] != "qwen3":
        raise ValueError("Expected the installed dense Qwen3 checkpoint.")

    weights = model.rows(QUERY_WEIGHT)
    activations = input_activations(model, paths, args.tokens)
    sparsity = 0.5 if args.pattern == "2:4" else args.sparsity
    print(f"Pruning {QUERY_WEIGHT} {weights.shape} using {activations.shape[1]} calibration tokens.",
          flush=True)
    with tempfile.TemporaryDirectory(prefix=".prepare-", dir=output.parent) as temp:
        scratch = Path(temp)
        pruned = reconstruct(scratch, weights, inverse_cholesky_factor(activations), sparsity, args.pattern)
        staged = scratch / "artifact"
        staged.mkdir()
        write_modelfile(staged, layers)
        model.write_fp16_tensor(QUERY_WEIGHT, pruned, staged / MODEL_FILE)
        staged.rename(output)
    print(f"{np.count_nonzero(pruned == 0)} / {pruned.size} values are zero.")
    print(f"Model and Modelfile saved in {output}")


if __name__ == "__main__":
    main()
