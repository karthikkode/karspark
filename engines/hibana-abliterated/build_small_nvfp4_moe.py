"""Build the pinned Flash-Next small-batch kernel for the Spark's SM121 GPU."""

from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

from torch.utils.cpp_extension import load


def main() -> None:
    module = "_small_nvfp4_moe"
    source = Path("/opt/karspark/qf_moe.cu").read_text()
    row_limit = "TOPK = 10, MAXT = 8,"
    if source.count(row_limit) != 1:
        raise ValueError("Expected the pinned eight-row Flash-Next kernel")

    # Hibana verifies up to eight drafts plus the current token.
    adapted = source.replace(row_limit, "TOPK = 10, MAXT = 9,")
    skip_padding = "    if (e < 0 || e >= n_experts) return;\n"
    if adapted.count(skip_padding) != 1:
        raise ValueError("Expected the pinned second GEMM padding branch")
    # Graph capture starts with all dummy slots. Their routed contribution is zero.
    adapted = adapted.replace(skip_padding, """    if (e < 0 || e >= n_experts) {
        if (pos == 0 && !__syncthreads_or(tid < n && s_ids[tid] >= 0 && s_ids[tid] < n_experts)) {
            for (int c = tid; c < T * G2_ROWS; c += G2_THREADS)
                out[(c / G2_ROWS) * H + tile * G2_ROWS + c % G2_ROWS] = __float2bfloat16(0.f);
        }
        return;
    }
""")
    adapted += """
// karspark adaptation: nine verification rows, dummy-slot output, and a Python binding.
PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
    module.def("decode", &nvfp4_moe_decode);
}
"""
    with TemporaryDirectory() as build:
        cuda = Path(build) / "qf_moe.cu"
        cuda.write_text(adapted)
        extension = load(
            name=module, sources=[str(cuda)], build_directory=build,
            extra_cuda_cflags=["-O3", "--use_fast_math", "-gencode=arch=compute_121a,code=sm_121a"],
        )
        copyfile(extension.__file__, Path("hibana/model/flashnext") / (module + ".so"))


if __name__ == "__main__":
    main()
