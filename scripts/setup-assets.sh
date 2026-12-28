#!/usr/bin/env bash
set -euo pipefail

root=${XDG_DATA_HOME:-"$HOME/.local/share"}/hrr
dir=$root/models/qwen3-embedding-0.6b
model=$dir/encoder.onnx
revision=c25a394dd583836952667c12f008335071b3f43d
url=https://huggingface.co/onnx-community/Qwen3-Embedding-0.6B-ONNX/resolve/$revision/onnx
tokenizer=https://huggingface.co/Qwen/Qwen3-Embedding-0.6B/resolve/97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3/tokenizer.json

die() {
    printf '%s\n' "$1" >&2
    exit 1
}

valid_asset() {
    [[ -f $1 && -r $1 && $(wc -c < "$1") == "$2" ]] || return 1
    [[ $(sha256sum < "$1") == "$3  -" ]]
}

fetch() {
    local dest=$dir/$1
    valid_asset "$dest" "$2" "$3" && return 0
    tmp=$(mktemp "$dest.XXXXXX")
    curl --fail --location --proto '=https' --retry 3 --output "$tmp" "$4"
    valid_asset "$tmp" "$2" "$3" || die "Downloaded $1 failed verification."
    mv -fT -- "$tmp" "$dest"
    tmp=
}

first_library() {
    local path
    for path in "$@"; do
        if [[ -f $path && -r $path && -s $path ]]; then
            realpath -s -- "$path"
            return
        fi
    done
    return 1
}

cache=$(ldconfig -p 2>/dev/null || true)
ort=$(first_library "${ORT_DYLIB_PATH:-}" /usr/lib/voxtype/cuda-13/libonnxruntime.so \
    /usr/lib/libonnxruntime.so /usr/local/lib/libonnxruntime.so \
    "$(awk '/^[[:space:]]*libonnxruntime\.so(\.| )/ {print $NF; exit}' <<< "$cache")") ||
    die "Install ONNX Runtime or set ORT_DYLIB_PATH to its shared library."

cudnn_dir=
IFS=: read -ra library_dirs <<< "${LD_LIBRARY_PATH:-}"
cudnn_paths=()
for library_dir in "${library_dirs[@]}"; do
    [[ $library_dir == /* ]] && cudnn_paths+=("$library_dir/libcudnn.so.9")
done
if ! first_library /usr/lib/libcudnn.so.9 /usr/lib64/libcudnn.so.9 \
    "$(awk '$1 == "libcudnn.so.9" {print $NF; exit}' <<< "$cache")" >/dev/null; then
    if cudnn=$(first_library "${cudnn_paths[@]}" "${ort%/*}/libcudnn.so.9" /opt/cuda/lib*/libcudnn.so.9 \
        /usr/local/{cuda/lib64,lib}/libcudnn.so.9 \
        "${VIRTUAL_ENV:-$HOME/.local}"/lib/python*/site-packages/nvidia/cudnn/lib/libcudnn.so.9); then
        cudnn_dir=${cudnn%/*}
    else
        echo "CUDA needs cudnn (libcudnn.so.9). CPU works without it." >&2
    fi
fi

mkdir -p -- "${model%/*}"
exec 9< "$root"
flock 9
tmp=
trap 'if [[ -n $tmp ]]; then rm -f -- "$tmp"; fi' EXIT

fetch tokenizer.json 11423705 def76fb086971c7867b829c23a26261e38d9d74e02139253b38aeb9df8b4b50a "$tokenizer"
fetch model_fp16.onnx_data 1199927296 06fbfded30166e3a33fe5252d7002ed1c370a4ec1bf45aba778cdf6cf7d31439 "$url/model_fp16.onnx_data"
graph_hash=0d8945f32749bd0df14ea8a0d7def0d38f76db4050e2398be879748365e503c9
if ! valid_asset "$model" 570026 "$graph_hash"; then
    fetch model_fp16.onnx 583522 f376cf065d912675dd559270e19361367ebc28c938b9811dd61d5834c78d0834 "$url/model_fp16.onnx"
    tmp=$(mktemp "$model.XXXXXX")
    uv run --no-project --with onnx==1.24.0 python - "$dir/model_fp16.onnx" "$tmp" <<'PYTHON'
import sys
import onnx
from onnx import TensorProto, helper

model = onnx.load(sys.argv[1], load_external_data=False)
graph = model.graph
# Full passages have no past tokens. Drop decoder caches and pool on-device.
del graph.input[3:]
del graph.output[:]
for node in graph.node:
    if node.input and node.input[0].startswith("past_key_values."):
        if node.op_type == "Concat":
            node.CopyFrom(helper.make_node("Identity", [node.input[1]], node.output))
        elif node.op_type == "Shape":
            shape = helper.make_tensor("empty_cache", TensorProto.INT64, [4], [1, 8, 0, 128])
            node.CopyFrom(helper.make_node("Constant", [], node.output, value=shape))
        else:
            raise ValueError(node.name)

graph.initializer.append(helper.make_tensor("last_index", TensorProto.INT64, [], [-1]))
graph.node.append(helper.make_node("Gather", ["last_hidden_state", "last_index"], ["embedding"], axis=1))
graph.output.append(helper.make_tensor_value_info("embedding", TensorProto.FLOAT, ["batch_size", 1024]))
onnx.save(model, sys.argv[2])
PYTHON
    valid_asset "$tmp" 570026 "$graph_hash" || die "Prepared Qwen graph failed verification."
    mv -fT -- "$tmp" "$model"
    tmp=
fi

tmp=$(mktemp "$root/env.sh.XXXXXX")
{
    printf 'export HRR_QWEN_MODEL=%q\nexport ORT_DYLIB_PATH=%q\n' "$model" "$ort"
    if [[ -n $cudnn_dir ]]; then
        printf -v quoted_dir '%q' "$cudnn_dir"
        cat <<ENV
case ":\${LD_LIBRARY_PATH:-}:" in
    *:$quoted_dir:*) ;;
    *) export LD_LIBRARY_PATH=$quoted_dir\${LD_LIBRARY_PATH:+:\$LD_LIBRARY_PATH} ;;
esac
ENV
    fi
} > "$tmp"

if ! cmp -s "$tmp" "$root/env.sh"; then
    mv -fT -- "$tmp" "$root/env.sh"
    tmp=
fi
printf 'source %q\n' "$root/env.sh"
