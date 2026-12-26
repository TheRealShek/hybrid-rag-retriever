#!/usr/bin/env bash
set -euo pipefail

root=${XDG_DATA_HOME:-"$HOME/.local/share"}/hrr
model=$root/models/bge-small-en-v1.5/model.onnx
revision=5c38ec7c405ec4b44b94cc5a9bb96e735b38267a
url=https://huggingface.co/BAAI/bge-small-en-v1.5/resolve/$revision/onnx/model.onnx
digest=a85e4bee6a35baf214890310353795aa2bd220484d6237db953e841d7b10cb20

die() {
    printf '%s\n' "$1" >&2
    exit 1
}

valid_model() {
    local hash
    [[ -f $1 && -r $1 ]] || return 1
    [[ $(wc -c < "$1") == 133093490 ]] || return 1

    if command -v b3sum >/dev/null; then
        hash=$(b3sum --no-names < "$1") || die "b3sum failed"
    elif python3 -P -c 'import blake3' 2>/dev/null; then
        hash=$(python3 -P -c 'import blake3, sys; print(blake3.blake3().update_mmap(sys.argv[1]).hexdigest())' "$1") ||
            die "Python BLAKE3 failed"
    else
        echo "Checked size only. hrr verifies BLAKE3 at runtime." >&2
        return 0
    fi

    [[ $hash == "$digest" ]]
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
for dir in "${library_dirs[@]}"; do
    [[ $dir == /* ]] && cudnn_paths+=("$dir/libcudnn.so.9")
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

if ! valid_model "$model"; then
    tmp=$(mktemp "$model.XXXXXX")
    curl --fail --location --proto '=https' --retry 3 --output "$tmp" "$url"
    valid_model "$tmp" || die "Downloaded model failed verification."
    mv -fT -- "$tmp" "$model"
    tmp=
fi

tmp=$(mktemp "$root/env.sh.XXXXXX")
{
    printf 'export HRR_BGE_MODEL=%q\nexport ORT_DYLIB_PATH=%q\n' "$model" "$ort"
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
