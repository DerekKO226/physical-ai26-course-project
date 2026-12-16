#!/usr/bin/env bash
# Bootstrap a Google Colab GPU VM so that the simulator environment (.venv-sim)
# runs there: Isaac Sim 5.1 headless rendering, LeRobot recording, GR00T
# training, and rollout.
#
# Colab specifics this script handles:
#   - The NVIDIA driver's user-space libraries live in /usr/lib64-nvidia and no
#     Vulkan ICD manifest is installed, so Isaac Sim's RTX renderer cannot find
#     the GPU. The script registers the ICD and the EGL vendor file and makes
#     libcuda.so resolvable for PhysX.
#   - The X/GL/Vulkan libraries and the build tools that install_sim_host.sh
#     checks for are installed with apt.
#
# Run as root on the VM, from the repository root:
#     bash scripts/colab/setup_colab_vm.sh
# Idempotent: steps that are already done are skipped.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
NV=/usr/lib64-nvidia
export DEBIAN_FRONTEND=noninteractive

echo "== GPU =="
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader

echo "== apt packages =="
need=""
for pkg in libglu1-mesa libxt6t64 libx11-6 libvulkan1 vulkan-tools libegl1 libgl1 \
           cmake build-essential ffmpeg git-lfs; do
    dpkg -s "${pkg}" >/dev/null 2>&1 || need="${need} ${pkg}"
done
if [ -n "${need}" ]; then
    echo "installing:${need}"
    apt-get -qq update >/dev/null 2>&1 || true
    # shellcheck disable=SC2086
    apt-get -qq install -y --no-install-recommends ${need} >/dev/null
fi

echo "== NVIDIA graphics driver wiring =="
if [ -d "${NV}" ]; then
    echo "${NV}" > /etc/ld.so.conf.d/000-colab-nvidia.conf
    # install_sim_host.sh and Kit look in the standard multiarch folder.
    for lib in libcuda.so.1 libEGL_nvidia.so.0 libGLX_nvidia.so.0 libnvidia-ml.so.1; do
        [ -e "/usr/lib/x86_64-linux-gnu/${lib}" ] || ln -s "${NV}/${lib}" "/usr/lib/x86_64-linux-gnu/${lib}"
    done
    [ -e /usr/lib/x86_64-linux-gnu/libcuda.so ] || ln -s libcuda.so.1 /usr/lib/x86_64-linux-gnu/libcuda.so
    ldconfig
fi
api="$(nvidia-smi -q | awk -F': ' '/Driver Version/{print $2; exit}')"
mkdir -p /etc/vulkan/icd.d /usr/share/vulkan/icd.d /usr/share/glvnd/egl_vendor.d
icd='{"file_format_version":"1.0.1","ICD":{"library_path":"libGLX_nvidia.so.0","api_version":"1.4.312"}}'
echo "${icd}" > /etc/vulkan/icd.d/nvidia_icd.json
echo "${icd}" > /usr/share/vulkan/icd.d/nvidia_icd.json
echo '{"file_format_version":"1.0.0","ICD":{"library_path":"libEGL_nvidia.so.0"}}' \
    > /usr/share/glvnd/egl_vendor.d/10_nvidia.json
echo "driver ${api}; Vulkan devices:"
vulkaninfo --summary 2>/dev/null | grep -E "deviceName|driverName" || {
    echo "Vulkan does not see the NVIDIA GPU; Isaac Sim cannot render." >&2; exit 1; }

echo "== uv =="
if ! command -v uv >/dev/null; then
    curl -LsSf https://astral.sh/uv/install.sh | sh >/dev/null
fi
export PATH="${HOME}/.local/bin:${PATH}"
uv --version

echo "== simulator environment (.venv-sim) =="
if [ -x "${ROOT}/.venv-sim/bin/python" ] && "${ROOT}/.venv-sim/bin/python" -c "import isaacsim, isaaclab, lerobot, simulator" 2>/dev/null; then
    echo ".venv-sim already complete"
else
    # Colab's / is an overlay without hard-link support across layers; copy instead.
    UV_LINK_MODE=copy bash "${ROOT}/scripts/install_sim_host.sh"
fi

echo "== GR00T T4 patches =="
"${ROOT}/.venv-sim/bin/python" - <<'EOF'
import torch
cap = torch.cuda.get_device_capability()
print("torch", torch.__version__, "cuda", torch.version.cuda, "device", torch.cuda.get_device_name(0), "sm", cap)
if cap < (8, 0):
    print("sm < 8.0: FlashAttention 2 and bf16 tensor cores are unavailable; "
          "put scripts/colab/groot_t4 on PYTHONPATH (GROOT_T4_PATCH=1) for GR00T.")
EOF
echo "setup done"
