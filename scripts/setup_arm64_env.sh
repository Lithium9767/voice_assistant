#!/usr/bin/env bash
set -euo pipefail

# Lightweight 64-bit Debian 12 (Bookworm, Python 3.11) container on 32-bit Raspberry Pi OS (aarch64 kernel)
CONTAINER_DIR="/opt/arm64-bookworm"
MIRROR="https://mirrors.tuna.tsinghua.edu.cn/debian"

if [ "$(id -u)" -ne 0 ]; then
    echo "Please run with sudo: sudo bash $0"
    exit 1
fi

echo "[1/5] Installing debootstrap and systemd-container on host..."
apt-get update
apt-get install -y --no-install-recommends debootstrap systemd-container tmux

echo "[2/5] Bootstrapping minimal Debian 12 (bookworm) arm64 rootfs into ${CONTAINER_DIR}..."
if [ ! -f "${CONTAINER_DIR}/usr/bin/python3" ]; then
    rm -rf "${CONTAINER_DIR}"
    debootstrap --arch=arm64 --variant=minbase --no-check-gpg \
        --include=python3,python3-venv,python3-pip,ca-certificates,curl,git,libportaudio2,libasound2,libasound2-plugins,libsndfile1,libgomp1,libatomic1,alsa-utils,pulseaudio-utils,procps \
        bookworm "${CONTAINER_DIR}" "${MIRROR}"
else
    echo "Container rootfs already exists at ${CONTAINER_DIR}, skipping debootstrap."
fi

echo "[3/5] Configuring user pi (uid=1000), apt/pip mirrors, and PipeWire ALSA bridge inside container..."
cat > "${CONTAINER_DIR}/etc/apt/sources.list" <<EOF
deb ${MIRROR} bookworm main contrib non-free non-free-firmware
deb ${MIRROR} bookworm-updates main contrib non-free non-free-firmware
deb https://mirrors.tuna.tsinghua.edu.cn/debian-security bookworm-security main contrib non-free non-free-firmware
EOF

cat > "${CONTAINER_DIR}/etc/pip.conf" <<EOF
[global]
index-url = https://pypi.tuna.tsinghua.edu.cn/simple
trusted-host = pypi.tuna.tsinghua.edu.cn
EOF

cat > "${CONTAINER_DIR}/etc/asound.conf" <<EOF
pcm.!default {
    type pulse
}
ctl.!default {
    type pulse
}
EOF

# Create matching user pi (uid 1000, gid 1000) and venv inside container
systemd-nspawn --quiet --directory="${CONTAINER_DIR}" /bin/bash -c '
set -e
if ! id -u pi >/dev/null 2>&1; then
    groupadd -g 1000 pi || true
    useradd -m -u 1000 -g 1000 -G audio,video,plugdev -s /bin/bash pi
fi
mkdir -p /home/pi /opt/venv
chown -R 1000:1000 /opt/venv
if [ ! -f /opt/venv/bin/python ]; then
    su -s /bin/bash pi -c "python3 -m venv /opt/venv"
fi
apt-get clean
rm -rf /var/lib/apt/lists/*
'

echo "[4/5] Creating /usr/local/bin/pi64-exec and /usr/local/bin/pi64 wrapper..."
cat > /usr/local/bin/pi64-exec <<'EOF'
#!/usr/bin/env bash
set -euo pipefail
CONTAINER_DIR="/opt/arm64-bookworm"
WORKDIR="${PI64_WORKDIR:-/home/pi}"
BIND_ARGS=(
    --bind=/home/pi
    --bind=/dev/snd
)
if [ -d /run/user/1000 ]; then
    BIND_ARGS+=(--bind=/run/user/1000)
fi
if [ "$#" -eq 0 ]; then
    exec systemd-nspawn --quiet \
        --directory="${CONTAINER_DIR}" \
        "${BIND_ARGS[@]}" \
        --chdir="${WORKDIR}" \
        --user=pi \
        --setenv=HOME=/home/pi \
        --setenv=PATH=/opt/venv/bin:/usr/local/bin:/usr/bin:/bin \
        --setenv=VIRTUAL_ENV=/opt/venv \
        --setenv=XDG_RUNTIME_DIR=/run/user/1000 \
        --setenv=PULSE_SERVER=unix:/run/user/1000/pulse/native \
        --setenv=TMPDIR=/var/tmp \
        /bin/bash
else
    exec systemd-nspawn --quiet --pipe \
        --directory="${CONTAINER_DIR}" \
        "${BIND_ARGS[@]}" \
        --chdir="${WORKDIR}" \
        --user=pi \
        --setenv=HOME=/home/pi \
        --setenv=PATH=/opt/venv/bin:/usr/local/bin:/usr/bin:/bin \
        --setenv=VIRTUAL_ENV=/opt/venv \
        --setenv=XDG_RUNTIME_DIR=/run/user/1000 \
        --setenv=PULSE_SERVER=unix:/run/user/1000/pulse/native \
        --setenv=TMPDIR=/var/tmp \
        "$@"
fi
EOF
chmod 755 /usr/local/bin/pi64-exec

cat > /usr/local/bin/pi64 <<'EOF'
#!/usr/bin/env bash
exec sudo /usr/local/bin/pi64-exec "$@"
EOF
chmod 755 /usr/local/bin/pi64

# Allow user pi to invoke pi64-exec without re-entering password
echo "pi ALL=(root) NOPASSWD: /usr/local/bin/pi64-exec" > /etc/sudoers.d/pi64
chmod 440 /etc/sudoers.d/pi64
visudo -cf /etc/sudoers.d/pi64

echo "[5/5] Verifying 64-bit container..."
/usr/local/bin/pi64-exec bash -c 'echo "Arch=$(uname -m) Bits=$(getconf LONG_BIT) Python=$(python3 --version) Venv=$(which python3)"'
df -h /
echo "Done! Use 'pi64' to enter the 64-bit Python 3.11 shell, or 'pi64 <command>' to run a command."
