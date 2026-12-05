#!/usr/bin/env sh
set -eu

REPO="${HINDSIGHT_REPO:-akash98758/hindsight-rs}"
BIN_NAME="hindsight-rs"
INSTALL_DIR="${HINDSIGHT_INSTALL_DIR:-$HOME/.local/bin}"
VERSION="${HINDSIGHT_VERSION:-latest}"

log() {
    printf '[hindsight-rs-install] %s\n' "$*"
}

err() {
    printf '[hindsight-rs-install] error: %s\n' "$*" >&2
    exit 1
}

need_cmd() {
    command -v "$1" >/dev/null 2>&1 || err "required command '$1' not found"
}

detect_target() {
    os="$(uname -s)"
    arch="$(uname -m)"

    case "$os" in
        Linux) os_part="unknown-linux-gnu" ;;
        Darwin) os_part="apple-darwin" ;;
        *) err "unsupported OS '$os' (use install.ps1 on Windows)" ;;
    esac

    case "$arch" in
        x86_64|amd64) arch_part="x86_64" ;;
        aarch64|arm64) arch_part="aarch64" ;;
        *) err "unsupported architecture '$arch'" ;;
    esac

    printf '%s-%s\n' "$arch_part" "$os_part"
}

sha256_file() {
    if command -v sha256sum >/dev/null 2>&1; then
        sha256sum "$1" | awk '{print $1}'
    elif command -v shasum >/dev/null 2>&1; then
        shasum -a 256 "$1" | awk '{print $1}'
    else
        return 1
    fi
}

install_from_source() {
    need_cmd cargo
    log "Installing $BIN_NAME from source via cargo..."
    cargo install --git "https://github.com/${REPO}.git" hindsight-cli --locked
}

main() {
    if [ "${HINDSIGHT_FROM_SOURCE:-0}" = "1" ]; then
        install_from_source
        exit 0
    fi

    need_cmd curl
    need_cmd tar

    target="$(detect_target)"
    tmp_dir="$(mktemp -d)"
    trap 'rm -rf "$tmp_dir"' EXIT INT TERM

    if [ "$VERSION" = "latest" ]; then
        release_url="https://api.github.com/repos/${REPO}/releases/latest"
        tag="$(curl -fsSL "$release_url" | sed -n 's/.*"tag_name"[[:space:]]*:[[:space:]]*"\([^"]*\)".*/\1/p' | head -n 1 || true)"
        if [ -z "$tag" ]; then
            if command -v cargo >/dev/null 2>&1; then
                log "No prebuilt GitHub release found for ${REPO}; falling back to cargo install."
                install_from_source
                exit 0
            fi
            err "could not resolve latest release for ${REPO} (set HINDSIGHT_VERSION or install Rust/cargo)"
        fi
    else
        tag="$VERSION"
    fi

    archive="${BIN_NAME}-${target}.tar.gz"
    base_dl="https://github.com/${REPO}/releases/download/${tag}"
    archive_path="${tmp_dir}/${archive}"
    checksums_path="${tmp_dir}/checksums.txt"

    log "Downloading ${BIN_NAME} ${tag} (${target})..."
    curl -fsSL "${base_dl}/${archive}" -o "$archive_path"

    curl -fsSL "${base_dl}/checksums.txt" -o "$checksums_path" \
        || err "could not download checksums.txt; refusing to install an unverified binary"
    expected="$(grep " ${archive}\$" "$checksums_path" | awk '{print $1}' | head -n 1 || true)"
    [ -n "$expected" ] || err "no checksum entry for ${archive}; refusing to install an unverified binary"
    actual="$(sha256_file "$archive_path")" \
        || err "no SHA256 tool available (install sha256sum or shasum); refusing to install an unverified binary"
    if [ "$expected" != "$actual" ]; then
        err "checksum mismatch for ${archive}: expected ${expected}, got ${actual}"
    fi
    log "Verified SHA256 checksum."

    tar -xzf "$archive_path" -C "$tmp_dir"
    mkdir -p "$INSTALL_DIR"
    if [ -f "${tmp_dir}/${BIN_NAME}" ]; then
        mv "${tmp_dir}/${BIN_NAME}" "${INSTALL_DIR}/${BIN_NAME}"
    else
        found="$(find "$tmp_dir" -type f -name "$BIN_NAME" | head -n 1 || true)"
        [ -n "$found" ] || err "binary '${BIN_NAME}' not found inside ${archive}"
        mv "$found" "${INSTALL_DIR}/${BIN_NAME}"
    fi
    chmod +x "${INSTALL_DIR}/${BIN_NAME}"

    log "Installed ${BIN_NAME} to ${INSTALL_DIR}/${BIN_NAME}"
    case ":${PATH}:" in
        *":${INSTALL_DIR}:"*) ;;
        *)
            log "Add ${INSTALL_DIR} to your PATH to run '${BIN_NAME}' anywhere:"
            log "  export PATH=\"${INSTALL_DIR}:\$PATH\""
            ;;
    esac
    "${INSTALL_DIR}/${BIN_NAME}" --version || true
}

main "$@"
