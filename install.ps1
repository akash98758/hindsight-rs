$ErrorActionPreference = "Stop"

$Repo = if ($env:HINDSIGHT_REPO) { $env:HINDSIGHT_REPO } else { "akash98758/hindsight-rs" }
$BinName = "hindsight-rs.exe"
$Version = if ($env:HINDSIGHT_VERSION) { $env:HINDSIGHT_VERSION } else { "latest" }
$InstallDir = if ($env:HINDSIGHT_INSTALL_DIR) {
    $env:HINDSIGHT_INSTALL_DIR
} else {
    Join-Path $env:LOCALAPPDATA "hindsight-rs\bin"
}

function Get-TargetTriple {
    $arch = [System.Runtime.InteropServices.RuntimeInformation]::OSArchitecture
    switch ($arch) {
        "X64" { return "x86_64-pc-windows-msvc" }
        "Arm64" {
            Write-Warning "No native Windows ARM64 archive is published; installing the x86_64 build (runs under Windows emulation)."
            return "x86_64-pc-windows-msvc"
        }
        default { throw "Unsupported Windows architecture: $arch" }
    }
}

$target = Get-TargetTriple
$tmpDir = Join-Path ([System.IO.Path]::GetTempPath()) ("hindsight-rs-install-" + [guid]::NewGuid().ToString("N"))
New-Item -ItemType Directory -Path $tmpDir -Force | Out-Null

try {
    if ($Version -eq "latest") {
        $release = Invoke-RestMethod -Uri "https://api.github.com/repos/$Repo/releases/latest" -Headers @{ "User-Agent" = "hindsight-rs-installer" }
        $tag = $release.tag_name
    } else {
        $tag = $Version
    }

    if (-not $tag) {
        throw "Could not resolve release tag for $Repo."
    }

    $archive = "hindsight-rs-$target.zip"
    $baseUrl = "https://github.com/$Repo/releases/download/$tag"
    $archivePath = Join-Path $tmpDir $archive
    $checksumsPath = Join-Path $tmpDir "checksums.txt"

    Write-Host "[hindsight-rs-install] Downloading hindsight-rs $tag ($target)..."
    Invoke-WebRequest -Uri "$baseUrl/$archive" -OutFile $archivePath -UseBasicParsing

    Invoke-WebRequest -Uri "$baseUrl/checksums.txt" -OutFile $checksumsPath -UseBasicParsing
    $matchLine = Get-Content $checksumsPath | Where-Object { $_ -match "\s$([regex]::Escape($archive))$" } | Select-Object -First 1
    if (-not $matchLine) {
        throw "No checksum entry for $archive in checksums.txt; refusing to install an unverified binary."
    }
    $expected = ($matchLine -split "\s+")[0].ToLowerInvariant()
    $actual = (Get-FileHash -Path $archivePath -Algorithm SHA256).Hash.ToLowerInvariant()
    if ($expected -ne $actual) {
        throw "Checksum mismatch for $archive (expected $expected, got $actual)"
    }
    Write-Host "[hindsight-rs-install] Verified SHA256 checksum."

    $extractDir = Join-Path $tmpDir "extract"
    Expand-Archive -Path $archivePath -DestinationPath $extractDir -Force

    New-Item -ItemType Directory -Path $InstallDir -Force | Out-Null
    $exeSource = Get-ChildItem -Path $extractDir -Filter $BinName -Recurse | Select-Object -First 1
    if (-not $exeSource) {
        throw "Binary '$BinName' was not found inside $archive."
    }

    $destExe = Join-Path $InstallDir $BinName
    Copy-Item -Path $exeSource.FullName -Destination $destExe -Force

    $userPath = [Environment]::GetEnvironmentVariable("Path", "User")
    $pathEntries = if ($userPath) { $userPath -split ";" | Where-Object { $_ -ne "" } } else { @() }
    if ($pathEntries -notcontains $InstallDir) {
        $newPath = (($pathEntries + $InstallDir) -join ";")
        [Environment]::SetEnvironmentVariable("Path", $newPath, "User")
        $env:Path = "$env:Path;$InstallDir"
        Write-Host "[hindsight-rs-install] Added $InstallDir to your User PATH."
    }

    Write-Host "[hindsight-rs-install] Installed to $destExe"
    & $destExe --version
} finally {
    Remove-Item -Path $tmpDir -Recurse -Force -ErrorAction SilentlyContinue
}
