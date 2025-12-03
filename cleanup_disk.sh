#!/bin/bash

# Function to get available space in human readable format
get_space() {
    df -h / | awk 'NR==2 {print $4}'
}

# Function to get used space in bytes for calculation
get_used_bytes() {
    df / | awk 'NR==2 {print $3}'
}

echo "======================================================="
echo "Starting Disk Cleanup"
echo "======================================================="

START_SPACE=$(get_space)
START_BYTES=$(get_used_bytes)
echo "Free space before cleanup: $START_SPACE"
echo "-------------------------------------------------------"

# 1. Clean User Cache (~/.cache)
echo "[1/3] Cleaning User Cache (~/.cache)..."
rm -rf ~/.cache/*
echo "      Done."

# 2. Clean APT Cache
echo "[2/3] Cleaning APT Cache..."
sudo apt-get clean
echo "      Done."

# 3. Clean System Logs
echo "[3/3] Cleaning System Logs..."
# Vacuum systemd journal, keeping only last 1 day
sudo journalctl --vacuum-time=1d
# Truncate large log files in /var/log instead of deleting them to avoid breaking services
sudo find /var/log -type f -name "*.log" -exec truncate -s 0 {} \;
sudo find /var/log -type f -name "*.gz" -delete
echo "      Done."

echo "-------------------------------------------------------"
END_SPACE=$(get_space)
END_BYTES=$(get_used_bytes)
RECLAIMED_BYTES=$((START_BYTES - END_BYTES))
# Convert to MB approx
RECLAIMED_MB=$((RECLAIMED_BYTES / 1024))

echo "Cleanup Completed!"
echo "Free space before: $START_SPACE"
echo "Free space after:  $END_SPACE"
echo "Space reclaimed:   ~${RECLAIMED_MB} MB"
echo "======================================================="
