#!/usr/bin/env bash
# Find the lab NUC (robonucur2) on the airobotics WiFi when its address changed.
#
#   scripts/find_nuc.sh            try the known address, then look for it
#   eval "$(scripts/find_nuc.sh --export)"   and set HRI_NUC_IP for this shell
#
# Gentle on a shared network: one ping per address, then only the SSH greeting
# of hosts with port 22 open (no login), then a key login only on Ubuntu hosts.
# The NUC is the one that answers `hostname` with robonucur2. Its MAC is kept
# in ~/.hri/nuc_mac so the next search starts there.
set -uo pipefail

EXPORT=0; [ "${1:-}" = "--export" ] && EXPORT=1
say() { [ "$EXPORT" = 1 ] && echo "# $*" >&2 || echo "$*"; }

KEY=~/.ssh/id_ed25519_hri; [ -f "$KEY" ] || KEY=~/.hri/id_ed25519_hri
MACFILE=~/.hri/nuc_mac
NAME=robonucur2

is_nuc() {  # $1 = ip
  local out
  out=$(ssh -i "$KEY" -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null \
            -o BatchMode=yes -o ConnectTimeout=5 "robo@$1" hostname 2>/dev/null)
  [ "$out" = "$NAME" ]
}

found() {  # $1 = ip
  local mac
  mac=$(arp -n "$1" 2>/dev/null | awk '{print $4}')
  [ -n "$mac" ] && [ "$mac" != "(incomplete)" ] && mkdir -p ~/.hri && echo "$mac" > "$MACFILE"
  if [ "$EXPORT" = 1 ]; then
    echo "export HRI_NUC_IP=$1"
  else
    echo "NUC $NAME at $1${mac:+ (MAC $mac)}"
    echo "use it:  export HRI_NUC_IP=$1"
  fi
  exit 0
}

[ -f "$KEY" ] || { say "no key: ~/.ssh/id_ed25519_hri or ~/.hri/id_ed25519_hri"; exit 1; }

# 1. The address it had, or the one set.
for ip in "${HRI_NUC_IP:-}" 192.168.1.122; do
  [ -n "$ip" ] || continue
  say "trying $ip ..."
  is_nuc "$ip" && found "$ip"
done

# 2. Which subnet is this Mac on?
MY=$(ipconfig getifaddr en0 2>/dev/null || true)
case "$MY" in
  192.168.1.*) ;;
  "") say "this Mac has no address on en0: is the WiFi on (airobotics)?"; exit 1 ;;
  *) say "this Mac is on $MY, not 192.168.1.x: join the airobotics WiFi first"; exit 1 ;;
esac
PREFIX=${MY%.*}

# 3. One ping to every address, 32 at a time, so the ARP table fills.
say "pinging $PREFIX.1-254 once each ..."
seq 1 254 | xargs -P 32 -I{} ping -c 1 -W 500 -q "$PREFIX.{}" >/dev/null 2>&1

# 4. The MAC remembered from last time, if it is there under a new address.
if [ -f "$MACFILE" ]; then
  mac=$(cat "$MACFILE")
  ip=$(arp -an | awk -v m="$mac" '$4 == m {gsub(/[()]/, "", $2); print $2}' | head -1)
  if [ -n "$ip" ]; then
    say "last known MAC $mac is now at $ip"
    is_nuc "$ip" && found "$ip"
  fi
fi

# 5. Hosts with SSH open whose greeting says Ubuntu; only those get a login try.
hosts=$(arp -an | awk '$4 != "(incomplete)" {gsub(/[()]/, "", $2); print $2}' \
        | grep "^$PREFIX\." | grep -v "^$MY$" | sort -u -t. -k4,4n)
for ip in $hosts; do
  nc -z -G 1 "$ip" 22 >/dev/null 2>&1 || continue
  banner=$(nc -w 2 "$ip" 22 </dev/null 2>/dev/null | head -1 | tr -d '\r')
  say "  $ip  ssh: ${banner:-no greeting}"
  case "$banner" in
    *Ubuntu*) is_nuc "$ip" && found "$ip" ;;
  esac
done

say "not found. On the NUC: ip -4 addr show wlo1. Or the cable route: a USB-C"
say "Ethernet adapter on the Mac."
exit 1
