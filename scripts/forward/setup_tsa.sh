#!/bin/sh
# One-time: download FreeTSA's public CA and TSA certificates (needed to verify its tokens). Run outside the sandbox:
#   ! sh scripts/forward/setup_tsa.sh
# Then compare the SHA-256 fingerprints printed below with those on https://freetsa.org/index_en.php
set -e
cd "$(dirname "$0")/../.."
mkdir -p config/tsa/freetsa
curl -fsS -o config/tsa/freetsa/cacert.pem https://freetsa.org/files/cacert.pem
curl -fsS -o config/tsa/freetsa/tsa.crt https://freetsa.org/files/tsa.crt
for f in cacert.pem tsa.crt; do
  printf '%s: ' "$f"; openssl x509 -in "config/tsa/freetsa/$f" -noout -fingerprint -sha256 -enddate | tr '\n' ' '; echo
done
