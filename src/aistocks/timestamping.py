"""Trusted timestamps (RFC 3161) for F01 forecast bundles, via the system `openssl ts` and a timestamp authority (TSA).

Only a SHA-256 hash of the bundle's manifest leaves the machine. The TSA signs (hash, its own clock time = genTime), so
the token proves the manifest existed at genTime, independently of this machine's clock and of any git push.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import re
import subprocess
import urllib.request
from pathlib import Path

DEFAULT_CAFILE = "/etc/ssl/cert.pem"
# FreeTSA: free, documented terms and verification chain (cacert.pem + tsa.crt from freetsa.org, stored in
# config/tsa/freetsa/ by scripts/forward/setup_tsa.sh). DigiCert: backup; its terms for this use are unconfirmed.
TSA_DIR = Path(__file__).resolve().parents[2] / "config" / "tsa"
DEFAULT_TSAS = (
    {"url": "https://freetsa.org/tsr", "cafile": str(TSA_DIR / "freetsa" / "cacert.pem"),
     "untrusted": str(TSA_DIR / "freetsa" / "tsa.crt")},
    {"url": "http://timestamp.digicert.com", "cafile": DEFAULT_CAFILE, "untrusted": None},
)


def sha256_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _openssl(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(["openssl", *args], capture_output=True, text=True)


def make_query(data: Path, out_tsq: Path) -> None:
    r = _openssl("ts", "-query", "-data", str(data), "-sha256", "-cert", "-out", str(out_tsq))
    if r.returncode:
        raise RuntimeError(f"openssl ts -query failed: {r.stderr.strip()}")


def send_query(tsq: Path, url: str, timeout: float = 20.0) -> bytes:
    req = urllib.request.Request(url, data=Path(tsq).read_bytes(),
                                 headers={"Content-Type": "application/timestamp-query"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


_TS = re.compile(r"Time stamp:\s*(\w{3})\s+(\d+)\s+(\d\d):(\d\d):(\d\d)(?:\.\d+)?\s+(\d{4})\s+GMT")
_MON = {m: i for i, m in enumerate(("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"), 1)}


def reply_info(tsr: Path) -> dict:
    """Status, genTime (UTC, attested by the TSA), TSA name and serial from a timestamp response."""
    r = _openssl("ts", "-reply", "-in", str(tsr), "-text")
    if r.returncode:
        raise RuntimeError(f"openssl ts -reply failed: {r.stderr.strip()}")
    out = {"status": None, "gen_time_utc": None, "tsa": None, "serial": None}
    m = re.search(r"Status:\s*(\w+)", r.stdout)
    out["status"] = m.group(1) if m else None
    m = _TS.search(r.stdout)
    if m:
        mon, day, hh, mm, ss, yr = m.groups()
        out["gen_time_utc"] = dt.datetime(int(yr), _MON[mon], int(day), int(hh), int(mm), int(ss),
                                          tzinfo=dt.timezone.utc).isoformat()
    m = re.search(r"TSA:\s*(.+)", r.stdout)
    out["tsa"] = m.group(1).strip() if m else None
    m = re.search(r"Serial number:\s*(\S+)", r.stdout)
    out["serial"] = m.group(1) if m else None
    return out


def verify(tsr: Path, data: Path, cafile: str = DEFAULT_CAFILE, untrusted: str | None = None) -> tuple[bool, str]:
    if not Path(cafile).exists():
        return False, f"CA file missing: {cafile}"
    args = ["ts", "-verify", "-data", str(data), "-in", str(tsr), "-CAfile", cafile]
    if untrusted:
        args += ["-untrusted", untrusted]
    r = _openssl(*args)
    ok = r.returncode == 0 and "Verification: OK" in (r.stdout + r.stderr)
    return ok, (r.stdout + r.stderr).strip().splitlines()[-1] if (r.stdout + r.stderr).strip() else ""


def stamp(data: Path, out_dir: Path, tsas=DEFAULT_TSAS, sender=send_query) -> dict:
    """Request a token for `data` from the first TSA that answers; save .tsq/.tsr; verify with that TSA's chain.
    Never raises on network failure: the result records what happened (status 'failed' if no TSA answered)."""
    out_dir = Path(out_dir)
    tsq, tsr = out_dir / "timestamp.tsq", out_dir / "timestamp.tsr"
    make_query(data, tsq)
    errors = []
    for t in tsas:
        try:
            tsr.write_bytes(sender(tsq, t["url"]))
            info = reply_info(tsr)
            ok, msg = verify(tsr, data, t["cafile"], t.get("untrusted"))
            return {**info, "status": "granted" if info["status"] == "Granted" else str(info["status"]),
                    "tsa_url": t["url"], "verified": ok, "verify_message": msg, "data_sha256": sha256_file(data), "errors": errors}
        except Exception as e:  # noqa: BLE001 - record and try the next TSA
            errors.append(f"{t['url']}: {type(e).__name__}: {e}")
    return {"status": "failed", "tsa_url": None, "gen_time_utc": None, "verified": False,
            "data_sha256": sha256_file(data), "errors": errors}


# ----------------------------------------------------------------- local test TSA (dry runs and tests only)

_TSA_CNF = """
[ req ]
distinguished_name = dn
prompt = no
[ dn ]
CN = {cn}
[ v3_ca ]
basicConstraints = critical, CA:true
keyUsage = critical, keyCertSign, cRLSign
subjectKeyIdentifier = hash
[ v3_tsa ]
basicConstraints = critical, CA:false
keyUsage = critical, digitalSignature, nonRepudiation
extendedKeyUsage = critical, timeStamping
subjectKeyIdentifier = hash
authorityKeyIdentifier = keyid
[ tsa ]
default_tsa = tsa_config
[ tsa_config ]
dir = {dir}
serial = $dir/serial
signer_cert = $dir/tsa.crt
signer_key = $dir/tsa.key
certs = $dir/ca.crt
default_policy = 1.2.3.4.1
digests = sha256
accuracy = secs:1
ordering = no
tsa_name = yes
ess_cert_id_chain = no
"""


def make_local_tsa(d: Path) -> Path:
    """Create a throwaway CA and TSA signing certificate in `d` (a NOT-trusted test authority). Returns the CA file."""
    d = Path(d)
    d.mkdir(parents=True, exist_ok=True)
    if (d / "tsa.crt").exists():
        return d / "ca.crt"
    for cn, name in (("F01 local test CA", "ca"), ("F01 local test TSA", "tsa")):
        (d / f"{name}.cnf").write_text(_TSA_CNF.format(cn=cn, dir=d))
    steps = [
        ["genrsa", "-out", str(d / "ca.key"), "2048"],
        ["req", "-new", "-x509", "-days", "3650", "-key", str(d / "ca.key"), "-out", str(d / "ca.crt"),
         "-config", str(d / "ca.cnf"), "-extensions", "v3_ca"],
        ["genrsa", "-out", str(d / "tsa.key"), "2048"],
        ["req", "-new", "-key", str(d / "tsa.key"), "-out", str(d / "tsa.csr"), "-config", str(d / "tsa.cnf")],
        ["x509", "-req", "-days", "3650", "-in", str(d / "tsa.csr"), "-CA", str(d / "ca.crt"), "-CAkey",
         str(d / "ca.key"), "-CAcreateserial", "-out", str(d / "tsa.crt"), "-extfile", str(d / "tsa.cnf"),
         "-extensions", "v3_tsa"],
    ]
    for s in steps:
        r = _openssl(*s)
        if r.returncode:
            raise RuntimeError(f"openssl {s[0]} failed: {r.stderr.strip()}")
    (d / "serial").write_text("01\n")
    return d / "ca.crt"


def local_tsas(d: Path) -> tuple[dict, ...]:
    return ({"url": "local-test-tsa", "cafile": str(Path(d) / "ca.crt"), "untrusted": None},)


def local_tsa_sender(d: Path):
    """A `sender` for stamp() that signs with the local test TSA (genTime = this machine's clock)."""
    d = Path(d)

    def send(tsq: Path, url: str) -> bytes:
        out = Path(tsq).with_suffix(".local.tsr")
        r = _openssl("ts", "-reply", "-config", str(d / "tsa.cnf"), "-queryfile", str(tsq), "-signer",
                     str(d / "tsa.crt"), "-inkey", str(d / "tsa.key"), "-chain", str(d / "ca.crt"), "-out", str(out))
        if r.returncode:
            raise RuntimeError(f"local TSA failed: {r.stderr.strip()}")
        data = out.read_bytes()
        out.unlink()
        return data
    return send
